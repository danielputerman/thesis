'''
Compares the attention scores (attention_between_images.py score) with the saved baselines, paired by seed, on the sparse setting.

Baselines are read, never rerun:
    seeds 0-19:  --confirm-csv, per-seed.csv of the seeds 10-19 confirmation (it includes seeds 0-9).
    seeds 20-39: per-sample scores in --baselines-dir (sparse-{seed}-{name}.csv), and in --convae-dir for AdaDetect and the CNN.
The saved is_test and truth columns of seeds 20-39 must match ours. --check-splits also recomputes DINOv2 hitting time on our splits for
every seed: it matches the saved scores only if H0 and H1 hold the same images in the same order.

Writes per-seed.csv, summary.csv, paired.csv and all-null.csv to --output-dir.
'''
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from attention_between_images import ALPHA, DATA_CONFIG
from density_ratio import seed_features
from discovery import common
from discovery.graph import build_knn_graph, hitting_time_to_nulls
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from run_graph_scores import summarize

PRIMARY = 'ConvAE hitting time'
SAMPLE_FILES = {'convae-ht': PRIMARY, 'dinov2-ht': 'DINOv2 hitting time', 'bags-ht': 'DINOv2 bags + HT (pre-registered)', 'bags-loss': 'DINOv2 bags (held-out loss)'}
RUN_FILES = {'adadetect': 'AdaDetect', 'supervised-cnn': 'Supervised CNN (uses labels)'}
BASELINES = [*SAMPLE_FILES.values(), *RUN_FILES.values()]
HEADLINES = ['transfer-mixed', 'retrained-mixed']
COLUMNS = ['seed', 'method', 'discoveries', 'false_discoveries', 'fdr', 'tdr', 'auc', 'partial_auc_fdr']


def baseline_rows(seed: int, args: argparse.Namespace, own: pd.DataFrame) -> list[dict]:
    '''The saved baselines of one of seeds 20-39, through knockoff counting.'''
    paths = {title: os.path.join(args.baselines_dir, F"sparse-{seed}-{name}.csv") for name, title in SAMPLE_FILES.items()}
    for name, title in RUN_FILES.items():
        paths[title], = glob.glob(os.path.join(args.convae_dir, F"2-{seed}-*-{name}-scores.csv"))
    rows = []
    for title, path in paths.items():
        table = pd.read_csv(path) if title in SAMPLE_FILES.values() else pd.read_csv(path, index_col=0).sort_index()
        assert (table[['is_test', 'truth']].values.astype(int) == own[['is_test', 'truth']].values.astype(int)).all(), F"{title} {seed}: different data"
        l, m = int((own['is_test'] == 0).sum()), int((own['is_test'] == 1).sum())
        truth = own['truth'].values
        rows.append(summarize(title, seed, count_knockoffs(table['score'].values, truth, l, m, ALPHA), int(truth.sum()), ALPHA))
    return rows


def check_splits(args: argparse.Namespace, seeds: list[int]) -> None:
    table = pretrained_feature_table('dinov2', 'fashion_mnist', (0, 6), args.dinov2_cache)
    for seed in seeds:
        data = load_seed_data(seed, DATA_CONFIG)
        features = seed_features(['dinov2'], '', seed, {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()}, table)['dinov2']
        is_null = np.r_[np.ones(len(features['h0']), dtype=bool), np.zeros(len(features['h1']), dtype=bool)]
        scores = hitting_time_to_nulls(build_knn_graph(np.vstack((features['h0'], features['h1'])), 50), is_null)[~is_null]
        path = (os.path.join(args.baselines_dir, F"sparse-{seed}-dinov2-ht.csv") if seed >= 20 else
                os.path.join('results/mil-bags/sparse', 'confirm-10-19' if seed >= 10 else '', F"{seed}-scores.csv"))
        saved = pd.read_csv(path)
        gap = np.abs(saved['score' if seed >= 20 else 'dinov2-hitting_time'].values - scores).max()
        assert gap < 1e-4 and (saved['truth'].values.astype(int) == data.truth).all(), F"Seed {seed}: different data ({gap})"
        print(F"Seed {seed}: same images in the same order (hitting time gap {gap:.1e})", flush=True)


def compare(wide: pd.DataFrame, method: str, other: str) -> dict:
    pairs = wide[[method, other]].dropna()
    d = (pairs[method] - pairs[other]).values
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    signs = np.random.default_rng(0).choice((1, -1), size=(200_000, n))
    p = (1 + (np.abs(signs @ d) >= abs(d.sum()) - 1e-9).sum()) / (1 + len(signs)) # Sign-flip test
    return dict(method=method, other=other, n=n, mean=pairs[method].mean(), other_mean=pairs[other].mean(), difference=d.mean(), ci_low=d.mean() - half,
                ci_high=d.mean() + half, wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_sign_flip=p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', default='results/attention-between-images')
    parser.add_argument('--confirm-csv', required=True)
    parser.add_argument('--baselines-dir', required=True)
    parser.add_argument('--convae-dir', required=True)
    parser.add_argument('--dinov2-cache', default=None)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--check-splits', action='store_true', help='Only run the split check')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    if args.check_splits:
        check_splits(args, list(range(40)))
        return
    saved = pd.read_csv(args.confirm_csv)
    saved = saved[(saved['setting'] == 'sparse') & saved['method'].isin(BASELINES)]
    tables, nulls = [], []
    for phase in ('dev', 'final'):
        directory = os.path.join(args.output_dir, phase)
        if not os.path.exists(os.path.join(directory, 'results.csv')):
            continue
        own = pd.read_csv(os.path.join(directory, 'results.csv'))
        seeds = sorted(own['seed'].unique())
        rows = [row for seed in seeds if seed >= 20 for row in baseline_rows(seed, args, pd.read_csv(os.path.join(directory, F"{seed}-scores.csv")))]
        tables += [table.assign(phase=phase) for table in (own, saved[saved['seed'].isin(seeds)], pd.DataFrame(rows)) if len(table)]
        nulls.append(pd.read_csv(os.path.join(directory, 'all-null.csv')).assign(phase=phase))
    per_seed = pd.concat(tables)[['phase', *COLUMNS]]
    summary = per_seed.groupby(['phase', 'method'], sort=False, as_index=False).agg(
        seeds=('seed', 'nunique'), td=('tdr', 'mean'), td_sd=('tdr', 'std'), seeds_without_discoveries=('discoveries', lambda d: int((d == 0).sum())),
        fdr=('fdr', 'mean'), fdr_se=('fdr', lambda f: f.std(ddof=1) / np.sqrt(len(f))), auc=('auc', 'mean'), partial_auc_fdr=('partial_auc_fdr', 'mean'))
    paired = []
    for phase, group in per_seed.groupby('phase'):
        own_methods = [name for name in group['method'].unique() if name not in BASELINES]
        for metric in ('tdr', 'partial_auc_fdr'):
            wide = group.pivot(index='seed', columns='method', values=metric)
            others = [(method, other) for method in own_methods for other in BASELINES] + [(name, name.replace('mixed', 'ref')) for name in HEADLINES if name in wide]
            block = pd.DataFrame([dict(phase=phase, metric=metric, **compare(wide, method, other)) for method, other in others])
            primary = block['method'].isin(HEADLINES) & (block['other'] == PRIMARY)
            if metric == 'tdr' and primary.sum() == 2: # Holm over the two primary comparisons
                p = block.loc[primary, 'p_sign_flip'].sort_values()
                block.loc[p.index, 'p_holm'] = np.minimum(1, np.maximum.accumulate(p.values * np.array([2, 1])))
            paired.append(block)
    all_null = pd.concat(nulls).groupby(['phase', 'method'], sort=False, as_index=False).agg(
        seeds=('seed', 'nunique'), seeds_with_discoveries=('discoveries', lambda d: int((d > 0).sum())), mean_discoveries=('discoveries', 'mean'))
    per_seed.to_csv(os.path.join(args.output_dir, 'per-seed.csv'), index=False, float_format='%.6g')
    summary.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False, float_format='%.4g')
    pd.concat(paired).to_csv(os.path.join(args.output_dir, 'paired.csv'), index=False, float_format='%.4g')
    all_null.to_csv(os.path.join(args.output_dir, 'all-null.csv'), index=False, float_format='%.4g')
    print(summary.to_string(index=False, float_format=lambda value: F"{value:.3f}"))
    print(all_null.to_string(index=False))


if __name__ == '__main__':
    main()
