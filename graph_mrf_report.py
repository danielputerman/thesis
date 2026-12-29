'''
Compares the graph MRF scores (graph_mrf.py) with the baselines, paired by seed: TD% (primary), partial AUC in the FDR range and mean
FDR, on the development seeds (0-9) and on the confirmation seeds (20-39 sparse, 20-29 medium and full).

- MRF scores: results.csv in {mrf-dir}/{setting}/dev and {mrf-dir}/{setting}/confirm (version 1: dev-v1 and confirm-v1).
- Baselines, development seeds: results/fiedler (ConvAE hitting time) and results/mil-bags (the DINOv2 ones).
- Baselines, confirmation seeds: one file per setting, seed and baseline, {baselines-dir}/{setting}-{seed}-{baseline}.csv, with the
  columns score, is_test and truth in H1's order. --write-baselines makes them from the runs in {mrf-dir}/baselines, and checks them.

Writes per-seed.csv, summary.csv and paired.csv to {mrf-dir}, for the phases that have finished.
'''
import argparse
import glob
import os
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from discovery.knockoffs import count_knockoffs
from run_graph_scores import summarize

CONFIRM_SEEDS = {'sparse': range(20, 40), 'medium': range(20, 30), 'full': range(20, 30)}
BASELINES = {'convae-ht': 'ConvAE hitting time', 'dinov2-ht': 'DINOv2 hitting time', 'bags-ht': 'Bags + HT (pre-registered)',
             'bags-loss': 'Bags (held-out loss)'}
MIL_COLUMNS = {'dinov2-ht': 'dinov2-hitting_time', 'bags-ht': 'dinov2-mil-headline-rank_avg', 'bags-loss': 'dinov2-mil-selected_bag_loss'}
COLUMNS = ['setting', 'phase', 'seed', 'method', 'discoveries', 'false_discoveries', 'fdr', 'tdr', 'auc', 'partial_auc_fdr']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mrf-dir', default='results/graph-mrf')
    parser.add_argument('--baselines-dir', required=True)
    parser.add_argument('--write-baselines', action='store_true')
    parser.add_argument('--alpha', type=float, default=0.1)
    return parser.parse_args()


def write_baselines(mrf_dir: str, baselines_dir: str, alpha: float) -> None:
    '''The per-sample baseline files. The labels of the ConvAE and DINOv2 runs must agree, and the recounts match the runs' own.'''
    os.makedirs(baselines_dir, exist_ok=True)
    for setting, seeds in CONFIRM_SEEDS.items():
        saved = pd.read_csv(os.path.join(mrf_dir, 'baselines', 'bags', setting, 'results.csv')).set_index(['method', 'seed'])
        for seed in seeds:
            mil = pd.read_csv(os.path.join(mrf_dir, 'baselines', 'bags', setting, F"{seed}-scores.csv"))
            path, = glob.glob(os.path.join(mrf_dir, 'baselines', 'convae', setting, F"2-{seed}-*-vae-detect-hitting-time-scores.csv"))
            convae = pd.read_csv(path, index_col=0).sort_index()
            assert (convae[['is_test', 'truth']].values == mil[['is_test', 'truth']].values).all(), F"{setting} {seed}: different data"
            for name in BASELINES:
                scores = convae['score'].values if name == 'convae-ht' else mil[MIL_COLUMNS[name]].values
                pd.DataFrame({'score': scores, 'is_test': mil['is_test'], 'truth': mil['truth'].astype(int)}).to_csv(
                    os.path.join(baselines_dir, F"{setting}-{seed}-{name}.csv"), index=False, float_format='%.10g')
                if name != 'convae-ht':
                    row = count(os.path.join(baselines_dir, F"{setting}-{seed}-{name}.csv"), seed, name, alpha)
                    expected = saved.loc[(MIL_COLUMNS[name], seed)]
                    assert (row['discoveries'], row['false_discoveries']) == (expected['discoveries'], expected['false_discoveries']), F"{setting} {seed} {name}"


def count(path: str, seed: int, method: str, alpha: float) -> dict:
    table = pd.read_csv(path)
    is_test = table['is_test'].values
    l, m = int((is_test == 0).sum()), int((is_test == 1).sum())
    assert (is_test[:l] == 0).all()
    truth = table['truth'].values
    return summarize(method, seed, count_knockoffs(table['score'].values, truth, l, m, alpha), int(truth.sum()), alpha)


def sign_flip_p(differences: np.ndarray) -> float:
    '''Two-sided p value of the mean difference over all sign flips (exact up to 16 seeds, otherwise 200,000 random ones).'''
    n = len(differences)
    signs = np.array(list(product((1, -1), repeat=n))) if n <= 16 else np.random.default_rng(0).choice((1, -1), size=(200_000, n))
    return float((np.abs(signs @ differences) >= abs(differences.sum()) - 1e-9).mean())


def compare(wide: pd.DataFrame, method: str, other: str) -> dict:
    pairs = wide[[method, other]].dropna()
    d = (pairs[method] - pairs[other]).values
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return dict(method=method, other=other, n=n, mean=pairs[method].mean(), other_mean=pairs[other].mean(), difference=d.mean(), ci_low=d.mean() - half,
                ci_high=d.mean() + half, wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()), p_sign_flip=sign_flip_p(d))


def main() -> None:
    args = parse_args()
    if args.write_baselines:
        write_baselines(args.mrf_dir, args.baselines_dir, args.alpha)
    tables = []
    for setting, seeds in CONFIRM_SEEDS.items():
        dev = pd.read_csv(F"results/fiedler/{setting}/k50/graph-results.csv")
        dev = dev[dev['method'] == 'Graph hitting_time'].assign(method=BASELINES['convae-ht'])
        mil = pd.read_csv(F"results/mil-bags/{setting}/results.csv")
        mil = mil[mil['method'].isin(MIL_COLUMNS.values())]
        mil = mil.assign(method=mil['method'].map({column: BASELINES[name] for name, column in MIL_COLUMNS.items()}))
        tables += [dev.assign(setting=setting, phase='dev'), mil.assign(setting=setting, phase='dev')]
        for phase in ('dev', 'confirm'):
            path = os.path.join(args.mrf_dir, setting, phase, 'results.csv')
            if os.path.exists(path):
                own = pd.read_csv(path)
                tables.append(own[~own['method'].isin(['dinov2-hitting_time', 'convae-hitting_time', 'bags+ht'])].assign(setting=setting, phase=phase))
                old_path = os.path.join(args.mrf_dir, setting, F"{phase}-v1", 'results.csv') # Version 1 (--prior field), secondary
                if os.path.exists(old_path):
                    old = pd.read_csv(old_path)
                    old = old[old['method'].isin(['mrf-selected', 'mrf-default'])]
                    tables.append(old.assign(method='v1-' + old['method'], setting=setting, phase=phase))
                if phase == 'confirm':
                    rows = [count(os.path.join(args.baselines_dir, F"{setting}-{seed}-{name}.csv"), seed, title, args.alpha)
                            for seed in seeds for name, title in BASELINES.items()]
                    assert sorted(own['seed'].unique()) == list(seeds)
                    tables.append(pd.DataFrame(rows).assign(setting=setting, phase=phase))
    per_seed = pd.concat(tables)[COLUMNS]
    summary = per_seed.groupby(['setting', 'phase', 'method'], sort=False, as_index=False).agg(
        seeds=('seed', 'nunique'), td=('tdr', 'mean'), td_sd=('tdr', 'std'), seeds_with_discoveries=('discoveries', lambda d: int((d > 0).sum())),
        fdr=('fdr', 'mean'), auc=('auc', 'mean'), partial_auc_fdr=('partial_auc_fdr', 'mean'))
    paired = []
    for (setting, phase), group in per_seed.groupby(['setting', 'phase'], sort=False):
        for metric in ('tdr', 'partial_auc_fdr'):
            wide = group.pivot(index='seed', columns='method', values=metric)
            for method in [column for column in wide if column.startswith(('mrf-', 'graph-only', 'v1-')) and '-J' not in column]:
                paired += [dict(setting=setting, phase=phase, metric=metric, **compare(wide, method, other)) for other in (*BASELINES.values(), 'evidence-only')]
    per_seed.to_csv(os.path.join(args.mrf_dir, 'per-seed.csv'), index=False, float_format='%.6g')
    summary.to_csv(os.path.join(args.mrf_dir, 'summary.csv'), index=False, float_format='%.4g')
    pd.DataFrame(paired).to_csv(os.path.join(args.mrf_dir, 'paired.csv'), index=False, float_format='%.4g')
    print(summary.to_string(index=False, float_format=lambda value: F"{value:.3f}"))


if __name__ == '__main__':
    main()
