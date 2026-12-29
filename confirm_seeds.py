'''
Seeds 10-19 (held out: no setting was chosen on them) against seeds 0-9, for the ConvAE methods, AdaDetect, the supervised CNN and the
DINOv2 methods, with paired comparisons per seed. Everything is recomputed or read from saved results, nothing is trained here.

- Seeds 10-19, main's methods: run_experiments.py score files in {confirm-dir}/{setting}, recounted with count_knockoffs. The recount
  is checked against the runs' own results files.
- Seeds 0-9, main's methods: results/fiedler/{setting}/k50/graph-results.csv.
- DINOv2 methods: results.csv in {mil-dir}/{setting} (seeds 0-9) and {mil-dir}/{setting}/confirm-10-19 (the mil-bags branch's results).

Comparisons (fixed before the seeds 10-19 runs): ConvAE hitting time against each DINOv2 method, on TD% (primary, on sparse, against
DINOv2 hitting time and the bag score chosen by held-out bag loss) and on partial AUC in the FDR range. Each has the mean difference
with a 95% t interval, wins / ties / losses, and two-sided p values from the exact sign-flip test and the Wilcoxon signed-rank test.

Writes, to {confirm-dir}: per-seed.csv, summary.csv and paired.csv.

Example:
    python confirm_seeds.py --mil-dir <checkout of mil-bags>/results/mil-bags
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

SETTINGS = ('sparse', 'medium', 'full')
# Score file suffix -> (method name, the method's columns in the run's results file)
RUN_METHODS = {'vae-detect-hitting-time': ('ConvAE hitting time', 'VAE Detect'), 'vae-detect-knn': ('ConvAE kNN', None),
               'adadetect': ('AdaDetect', 'AdaDetect'), 'supervised-cnn': ('Supervised CNN (uses labels)', 'Supervised CNN')}
GRAPH_METHODS = {'Graph hitting_time': 'ConvAE hitting time', 'VAE Detect (kNN)': 'ConvAE kNN', 'AdaDetect': 'AdaDetect',
                 'Supervised CNN': 'Supervised CNN (uses labels)'}
MIL_METHODS = {'dinov2-hitting_time': 'DINOv2 hitting time', 'dinov2-mil-selected_bag_loss': 'DINOv2 bags (held-out loss)',
               'dinov2-mil-headline-rank_avg': 'DINOv2 bags + HT (pre-registered)',
               'dinov2-mil-selected-rank_avg': 'DINOv2 bags + HT (held-out pAUC)'}
REFERENCE = 'ConvAE hitting time'
COLUMNS = ['setting', 'seed', 'method', 'discoveries', 'false_discoveries', 'fdr', 'tdr', 'auc', 'partial_auc_fdr']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--confirm-dir', default='results/confirm-10-19')
    parser.add_argument('--graph-dir', default='results/fiedler')
    parser.add_argument('--mil-dir', required=True, help="The mil-bags branch's results/mil-bags")
    parser.add_argument('--alpha', type=float, default=0.1)
    return parser.parse_args()


def read_runs(directory: str, setting: str, alpha: float) -> pd.DataFrame:
    '''Per-seed rows of the runs in directory, recounted from their score files and checked against their results files.'''
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, 'results-seed*.csv'))):
        table = pd.read_csv(path, sep=r',\s*', engine='python')
        run = table.loc[table['experiment_id'] != 'experiment_id'].iloc[-1]
        for suffix, (method, column) in RUN_METHODS.items():
            scores = pd.read_csv(os.path.join(directory, F"{run['experiment_id']}-{suffix}-scores.csv"), index_col=0).sort_index()
            is_test = scores['is_test'].values
            l, m = int((is_test == 0).sum()), int((is_test == 1).sum())
            assert (is_test[:l] == 0).all(), F"{path}: the calibration samples aren't first"
            results = count_knockoffs(scores['score'].values, scores['truth'].values, l, m, alpha)
            if column is not None:
                saved = (int(run[F"{column} total discoveries (ktest)"]),
                         int(run[F"{column} {'false discoveries' if column != 'AdaDetect' else 'False Discoveries'}"]))
                assert saved == (results['total_discoveries'], results['false_discoveries']), F"{path}: recount of {method} differs"
            rows.append(summarize(method, int(run['seed']), results, int(run['Positive Sample Size']), alpha))
    return pd.DataFrame(rows).assign(setting=setting)


def read_saved(path: str, names: dict[str, str], setting: str) -> pd.DataFrame:
    table = pd.read_csv(path)
    table = table[table['method'].isin(names)]
    return table.assign(method=table['method'].map(names), setting=setting)


def sign_flip_p(differences: np.ndarray) -> float:
    '''Two-sided p value of the mean difference over all sign flips (exact up to 16 seeds, otherwise 200,000 random ones).'''
    n = len(differences)
    signs = np.array(list(product((1, -1), repeat=n))) if n <= 16 else np.random.default_rng(0).choice((1, -1), size=(200_000, n))
    return float((np.abs(signs @ differences) >= abs(differences.sum()) - 1e-9).mean())


def compare(table: pd.DataFrame, setting: str, other: str, metric: str, seeds: str) -> dict:
    '''ConvAE hitting time minus other, paired by seed.'''
    wide = table[table['setting'] == setting].pivot(index='seed', columns='method', values=metric)
    pairs = wide[[REFERENCE, other]].dropna()
    differences = (pairs[REFERENCE] - pairs[other]).values
    n = len(differences)
    half = stats.t.ppf(0.975, n - 1) * differences.std(ddof=1) / np.sqrt(n)
    return dict(setting=setting, seeds=seeds, metric=metric, other=other, n=n, convae_ht=pairs[REFERENCE].mean(), other_mean=pairs[other].mean(),
                difference=differences.mean(), ci_low=differences.mean() - half, ci_high=differences.mean() + half,
                wins=int((differences > 0).sum()), ties=int((differences == 0).sum()), losses=int((differences < 0).sum()),
                p_sign_flip=sign_flip_p(differences), p_wilcoxon=float(stats.wilcoxon(differences).pvalue) if differences.any() else 1.0)


def main() -> None:
    args = parse_args()
    tables = []
    for setting in SETTINGS:
        tables += [read_runs(os.path.join(args.confirm_dir, setting), setting, args.alpha),
                   read_saved(os.path.join(args.graph_dir, setting, 'k50', 'graph-results.csv'), GRAPH_METHODS, setting),
                   read_saved(os.path.join(args.mil_dir, setting, 'results.csv'), MIL_METHODS, setting),
                   read_saved(os.path.join(args.mil_dir, setting, 'confirm-10-19', 'results.csv'), MIL_METHODS, setting)]
    per_seed = pd.concat(tables)[COLUMNS].sort_values(['setting', 'method', 'seed'])
    counts = per_seed.groupby(['setting', 'method'])['seed'].agg(['size', 'nunique'])
    assert (counts == 20).all(axis=None), F"Not every method has seeds 0-19:\n{counts}"

    groups = {'0-9': per_seed[per_seed['seed'] < 10], '10-19': per_seed[per_seed['seed'] >= 10], 'pooled 0-19 (includes the selection seeds)': per_seed}
    summary = pd.concat([group.groupby(['setting', 'method'], as_index=False).agg(
        td=('tdr', 'mean'), td_sd=('tdr', 'std'), seeds_with_discoveries=('discoveries', lambda d: int((d > 0).sum())), fdr=('fdr', 'mean'),
        auc=('auc', 'mean'), partial_auc_fdr=('partial_auc_fdr', 'mean')).assign(seeds=name) for name, group in groups.items()])
    paired = pd.DataFrame([compare(group, setting, other, metric, name) for setting in SETTINGS for metric in ('tdr', 'partial_auc_fdr')
                           for name, group in groups.items() for other in [*MIL_METHODS.values(), 'ConvAE kNN', 'AdaDetect', 'Supervised CNN (uses labels)']])

    per_seed.to_csv(os.path.join(args.confirm_dir, 'per-seed.csv'), index=False, float_format='%.6g')
    summary.to_csv(os.path.join(args.confirm_dir, 'summary.csv'), index=False, float_format='%.4g')
    paired.to_csv(os.path.join(args.confirm_dir, 'paired.csv'), index=False, float_format='%.4g')
    with pd.option_context('display.width', 250, 'display.max_rows', None, 'display.max_columns', None, 'display.precision', 3):
        for setting in SETTINGS:
            print(F"\n== {setting}")
            print(summary[summary['setting'] == setting].pivot(index='method', columns='seeds', values=['td', 'partial_auc_fdr', 'fdr', 'seeds_with_discoveries']))
            print(paired[(paired['setting'] == setting)].drop(columns='setting').to_string(index=False))


if __name__ == '__main__':
    main()
