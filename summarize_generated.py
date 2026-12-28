'''
Summarizes generated-data runs: per setting and method, discoveries (knockoff counting recounted from the saved score files, and checked
against the results file where it has the method), TD%, FDR, AUC and partial AUC in the FDR range, and each method's gap to the oracle.
Writes summary-by-run.csv and summary.csv into each results directory.
Usage: python summarize_generated.py sparse=results/generated-sparse [name=dir ...]
'''
import argparse
import glob
import os

import numpy as np
import pandas as pd

from discovery.analysis import SCORE_FILES, get_runs_auc
from discovery.knockoffs import count_knockoffs

RESULT_COLUMNS = {'AdaDetect': ('AdaDetect total discoveries (ktest)', 'AdaDetect False Discoveries'),
                  'Likelihood-ratio oracle': ('Benchmark LR total discoveries (ktest)', 'Benchmark LR false discoveries'),
                  'Supervised CNN': ('Supervised CNN total discoveries (ktest)', 'Supervised CNN false discoveries')}


def summarize(results_dir: str) -> pd.DataFrame:
    results = pd.concat([pd.read_csv(path, sep=r',\s*', engine='python') for path in sorted(glob.glob(os.path.join(results_dir, 'results*.csv')))])
    results.columns = results.columns.str.strip()
    results = results[results['experiment_id'] != 'experiment_id'].dropna(subset=['seed'])
    results['experiment_id'] = results['experiment_id'].astype(str).str.strip()
    auc = get_runs_auc(results_dir)
    rows = []
    for suffix, method in SCORE_FILES.items():
        for path in sorted(glob.glob(os.path.join(results_dir, F"*-{suffix}-scores.csv"))):
            experiment_id = os.path.basename(path)[:-len(F"-{suffix}-scores.csv")]
            scores = pd.read_csv(path, index_col=0).sort_index()
            l, m = int((scores['is_test'] == 0).sum()), int((scores['is_test'] == 1).sum())
            positives = int(scores.loc[scores['is_test'] == 1, 'truth'].sum())
            counted = count_knockoffs(scores['score'].values, scores['truth'].values, l, m, 0.1)
            total, false = counted['total_discoveries'], counted['false_discoveries']
            row = results[results['experiment_id'] == experiment_id]
            if method in RESULT_COLUMNS and len(row):
                assert (int(float(row[RESULT_COLUMNS[method][0]].iloc[0])), int(float(row[RESULT_COLUMNS[method][1]].iloc[0]))) == (total, false), (path, total, false)
            run_auc = auc[(auc['experiment_id'] == experiment_id) & (auc['method'] == method)].iloc[0]
            rows.append(dict(experiment_id=experiment_id, seed=int(run_auc['seed']), method=method, discoveries=total, false=false,
                             tdr=100 * (total - false) / positives if total else 0.0, fdr=100 * false / total if total else 0.0,
                             auc=run_auc['auc'], partial_auc_fdr=run_auc['partial_auc_fdr'], test_positives=positives, test_nulls=m - positives))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', nargs='+', metavar='name=dir', help='A setting name and its results directory')
    args = parser.parse_args()
    pd.set_option('display.width', 220)
    for spec in args.results:
        name, results_dir = spec.split('=')
        runs = summarize(results_dir)
        runs.to_csv(os.path.join(results_dir, 'summary-by-run.csv'), index=False)
        table = runs.groupby('method').agg(seeds=('seed', 'nunique'), td=('tdr', 'mean'), found=('discoveries', lambda d: int((d > 0).sum())),
                                           fdr=('fdr', 'mean'), auc=('auc', 'mean'), pauc=('partial_auc_fdr', 'mean'))
        if 'Likelihood-ratio oracle' in table.index:
            oracle = table.loc['Likelihood-ratio oracle']
            table['td_gap'] = table['td'] - oracle['td']
            table['pauc_gap'] = table['pauc'] - oracle['pauc']
        table = table.sort_values('pauc', ascending=False)
        table.to_csv(os.path.join(results_dir, 'summary.csv'))
        print(F"\n== {name} ({results_dir}); test positives {sorted(runs['test_positives'].unique())}, test nulls {sorted(runs['test_nulls'].unique())}")
        print(table.round(3).to_string())


if __name__ == '__main__':
    main()
