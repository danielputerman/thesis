'''
Compares the graph scores (results/fiedler, see run_graph_scores.py) with the three methods of the original runs, at one number of
graph neighbours k: ROC and AUC figures for each setting, and a table of mean results over seeds, for every k.

Writes, to --fiedler-root:
- roc-k{k}.png: mean test ROC, AUC and the fixed-range partial AUC (FPR <= --max-fpr) per setting.
- partial-auc-fdr-k{k}.png: the ROC inside each setting's FDR range, and the partial AUC over it.
- summary.csv: mean discoveries, TD%, FDR, AUC and partial AUCs per setting, method and k, out of the graph-results.csv files.

Example:
    python plot_graph_roc.py --k 10
'''
import argparse
import glob
import os
from typing import Any

import pandas as pd

from compute_auc import SETTING_NAMES, plot_auc_figure, plot_partial_auc_figure
from discovery.analysis import get_runs_auc

SETTINGS = ('sparse', 'medium', 'full') # results/convae-{setting} (original runs) and {fiedler_root}/{setting}/k{k} (graph scores)

# Validated categorical slots 1-5 (light surface); each method also has its own line style, as slots 3-5 are below 3:1 contrast
GRAPH_STYLES: dict[str, dict[str, Any]] = {
    'VAE Detect': dict(color='#2a78d6', linestyle='-', label='VAE Detect (kNN)'),
    'Graph hitting_time': dict(color='#eda100', linestyle='-.', label='Hitting time (graph)'),
    'Graph fiedler': dict(color='#e87ba4', linestyle=(0, (6, 2)), label='Fiedler vector (graph)'),
    'AdaDetect': dict(color='#eb6834', linestyle='--', label='AdaDetect'),
    'Supervised CNN': dict(color='#1baf7a', linestyle=':', label='Supervised CNN (reference)')}


def summarize_graph_results(fiedler_root: str) -> pd.DataFrame:
    '''Mean results over seeds per setting, method and k, from every {fiedler_root}/{setting}/k{k}/graph-results.csv.'''
    frames = []
    for path in glob.glob(os.path.join(fiedler_root, '*', 'k*', 'graph-results.csv')):
        setting, k_folder = path.split(os.sep)[-3:-1]
        frames.append(pd.read_csv(path).assign(setting=setting, k=int(k_folder[1:])))
    results = pd.concat(frames).assign(seeds_with_discoveries=lambda df: df['discoveries'] > 0)
    summary = (results.groupby(['setting', 'method', 'k'])
                      .agg(seeds=('seed', 'size'), seeds_with_discoveries=('seeds_with_discoveries', 'sum'), discoveries=('discoveries', 'mean'),
                           false_discoveries=('false_discoveries', 'mean'), tdr=('tdr', 'mean'), fdr=('fdr', 'mean'), auc=('auc', 'mean'),
                           partial_auc=('partial_auc', 'mean'), partial_auc_fdr=('partial_auc_fdr', 'mean'))
                      .reset_index())
    order = {setting: number for number, setting in enumerate(SETTINGS)}
    return summary.sort_values(['setting', 'method', 'k'], key=lambda column: column.map(order) if column.name == 'setting' else column)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--k', type=int, default=10, help='Graph neighbours per node of the graph scores to plot (default: 10)')
    parser.add_argument('--fiedler-root', default='results/fiedler', help='Root of the graph score results (default: results/fiedler)')
    parser.add_argument('--runs-root', default='results', help='Where the original runs (convae-{setting}) are (default: results)')
    parser.add_argument('--max-fpr', type=float, default=0.05, help='Fixed FPR range of partial_auc (default: 0.05)')
    parser.add_argument('--alpha', type=float, default=0.1, help='FDR level that sets the range of partial_auc_fdr (default: 0.1)')
    args = parser.parse_args()

    runs_by_setting: dict[str, pd.DataFrame] = {}
    for setting in SETTINGS:
        original = get_runs_auc(os.path.join(args.runs_root, F"convae-{setting}"), args.max_fpr, args.alpha)
        graph = get_runs_auc(os.path.join(args.fiedler_root, setting, F"k{args.k}"), args.max_fpr, args.alpha)
        assert original['fdr_max_fpr'].iloc[0] == graph['fdr_max_fpr'].iloc[0], F"{setting}: the runs and graph scores have different test sets"
        runs_by_setting[F"convae-{setting}"] = pd.concat([original, graph], ignore_index=True)

    roc_path = os.path.join(args.fiedler_root, F"roc-k{args.k}.png")
    partial_path = os.path.join(args.fiedler_root, F"partial-auc-fdr-k{args.k}.png")
    plot_auc_figure(runs_by_setting, roc_path, args.max_fpr, GRAPH_STYLES,
                    F"Test-set ROC and AUC - graph scores (k = {args.k}) vs the original methods - Fashion-MNIST, T-shirt (null) vs Shirt (positive)")
    plot_partial_auc_figure(runs_by_setting, partial_path, args.alpha, GRAPH_STYLES, F"Partial AUC per setting, graph scores at k = {args.k}")

    summary = summarize_graph_results(args.fiedler_root)
    summary.to_csv(os.path.join(args.fiedler_root, 'summary.csv'), index=False, float_format='%.4f')
    print(F"Saved {roc_path}, {partial_path} and {os.path.join(args.fiedler_root, 'summary.csv')}")
    print('Settings:', ', '.join(SETTING_NAMES[F"convae-{setting}"] for setting in SETTINGS))


if __name__ == '__main__':
    main()
