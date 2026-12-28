'''
Computes the test-set AUC and two partial AUCs of every finished run out of its saved score CSVs, and plots them.
- partial_auc: the fixed range FPR <= --max-fpr.
- partial_auc_fdr: a range per setting, FPR <= alpha / (1 - alpha) * test positives / test nulls - the most test nulls knockoff
  counting may discover at FDR level alpha, even with every positive discovered.

For each results directory, writes {dir}/auc.csv (one row per run and method). Also writes two figures for all directories:
--figure (ROC, AUC and the fixed-range partial AUC) and --partial-figure (the per-setting partial AUC).
AUC uses the true labels, so it is a diagnostic only.

Example:
    python compute_auc.py results/convae-sparse results/convae-medium results/convae-full \\
        --figure results/auc-roc.png --partial-figure results/partial-auc-fdr.png
'''
import argparse
import os
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from discovery.analysis import get_mean_roc, get_runs_auc

# Colors and line styles per method (validated categorical slots 1-3; line styles add a second, non-color encoding)
METHOD_STYLES: dict[str, dict[str, Any]] = {'VAE Detect': dict(color='#2a78d6', linestyle='-', label='VAE Detect (ConvAE)'),
                 'VAE Detect (hitting time)': dict(color='#eda100', linestyle='-.', label='VAE Detect (hitting time)'),
                 'AdaDetect': dict(color='#eb6834', linestyle='--', label='AdaDetect'),
                 'Supervised CNN': dict(color='#1baf7a', linestyle=':', label='Supervised CNN (reference)'),
                 # Generated data only
                 'Likelihood-ratio oracle': dict(color='#e87ba4', linestyle=(0, (6, 2)), label='Likelihood-ratio oracle')}
SETTING_NAMES: dict[str, str] = {'convae-sparse': 'Sparse: 3000 nulls / test 1000 nulls + 100 positives',
                 'convae-medium': 'Medium: 1000 nulls / test 500 (~250 positives)',
                 'convae-full': 'Full: 5000 nulls / test 2000 (1000 positives)'}
SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'


def style_axes(ax: Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c3c2b7')
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def get_column_width(styles: dict[str, dict[str, Any]]) -> float:
    '''Figure width per setting (inches): wider with more methods, so the per-seed method labels don't collide.'''
    return 5 if len(styles) <= 3 else 1.3 * len(styles)


def plot_per_seed(ax: Axes, runs: pd.DataFrame, column: str, ylabel: str, styles: dict[str, dict[str, Any]] = METHOD_STYLES) -> None:
    '''One column of dots per method (one dot per seed), with the mean as a short bar.'''
    for offset, (method, style) in enumerate(styles.items()):
        values = runs.loc[runs['method'] == method, column]
        if values.empty:
            continue
        ax.scatter([offset] * len(values), values, s=40, color=style['color'], edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.plot([offset - 0.25, offset + 0.25], [values.mean()] * 2, color=TEXT, linewidth=2, zorder=2)
        ax.annotate(F"{values.mean():.3f}", (offset + 0.28, values.mean()), va='center', fontsize=9, color=TEXT)
    ax.set_xticks(range(len(styles)), [style['label'].replace(' (', '\n(') for style in styles.values()], fontsize=8.5)
    ax.set_xlim(-0.5, len(styles) - 0.3)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)


def plot_auc_figure(runs_by_setting: dict[str, pd.DataFrame], path: str, max_fpr: float, styles: dict[str, dict[str, Any]] = METHOD_STYLES,
                    title: str = 'Test-set ROC and AUC - Fashion-MNIST, T-shirt (null) vs Shirt (positive)') -> None:
    '''Row 1: mean test ROC per method (band = min-max over seeds). Row 2: AUC per seed. Row 3: partial AUC (FPR <= max_fpr) per seed.'''
    fig, axes = plt.subplots(3, len(runs_by_setting), figsize=(get_column_width(styles) * len(runs_by_setting), 12.5), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[3, 2, 2]), squeeze=False)
    for column, (setting, runs) in enumerate(runs_by_setting.items()):
        roc_ax, auc_ax, partial_ax = axes[:, column]
        for ax in (roc_ax, auc_ax, partial_ax):
            style_axes(ax)
        roc_ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label='Chance (AUC 0.5)')
        roc_ax.axvline(max_fpr, color=MUTED, linewidth=1, linestyle=(0, (1, 2)), label=F"FPR = {max_fpr:g} (partial AUC covers the left of it)")
        for method, style in styles.items():
            method_runs = runs[runs['method'] == method]
            if method_runs.empty:
                continue
            grid, mean_tpr, min_tpr, max_tpr = get_mean_roc(method_runs['fpr'], method_runs['tpr'])
            roc_ax.fill_between(grid, min_tpr, max_tpr, color=style['color'], alpha=0.12, linewidth=0)
            roc_ax.plot(grid, mean_tpr, color=style['color'], linestyle=style['linestyle'], linewidth=2,
                        label=F"{style['label']}: AUC {method_runs['auc'].mean():.3f}, partial {method_runs['partial_auc'].mean():.3f}")
        roc_ax.set_title(SETTING_NAMES.get(setting, setting), color=TEXT, fontsize=11, loc='left')
        roc_ax.set_xlabel('False positive rate (test nulls above threshold)', color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_ylabel('True positive rate (test positives above threshold)', color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_xlim(0, 1); roc_ax.set_ylim(0, 1.01)
        roc_ax.legend(loc='lower right', fontsize=8.5, frameon=False, labelcolor=TEXT)
        n = runs['seed'].nunique()
        plot_per_seed(auc_ax, runs, 'auc', F"Test AUC per seed (n={n})", styles)
        plot_per_seed(partial_ax, runs, 'partial_auc', F"Partial AUC, FPR ≤ {max_fpr:g} (n={n})", styles)
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, y=0.99, ha='left')
    fig.text(0.01, 0.95, 'Row 1: mean ROC over seeds, band = min-max. Rows 2-3: one dot per seed, bar = mean. Partial AUC is standardized '
             '(0.5 = chance, 1 = perfect). Test samples only; calibration nulls excluded.', color=TEXT_SECONDARY, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_partial_auc_figure(runs_by_setting: dict[str, pd.DataFrame], path: str, alpha: float,
                            styles: dict[str, dict[str, Any]] = METHOD_STYLES, title_prefix: str = 'Partial AUC per setting') -> None:
    '''
    One column per setting, each over that setting's own FPR range. Row 1: mean test ROC inside the range, with the x axis in test
    nulls above the threshold (band = min-max over seeds). Row 2: partial AUC per seed.
    '''
    fig, axes = plt.subplots(2, len(runs_by_setting), figsize=(get_column_width(styles) * len(runs_by_setting), 9), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[3, 2]), squeeze=False)
    for column, (setting, runs) in enumerate(runs_by_setting.items()):
        roc_ax, partial_ax = axes[:, column]
        for ax in (roc_ax, partial_ax):
            style_axes(ax)
        max_fpr, max_nulls = runs['fdr_max_fpr'].iloc[0], runs['fdr_max_test_nulls'].iloc[0]
        test_nulls, test_positives = runs['test_nulls'].mean(), runs['test_positives'].mean()
        grid = np.linspace(0, max_fpr, 201)
        roc_ax.plot(grid * test_nulls, grid, color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label='Chance')
        for method, style in styles.items():
            method_runs = runs[runs['method'] == method]
            if method_runs.empty:
                continue
            _, mean_tpr, min_tpr, max_tpr = get_mean_roc(method_runs['fpr'], method_runs['tpr'], grid)
            roc_ax.fill_between(grid * test_nulls, min_tpr, max_tpr, color=style['color'], alpha=0.12, linewidth=0)
            roc_ax.plot(grid * test_nulls, mean_tpr, color=style['color'], linestyle=style['linestyle'], linewidth=2,
                        label=F"{style['label']}: partial AUC {method_runs['partial_auc_fdr'].mean():.3f}")
        name = SETTING_NAMES.get(setting, setting).split(':')[0]
        roc_ax.set_title(F"{name}: partial AUC over FPR ≤ {max_fpr:.3f}\n= at most {max_nulls:.1f} of {test_nulls:.0f} test nulls\n"
                         F"   ({alpha:g}/{1 - alpha:g} × {test_positives:.0f} test positives)", color=TEXT, fontsize=10.5, loc='left')
        roc_ax.set_xlabel(F"Test nulls above threshold (of {test_nulls:.0f})", color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_ylabel('True positive rate (test positives above threshold)', color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_xlim(0, max_fpr * test_nulls); roc_ax.set_ylim(0, 1.01)
        roc_ax.legend(loc='upper left', fontsize=8.5, frameon=False, labelcolor=TEXT)
        plot_per_seed(partial_ax, runs, 'partial_auc_fdr', F"Partial AUC, FPR ≤ {max_fpr:.3f} (n={runs['seed'].nunique()})", styles)
    fig.suptitle(F"{title_prefix} - the ranking region knockoff counting can use at α = {alpha:g}",
                 color=TEXT, fontsize=13, x=0.01, y=0.99, ha='left')
    fig.text(0.01, 0.945, F"Range: at FDR ≤ α, false ≤ α/(1−α) × true discoveries, so at most α/(1−α) × (test positives) test nulls can "
             'be discovered. Partial AUC is standardized (0.5 = chance, 1 = perfect).\nRow 1: mean ROC over seeds inside the range, '
             'band = min-max. Row 2: one dot per seed, bar = mean. Test samples only; calibration nulls excluded.',
             color=TEXT_SECONDARY, fontsize=9.5, va='top')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dirs', nargs='+', help='Results directories with *-scores.csv files')
    parser.add_argument('--figure', default='auc-roc.png', help='Where to save the ROC/AUC figure')
    parser.add_argument('--partial-figure', default='partial-auc-fdr.png', help='Where to save the per-setting partial AUC figure')
    parser.add_argument('--max-fpr', type=float, default=0.05, help='Fixed FPR range of partial_auc (default: 0.05)')
    parser.add_argument('--alpha', type=float, default=0.1, help='FDR level that sets the range of partial_auc_fdr (default: 0.1)')
    args = parser.parse_args()

    runs_by_setting: dict[str, pd.DataFrame] = {}
    for results_dir in args.results_dirs:
        runs = get_runs_auc(results_dir, args.max_fpr, args.alpha)
        runs[['experiment_id', 'seed', 'method', 'auc', 'partial_auc', 'test_positives', 'test_nulls', 'fdr_max_fpr', 'fdr_max_test_nulls',
              'partial_auc_fdr']].to_csv(os.path.join(results_dir, 'auc.csv'), index=False)
        setting = os.path.basename(os.path.normpath(results_dir))
        runs_by_setting[setting] = runs
        print(F"{setting}: " + ', '.join(F"{method} AUC {group['auc'].mean():.3f} ± {group['auc'].std():.3f}, partial {group['partial_auc'].mean():.3f} ± {group['partial_auc'].std():.3f} (n={len(group)})"
                                         for method, group in runs.groupby('method')))
        print(F"    FDR range FPR <= {runs['fdr_max_fpr'].iloc[0]:.4f} ({runs['fdr_max_test_nulls'].iloc[0]:.1f} of {runs['test_nulls'].mean():.0f} test nulls): "
              + ', '.join(F"{method} {group['partial_auc_fdr'].mean():.3f} ± {group['partial_auc_fdr'].std():.3f}" for method, group in runs.groupby('method')))
    # Only the methods the runs have, so the figure's columns are sized for them
    methods = set(pd.concat(runs_by_setting.values())['method'])
    styles = {method: style for method, style in METHOD_STYLES.items() if method in methods}
    plot_auc_figure(runs_by_setting, args.figure, args.max_fpr, styles)
    plot_partial_auc_figure(runs_by_setting, args.partial_figure, args.alpha, styles)
    print(F"Saved {args.figure} and {args.partial_figure}")


if __name__ == '__main__':
    main()
