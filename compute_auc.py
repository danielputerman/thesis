'''
Computes the test-set AUC of every finished run out of its saved score CSVs, and plots the ROC curves and per-seed AUCs.

For each results directory, writes {dir}/auc.csv (one row per run and method). Also writes one figure for all directories.
AUC uses the true labels, so it is a diagnostic only.

Example:
    python compute_auc.py results/convae-sparse results/convae-medium results/convae-full --figure results/auc-roc.png
'''
import argparse
import os

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from discovery.analysis import get_mean_roc, get_runs_auc

# Colors and line styles per method (validated categorical slots 1-3; line styles add a second, non-color encoding)
METHOD_STYLES = {'VAE Detect': dict(color='#2a78d6', linestyle='-', label='VAE Detect (ConvAE)'),
                 'AdaDetect': dict(color='#eb6834', linestyle='--', label='AdaDetect'),
                 'Supervised CNN': dict(color='#1baf7a', linestyle=':', label='Supervised CNN (reference)')}
SETTING_NAMES = {'convae-sparse': 'Sparse: 3000 nulls / test 1000 nulls + 100 positives',
                 'convae-medium': 'Medium: 1000 nulls / test 500 (~250 positives)',
                 'convae-full': 'Full: 5000 nulls / test 2000 (1000 positives)'}
SURFACE, TEXT, TEXT_SECONDARY, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c3c2b7')
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_auc_figure(runs_by_setting, path):
    '''Top row: mean test ROC per method (band = min-max over seeds). Bottom row: AUC per seed.'''
    fig, axes = plt.subplots(2, len(runs_by_setting), figsize=(5 * len(runs_by_setting), 9), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[3, 2]), squeeze=False)
    for column, (setting, runs) in enumerate(runs_by_setting.items()):
        roc_ax, auc_ax = axes[0, column], axes[1, column]
        style_axes(roc_ax); style_axes(auc_ax)
        roc_ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label='Chance (AUC 0.5)')
        for offset, (method, style) in enumerate(METHOD_STYLES.items()):
            method_runs = runs[runs['method'] == method]
            if method_runs.empty:
                continue
            grid, mean_tpr, min_tpr, max_tpr = get_mean_roc(method_runs['fpr'], method_runs['tpr'])
            mean_auc, std_auc = method_runs['auc'].mean(), method_runs['auc'].std()
            roc_ax.fill_between(grid, min_tpr, max_tpr, color=style['color'], alpha=0.12, linewidth=0)
            roc_ax.plot(grid, mean_tpr, color=style['color'], linestyle=style['linestyle'], linewidth=2,
                        label=F"{style['label']}: AUC {mean_auc:.3f} ± {std_auc:.3f}")
            # Per-seed AUCs, one column of dots per method, with the mean as a short bar
            auc_ax.scatter([offset] * len(method_runs), method_runs['auc'], s=40, color=style['color'], edgecolors=SURFACE, linewidths=1.5, zorder=3)
            auc_ax.plot([offset - 0.25, offset + 0.25], [mean_auc] * 2, color=TEXT, linewidth=2, zorder=2)
            auc_ax.annotate(F"{mean_auc:.3f}", (offset + 0.28, mean_auc), va='center', fontsize=9, color=TEXT)
        roc_ax.set_title(SETTING_NAMES.get(setting, setting), color=TEXT, fontsize=11, loc='left')
        roc_ax.set_xlabel('False positive rate (test nulls above threshold)', color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_ylabel('True positive rate (test positives above threshold)', color=TEXT_SECONDARY, fontsize=9)
        roc_ax.set_xlim(0, 1); roc_ax.set_ylim(0, 1.01)
        roc_ax.legend(loc='lower right', fontsize=8.5, frameon=False, labelcolor=TEXT)
        auc_ax.set_xticks(range(len(METHOD_STYLES)), [style['label'].replace(' (', '\n(') for style in METHOD_STYLES.values()], fontsize=8.5)
        auc_ax.set_xlim(-0.5, len(METHOD_STYLES) - 0.3)
        auc_ax.set_ylabel(F"Test AUC per seed (n={runs['seed'].nunique()})", color=TEXT_SECONDARY, fontsize=9)
    fig.suptitle('Test-set ROC and AUC - Fashion-MNIST, T-shirt (null) vs Shirt (positive)', color=TEXT, fontsize=13, x=0.01, y=0.985, ha='left')
    fig.text(0.01, 0.935, 'Top: mean ROC over seeds, band = min-max. Bottom: one dot per seed, bar = mean. '
             'Test samples only; calibration nulls excluded.', color=TEXT_SECONDARY, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dirs', nargs='+', help='Results directories with *-scores.csv files')
    parser.add_argument('--figure', default='auc-roc.png', help='Where to save the ROC/AUC figure')
    args = parser.parse_args()

    runs_by_setting = {}
    for results_dir in args.results_dirs:
        runs = get_runs_auc(results_dir)
        runs[['experiment_id', 'seed', 'method', 'auc']].to_csv(os.path.join(results_dir, 'auc.csv'), index=False)
        setting = os.path.basename(os.path.normpath(results_dir))
        runs_by_setting[setting] = runs
        print(F"{setting}: " + ', '.join(F"{method} {group['auc'].mean():.3f} ± {group['auc'].std():.3f} (n={len(group)})"
                                         for method, group in runs.groupby('method')))
    plot_auc_figure(runs_by_setting, args.figure)
    print(F"Saved {args.figure}")


if __name__ == '__main__':
    main()
