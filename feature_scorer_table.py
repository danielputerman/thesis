'''
Features x scorer table: separates the effect of the features from the effect of the scorer. Every cell scores the H1 samples and
goes through knockoff counting exactly as density_ratio.py does:

    features: convae (the run's ConvAE codes), dinov2 (DINOv2 ViT-S/14 CLS token, as density_ratio.py)
    scorers:  hitting_time (kNN graph of H0 and H1, --n-neighbors neighbours, as main), logistic in_sample (density_ratio.py's
              membership classifier, fitted on all H0 against all H1, with the same C selection, then scoring H1)

Validity: as density_ratio.py - only H0 / H1 membership goes into the scores and the choice of C; the truth labels only evaluate.

Checks, recorded in 2x2-checks.csv (score agreement, and TD% / partial AUC then and now):
    - ConvAE hitting time against main's saved scores (--reference-dir; it must reproduce, as in density_ratio.py).
    - Any cell that density_ratio.py already ran, against its {seed}-scores.csv and results.csv in --output-dir.
    - DINOv2 hitting time against encoder_diagnostic.py's dinov2_cls scores (--diagnostic-dir), for the seeds it ran.

Writes, to --output-dir (new files only): {seed}-2x2-scores.csv, 2x2-results.csv (per seed and cell), 2x2.csv (means and seeds
better / worse than ConvAE hitting time), 2x2-checks.csv and 2x2-timing.csv.

Example (medium setting):
    PYTHONPATH=<dir with timm> python feature_scorer_table.py --max-training-size 1000 --max-test-size 500 \\
        --convae-dir results/convae-medium --reference-dir results/fiedler/medium/k50 --cache-dir <feature cache> \\
        --data-root ../../../data --output-dir results/density-ratio/medium
'''
import argparse
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from density_ratio import check_hitting_time, fit_and_score, seed_features, summary
from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.graph import graph_scores
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from run_graph_scores import summarize

FEATURES = ('convae', 'dinov2')
SCORERS = ('hitting_time', 'logistic')


def cell_name(feature: str, scorer: str) -> str:
    '''The cell's method name, as density_ratio.py names the same score.'''
    return F"{feature}-hitting_time" if scorer == 'hitting_time' else F"{feature}-{scorer}-in_sample"


def cell_scores(scorer: str, seed: int, h0: np.ndarray, h1: np.ndarray, n_neighbors: int) -> tuple[np.ndarray, str]:
    '''The scorer's scores of the H1 samples, and the chosen hyperparameters.'''
    if scorer == 'hitting_time':
        return graph_scores(h0, h1, 'hitting_time', n_neighbors), F"k={n_neighbors}"
    return fit_and_score(scorer, seed, h0, h1, h1)


def saved_cell(scores_path: str, results_path: str, column: str, seed: int, method: str) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    '''Scores and the knockoff counting row of a cell saved by an earlier run, when it has them.'''
    scores = None
    if os.path.exists(scores_path):
        frame = pd.read_csv(scores_path)
        scores = frame[column].values if column in frame else None
    row = None
    if os.path.exists(results_path):
        results = pd.read_csv(results_path)
        match = results[(results['seed'] == seed) & (results['method'] == method)]
        if 'encoder' in results: # encoder_diagnostic.py's unsupervised.csv
            match = match[match['encoder'] == 'dinov2_cls']
        row = match.iloc[0].to_dict() if len(match) == 1 else None
    return scores, row


def check_row(source: str, seed: int, method: str, values: np.ndarray, row: dict[str, Any], saved_scores: np.ndarray | None,
              saved_row: dict[str, Any] | None) -> dict[str, Any] | None:
    '''How a cell agrees with an earlier run's scores and results (None if that run doesn't have it).'''
    if saved_scores is None and saved_row is None:
        return None
    max_rel_diff = np.nan if saved_scores is None else float(np.max(np.abs(values - saved_scores) / np.maximum(np.abs(saved_scores), 1e-6)))
    return dict(seed=seed, method=method, source=source, max_rel_diff=max_rel_diff,
                saved_tdr=np.nan if saved_row is None else saved_row['tdr'], tdr=row['tdr'],
                saved_partial_auc_fdr=np.nan if saved_row is None else saved_row['partial_auc_fdr'], partial_auc_fdr=row['partial_auc_fdr'])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS))
    parser.add_argument('--null-class', type=int, default=0)
    parser.add_argument('--positive-class', type=int, default=6)
    parser.add_argument('--max-training-size', type=int, default=None)
    parser.add_argument('--max-test-size', type=int, default=None)
    parser.add_argument('--max-test-positives', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of the hitting time graph (default: 50, as main)')
    parser.add_argument('--convae-dir', required=True, help='Results directory of the ConvAE runs (checkpoints 2-{seed}-*.pt)')
    parser.add_argument('--reference-dir', default=None, help="Main's graph scores of the same runs, to check ConvAE hitting time against")
    parser.add_argument('--diagnostic-dir', default=None, help="encoder_diagnostic.py's output of the same setting, to check DINOv2 hitting time against")
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--feature-device', default='mps', choices=['cpu', 'mps', 'cuda'], help='Device for DINOv2, if not cached')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True, help="density_ratio.py's output of the same setting (its cells are checked)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    common.DEVICE = torch.device(args.feature_device)
    table = pretrained_feature_table('dinov2', args.dataset, (args.null_class, args.positive_class), os.path.join(args.cache_dir, 'dinov2-features.npz'))
    common.DEVICE = torch.device('cpu')
    results: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []

    for seed in args.seeds:
        data = load_seed_data(seed, data_config)
        print(F"Seed {seed}: H0 {len(data.h0_set)}, H1 {len(data.h1_set)} ({int(data.truth.sum())} positives; l={data.l}, m={data.m})", flush=True)
        images = {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()} # The H0/H1 copies carry a graph
        features = seed_features(list(FEATURES), args.convae_dir, seed, images, table)
        seed_scores: dict[str, np.ndarray] = {'is_test': np.r_[np.zeros(data.l), np.ones(data.m)].astype(int), 'truth': data.truth}
        for feature in FEATURES:
            for scorer in SCORERS:
                start = time.time()
                method = cell_name(feature, scorer)
                values, params = cell_scores(scorer, seed, features[feature]['h0'], features[feature]['h1'], args.n_neighbors)
                timing.append(dict(seed=seed, method=method, seconds=time.time() - start))
                if method == 'convae-hitting_time':
                    check_hitting_time(args.reference_dir, seed, values)
                seed_scores[method] = values
                row = summarize(method, seed, count_knockoffs(values, data.truth, data.l, data.m, args.alpha), data.positive_size, args.alpha)
                results.append(dict(row, feature=feature, classifier=scorer, variant='graph' if scorer == 'hitting_time' else 'in_sample'))
                print(F"  {method:<28} TD% {row['tdr']:5.1f}, FDP {row['fdr'] / 100:.3f}, AUC {row['auc']:.3f}, partial AUC {row['partial_auc_fdr']:.3f} "
                      F"[{time.time() - start:.0f}s; {params}]", flush=True)

                sources = [('density_ratio', os.path.join(args.output_dir, F"{seed}-scores.csv"), os.path.join(args.output_dir, 'results.csv'), method, method)]
                if method == 'dinov2-hitting_time' and args.diagnostic_dir is not None:
                    sources.append(('encoder_diagnostic', os.path.join(args.diagnostic_dir, F"{seed}-dinov2_cls-hitting-time-scores.csv"),
                                    os.path.join(args.diagnostic_dir, 'unsupervised.csv'), 'score', 'hitting_time'))
                for source, scores_path, results_path, column, saved_method in sources:
                    check = check_row(source, seed, method, values, row, *saved_cell(scores_path, results_path, column, seed, saved_method))
                    if check is not None:
                        checks.append(check)
                        print(F"    check vs {source}: max relative score difference {check['max_rel_diff']:.1e}, TD% {check['saved_tdr']:.1f} -> "
                              F"{check['tdr']:.1f}, partial AUC {check['saved_partial_auc_fdr']:.4f} -> {check['partial_auc_fdr']:.4f}", flush=True)

        pd.DataFrame(seed_scores).to_csv(os.path.join(args.output_dir, F"{seed}-2x2-scores.csv"), index=False, float_format='%.7g')
        for name, rows in (('2x2-results', results), ('2x2-checks', checks), ('2x2-timing', timing)):
            pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, F"{name}.csv"), index=False)
    table_2x2 = summary(pd.DataFrame(results), None, None, args.n_neighbors)
    table_2x2.to_csv(os.path.join(args.output_dir, '2x2.csv'), index=False, float_format='%.4g')
    print(table_2x2.to_string(index=False, float_format=lambda value: F"{value:.3f}"))


if __name__ == '__main__':
    main()
