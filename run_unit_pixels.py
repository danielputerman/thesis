'''
Pixel feature spaces for the unsupervised scores, with no encoder: each 28x28 image flattened to 784 values, as is (pixels), divided
by its own Euclidean norm (unit_pixels: Euclidean distance then ranks as cosine distance), or standardized per image (its mean
subtracted, divided by its std: Euclidean distance then ranks as correlation distance).

Each feature space is scored with hitting time and kNN P(H1|z) over H0 + H1, as encoder_diagnostic.py does (the same code), and
counted with knockoffs. Every score is a symmetric function of the H1 samples: neither the calibration/test split nor the labels
are used, and the labels only evaluate the results.

The data and the H0/H1 split are rebuilt from the seed, and checked against the committed ConvAE hitting time score files in
--reference-dir (same calibration/test split and labels). Its graph-results.csv gives the reference rows (ConvAE hitting time,
kNN, AdaDetect, supervised CNN) and the paired comparison.

Writes to --output-dir: {seed}-{variant}-{score}-scores.csv (k = --n-neighbors), results.csv (every seed, variant, score and k,
plus the reference rows), summary.csv (means per method, and seeds better / worse than ConvAE hitting time) and timing.csv.

Example (sparse setting):
    python run_unit_pixels.py --max-training-size 3000 --max-test-positives 100 --reference-dir results/fiedler/sparse/k50 \\
        --output-dir results/unit-pixels/sparse
'''
import argparse
import glob
import os
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from discovery import common
from discovery.data import DISCOVERY_DATASETS
from encoder_diagnostic import load_seed_data, unsupervised_rows

FEATURE_VARIANTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    'pixels': lambda x: x,
    'unit_pixels': lambda x: x / np.linalg.norm(x, axis=1, keepdims=True),
    'standardized_pixels': lambda x: (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)}
REFERENCE_METHODS = {'Graph hitting_time': 'ConvAE hitting time', 'VAE Detect (kNN)': 'ConvAE kNN', 'AdaDetect': 'AdaDetect',
                     'Supervised CNN': 'Supervised CNN'}
BASELINE = 'ConvAE hitting time'


def check_split(reference_dir: str, seed: int, truth: np.ndarray, l: int, m: int) -> None:
    '''The rebuilt H1 must have the same calibration/test split and labels as the committed ConvAE hitting time scores.'''
    path, = glob.glob(os.path.join(reference_dir, F"2-{seed}-*-graph-hitting-time-scores.csv"))
    reference = pd.read_csv(path, index_col=0).sort_index() # Back to the H1 order
    assert np.array_equal(reference['truth'].values, truth), F"Seed {seed}: labels differ from {path}"
    assert np.array_equal(reference['is_test'].values, np.r_[np.zeros(l), np.ones(m)]), F"Seed {seed}: split differs from {path}"


def summarize_methods(results: pd.DataFrame, n_neighbors: int) -> pd.DataFrame:
    '''Per method (at k = n_neighbors): means, seeds with discoveries, and seeds better / worse than ConvAE hitting time.'''
    headline = results[(results['k'] == n_neighbors) | results['k'].isna()]
    baseline = headline[headline['method'] == BASELINE].set_index('seed')
    rows = []
    for method, group in headline.groupby('method', sort=False):
        group = group.set_index('seed')
        diff_td = group['tdr'] - baseline.loc[group.index, 'tdr']
        diff_pauc = group['partial_auc_fdr'] - baseline.loc[group.index, 'partial_auc_fdr']
        rows.append(dict(method=method, seeds=len(group), mean_tdr=group['tdr'].mean(), sd_tdr=group['tdr'].std(),
                         seeds_with_discoveries=int((group['discoveries'] > 0).sum()), mean_fdr=group['fdr'].mean(),
                         mean_auc=group['auc'].mean(), mean_partial_auc_fdr=group['partial_auc_fdr'].mean(),
                         td_better=int((diff_td > 0).sum()), td_worse=int((diff_td < 0).sum()),
                         partial_auc_better=int((diff_pauc > 0).sum()), partial_auc_worse=int((diff_pauc < 0).sum())))
    return pd.DataFrame(rows)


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
    parser.add_argument('--variants', nargs='+', default=list(FEATURE_VARIANTS), choices=list(FEATURE_VARIANTS))
    parser.add_argument('--n-neighbors', type=int, default=50, help='k of the headline results (default: 50)')
    parser.add_argument('--sensitivity-k', type=int, nargs='*', default=[10, 20, 100], help='Other k, for unit_pixels only')
    parser.add_argument('--reference-dir', required=True, help='ConvAE graph results at k = --n-neighbors (graph-results.csv, score files)')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    rows: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []

    for seed in args.seeds:
        data = load_seed_data(seed, data_config)
        check_split(args.reference_dir, seed, data.truth, data.l, data.m)
        is_test = np.r_[np.zeros(data.l), np.ones(data.m)].astype(int)
        pixels = {'h0': data.h0_set.data.detach().reshape(len(data.h0_set), -1).numpy().astype(np.float32),
                  'h1': data.h1_set.data.detach().reshape(len(data.h1_set), -1).numpy().astype(np.float32)}
        print(F"Seed {seed}: H0 {len(pixels['h0'])}, H1 {len(pixels['h1'])} ({int(data.truth.sum())} positives; l={data.l}, m={data.m})", flush=True)
        for variant in args.variants:
            features = {name: FEATURE_VARIANTS[variant](values) for name, values in pixels.items()}
            assert all(np.isfinite(values).all() for values in features.values()), F"{variant}: non-finite features"
            for k in [args.n_neighbors] + (args.sensitivity_k if variant == 'unit_pixels' else []):
                start = time.time()
                variant_rows, scores = unsupervised_rows(features, data.truth, data.l, data.m, data.positive_size, seed, args.alpha, k)
                timing.append(dict(seed=seed, variant=variant, k=k, seconds=time.time() - start))
                rows += [dict(row, method=F"{variant} {row['method'].replace('_', ' ')}", variant=variant, score=row['method'], k=k)
                         for row in variant_rows]
                if k == args.n_neighbors:
                    for score, values in scores.items():
                        pd.DataFrame({'score': values, 'is_test': is_test, 'truth': data.truth}).to_csv(
                            os.path.join(args.output_dir, F"{seed}-{variant.replace('_', '-')}-{score.replace('_', '-')}-scores.csv"))
                summary = ', '.join(F"{row['method']} TD% {row['tdr']:.1f} pAUC {row['partial_auc_fdr']:.3f}" for row in variant_rows)
                print(F"  {variant:<20} k={k:<3}: {summary} [{time.time() - start:.1f}s]", flush=True)

    reference = pd.read_csv(os.path.join(args.reference_dir, 'graph-results.csv'))
    reference = reference[reference['method'].isin(list(REFERENCE_METHODS)) & reference['seed'].isin(args.seeds)]
    reference = reference.assign(method=reference['method'].map(REFERENCE_METHODS), variant='reference')
    results = pd.concat([reference, pd.DataFrame(rows)], ignore_index=True)
    results.to_csv(os.path.join(args.output_dir, 'results.csv'), index=False)
    summarize_methods(results, args.n_neighbors).to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False)
    pd.DataFrame(timing).to_csv(os.path.join(args.output_dir, 'timing.csv'), index=False)


if __name__ == '__main__':
    main()
