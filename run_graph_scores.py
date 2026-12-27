'''
Scores finished runs with the graph (Laplacian) scores of discovery/graph.py, reusing each run's trained ConvAE from its checkpoint,
so no model is retrained. The data and the H0/H1 split are rebuilt from the run's seed, which reproduces them exactly. As a check,
the checkpoint's kNN classifier must reproduce the run's saved VAE Detect scores.

For comparison, AdaDetect and the supervised CNN are recounted (knockoff counting) from the run's saved scores, and must
reproduce the discoveries in the run's results file.

For each seed, writes {experiment_id}-graph-{method}-scores.csv to --output-dir, and a summary of all runs to graph-results.csv.

Example (sparse setting, seeds 0 and 1):
    python run_graph_scores.py results/convae-sparse --seeds 0 1 --dataset fashion_mnist --null-class 0 --positive-class 6 \\
        --max-training-size 3000 --max-test-positives 100 --output-dir results/graph-sparse
'''
import argparse
import glob
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from discovery import common
from discovery.analysis import get_fdr_max_fpr, get_test_roc
from discovery.data import DISCOVERY_DATASETS, get_datasets_for_discovery, get_synthetic_h0_h1
from discovery.graph import GRAPH_METHODS, graph_scores
from discovery.knockoffs import KnockoffResults, calc_discovery_rates, count_knockoffs, perform_knockoffs
from discovery.models import ConvAE, LatentKNNScoreModel
from discovery.vae import get_VAE_codes_for_samples


# Saved score file suffix -> (method name, results file column prefixes of total and false discoveries)
SAVED_BASELINES: dict[str, tuple[str, str, str]] = {
    'adadetect': ('AdaDetect', 'AdaDetect total discoveries (ktest)', 'AdaDetect False Discoveries'),
    'supervised-cnn': ('Supervised CNN', 'Supervised CNN total discoveries (ktest)', 'Supervised CNN false discoveries')}


def recount_saved_baselines(results_dir: str, experiment_id: str, seed: int, l: int, m: int, positive_size: int,
                            alpha: float) -> list[dict]:
    '''Summary rows of AdaDetect and the supervised CNN, recounted from the run's saved scores (and checked against its results file).'''
    run_results = pd.read_csv(os.path.join(results_dir, 'results.csv'), sep=r'\s*,\s*', engine='python')
    run_row = run_results[run_results['experiment_id'].str.strip() == experiment_id]
    assert len(run_row) == 1, F"{experiment_id} not found in {results_dir}/results.csv"
    rows = []
    for suffix, (method, total_column, false_column) in SAVED_BASELINES.items():
        saved = pd.read_csv(os.path.join(results_dir, F"{experiment_id}-{suffix}-scores.csv"), index_col=0).sort_index() # Original order
        results = count_knockoffs(saved['score'].values, saved['truth'].values, l, m, alpha)
        expected = (int(run_row[total_column].iloc[0]), int(run_row[false_column].iloc[0]))
        assert (results['total_discoveries'], results['false_discoveries']) == expected, \
            F"Seed {seed} {method}: recounted discoveries {results['total_discoveries']} / {results['false_discoveries']} != saved {expected}"
        rows.append(summarize(method, seed, results, positive_size, alpha))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dir', help='Results directory of the runs (with {experiment_id}.pt and score CSVs)')
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS))
    parser.add_argument('--null-class', type=int, default=0)
    parser.add_argument('--positive-class', type=int, default=6)
    parser.add_argument('--max-training-size', type=int, default=None)
    parser.add_argument('--max-test-size', type=int, default=None)
    parser.add_argument('--max-test-positives', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--methods', nargs='+', default=['fiedler', 'hitting_time'], choices=GRAPH_METHODS,
                        help='Graph scores to compute (default: fiedler hitting_time)')
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours per node in the kNN graph (default: 50)')
    parser.add_argument('--beta', type=float, default=0.99, help='Label spreading: how far labels spread (0-1)')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def summarize(method: str, seed: int, results: KnockoffResults, positive_size: int, alpha: float) -> dict:
    '''One summary row: discoveries, rates, AUC and partial AUCs of a method's scores.'''
    rates = calc_discovery_rates(results['total_discoveries'], results['false_discoveries'], positive_size)
    test_df = results['scores_df'][results['scores_df']['is_test'] == 1]
    fdr_max_fpr, _ = get_fdr_max_fpr((test_df['truth'] == 1).sum(), (test_df['truth'] == 0).sum(), alpha)
    auc, partial_auc, _, _ = get_test_roc(results['scores_df'])
    _, partial_auc_fdr, _, _ = get_test_roc(results['scores_df'], fdr_max_fpr)
    return dict(seed=seed, method=method, discoveries=results['total_discoveries'], false_discoveries=results['false_discoveries'],
                fdp=results['fdp'], fdr=rates['fdr'], tdr=rates['tdr'], auc=auc, partial_auc=partial_auc, partial_auc_fdr=partial_auc_fdr)


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)

    rows = []
    for seed in args.seeds:
        checkpoint_path, = glob.glob(os.path.join(args.results_dir, F"2-{seed}-*.pt"))
        experiment_id = os.path.basename(checkpoint_path)[:-len('.pt')]
        checkpoint = torch.load(checkpoint_path, weights_only=False)

        # Same seeding and data calls as run_discovery, so the data and the H0/H1 split are the same as in the run
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        training_set, test_set, _, _, _, _, positive_size = get_datasets_for_discovery(2, **data_config)
        h0_set, h1_set, h1_set_with_true_targets, k, _, _ = get_synthetic_h0_h1(training_set, test_set, None, None)
        l, m = len(training_set) - k, len(test_set)

        state_dict = checkpoint['vae_detect_model_state_dict']
        encoder = ConvAE(latent_dim=state_dict['encoder.5.weight'].shape[0])
        encoder.load_state_dict(state_dict)
        encoder.eval()

        # Check: the run's kNN classifier reproduces its saved VAE Detect scores
        knn_results = perform_knockoffs(LatentKNNScoreModel(encoder, checkpoint['vae_detect_knn']), h1_set, h1_set_with_true_targets, l, m, args.alpha)
        saved_scores = pd.read_csv(os.path.join(args.results_dir, F"{experiment_id}-vae-detect-knn-scores.csv"), index_col=0)
        assert np.allclose(knn_results['scores_df'].sort_index()['score'].values, saved_scores.sort_index()['score'].values), \
            F"Seed {seed}: rebuilt data / ConvAE don't reproduce the saved kNN scores"
        rows.append(summarize('VAE Detect (kNN)', seed, knn_results, positive_size, args.alpha))
        rows += recount_saved_baselines(args.results_dir, experiment_id, seed, l, m, positive_size, args.alpha)

        # One graph over the H0 codes and all the H1 codes together, as in run_discovery. The H1 samples are encoded first, as
        # scoring them in batches (perform_knockoffs) would build a separate graph per batch.
        h0_codes = get_VAE_codes_for_samples(encoder, DataLoader(h0_set, batch_size=len(h0_set), shuffle=False))['mu'].numpy()
        h1_codes = get_VAE_codes_for_samples(encoder, DataLoader(h1_set, batch_size=len(h1_set), shuffle=False))['mu'].numpy()
        for method in args.methods:
            scores = graph_scores(h0_codes, h1_codes, method, args.n_neighbors, args.beta)
            results = count_knockoffs(scores, h1_set_with_true_targets.targets.numpy(), l, m, args.alpha)
            results['scores_df'].to_csv(os.path.join(args.output_dir, F"{experiment_id}-graph-{method.replace('_', '-')}-scores.csv"), encoding='utf-8')
            rows.append(summarize(F"Graph {method}", seed, results, positive_size, args.alpha))
        print('\n'.join(F"seed {row['seed']} {row['method']:<24} discoveries {row['discoveries']:>4} (false {row['false_discoveries']:>3}), "
                        F"TD% {row['tdr']:5.1f}, AUC {row['auc']:.3f}, partial AUC (FDR range) {row['partial_auc_fdr']:.3f}"
                        for row in rows[-1 - len(SAVED_BASELINES) - len(args.methods):]), flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, 'graph-results.csv'), index=False)


if __name__ == '__main__':
    main()
