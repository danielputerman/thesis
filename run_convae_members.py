'''
Trains ConvAEs as in run_discovery (VAE Detect's default latent space), with given starting weights, on the data of a
run_experiments seed, without retraining the baselines. Each one is scored with kNN and hitting time on its codes (knockoff
counting), e.g. as the members of an ensemble (see run_ensemble.py). The data and the H0/H1 split are rebuilt from the seed,
as in run_graph_scores.py.

With --train-on h0, the ConvAE is trained on the H0 samples only (a one-class setup: the encoder never sees an H1 sample). kNN and
hitting time are fitted as usual, with the H0 codes labelled 0 and the H1 codes 1.

For each seed, writes {seed}-convae-{knn,hitting-time}-scores.csv to --output-dir, and a summary to convae-results.csv.

Example (sparse setting, the member with model seed offset 100):
    python run_convae_members.py --seeds 0 1 --max-training-size 3000 --max-test-positives 100 --model-seed-offset 100 \\
        --output-dir results/ensemble-sparse/convae-init100
'''
import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader

from discovery import common
from discovery.data import DISCOVERY_DATASETS, ConcatDataset, get_datasets_for_discovery, get_synthetic_h0_h1
from discovery.graph import LatentGraphScoreModel
from discovery.knockoffs import perform_knockoffs
from discovery.models import ConvAE, LatentKNNScoreModel, ScoreModel
from discovery.training import autoencoder_loss, train_VAE
from discovery.vae import get_VAE_codes_for_samples
from run_graph_scores import summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS))
    parser.add_argument('--null-class', type=int, default=0)
    parser.add_argument('--positive-class', type=int, default=6)
    parser.add_argument('--max-training-size', type=int, default=None)
    parser.add_argument('--max-test-size', type=int, default=None)
    parser.add_argument('--max-test-positives', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--latent-dim', type=int, default=32)
    parser.add_argument('--model-seed-offset', type=int, default=0, help="Seeds the model's random numbers with seed + this")
    parser.add_argument('--train-on', default='h0h1', choices=['h0h1', 'h0'], help='Train the ConvAE on H0 + H1 (default) or on H0 only')
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of the kNN score and of the hitting time graph')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    common.DEVICE = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)

    rows = []
    for seed in args.seeds:
        # Same seeding and data calls as run_discovery, so the data and the H0/H1 split are the same as in its runs
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        training_set, test_set, _, _, _, _, positive_size = get_datasets_for_discovery(2, **data_config)
        h0_set, h1_set, h1_set_with_true_targets, k, _, _ = get_synthetic_h0_h1(training_set, test_set, None, None)
        l, m = len(training_set) - k, len(test_set)

        # The same training as VAE Detect's in run_discovery (on H0 + H1, or on H0 only)
        torch.manual_seed(seed + args.model_seed_offset)
        model = ConvAE(args.latent_dim).to(common.DEVICE)
        training_data = ConcatDataset(h0_set, h1_set) if args.train_on == 'h0h1' else h0_set
        loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True)
        model, _, _ = train_VAE(model, loader, autoencoder_loss)

        h0_codes = get_VAE_codes_for_samples(model, DataLoader(h0_set, batch_size=len(h0_set), shuffle=False))['mu']
        h1_codes = get_VAE_codes_for_samples(model, DataLoader(h1_set, batch_size=len(h1_set), shuffle=False))['mu']
        knn = KNeighborsClassifier(n_neighbors=args.n_neighbors).fit(torch.cat((h0_codes, h1_codes)).numpy(),
                                                                     np.r_[np.zeros(len(h0_codes)), np.ones(len(h1_codes))])
        score_models: dict[str, ScoreModel] = {'knn': LatentKNNScoreModel(model, knn),
                                               'hitting-time': LatentGraphScoreModel(model, h0_codes, 'hitting_time', args.n_neighbors)}
        for name, score_model in score_models.items():
            results = perform_knockoffs(score_model, h1_set, h1_set_with_true_targets, l, m, args.alpha)
            results['scores_df'].to_csv(os.path.join(args.output_dir, F"{seed}-convae-{name}-scores.csv"), encoding='utf-8')
            rows.append(summarize(F"ConvAE {name}", seed, results, positive_size, args.alpha))
        print('\n'.join(F"seed {row['seed']} {row['method']:<20} discoveries {row['discoveries']:>4} (false {row['false_discoveries']:>3}), "
                        F"TD% {row['tdr']:5.1f}, AUC {row['auc']:.3f}, partial AUC (FDR range) {row['partial_auc_fdr']:.3f}"
                        for row in rows[-len(score_models):]), flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, 'convae-results.csv'), index=False)


if __name__ == '__main__':
    main()
