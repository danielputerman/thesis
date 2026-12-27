'''
Scores finished runs over residual codes (discovery/residual.py): the run's ConvAE (from its checkpoint, so z is the same as in the
run) gives z and the residuals x - x_hat; a small residual autoencoder gives z_res. Hitting time and kNN scores (50 neighbours) are
computed over z alone, z_res alone, (z, w * z_res) and (z, w * reconstruction error), then knockoff counted.

As checks, z alone must reproduce the run's saved kNN scores and the committed graph hitting time scores (--check-dir).
An offline diagnostic (it uses the truth, never the knockoff counting) measures how many of the positives z ranks low the
combined codes lift into the top, and how separable the codes are with labels (cross-validated logistic regression).

Example (sparse setting):
    python run_residual_scores.py /path/to/results/convae-sparse --seeds 0 1 --max-training-size 3000 --max-test-positives 100 \\
        --check-dir results/fiedler/sparse/k50 --output-dir results/residual-sparse
'''
import argparse
import glob
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from discovery import common
from discovery.data import DISCOVERY_DATASETS, get_datasets_for_discovery, get_synthetic_h0_h1
from discovery.graph import graph_scores
from discovery.knockoffs import count_knockoffs
from discovery.models import ConvAE
from discovery.residual import combine_codes, get_reconstructions, get_residuals, train_residual_ae
from run_graph_scores import summarize


RESIDUAL_MODELS: tuple[tuple[str, int], ...] = (('h0h1', 8), ('h0h1', 16), ('h0', 16)) # (trained on, latent size)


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
    parser.add_argument('--n-neighbors', type=int, default=50)
    parser.add_argument('--weights', type=float, nargs='+', default=[0.5, 1.0, 2.0], help='Residual block weights relative to z')
    parser.add_argument('--error-weights', type=float, nargs='+', default=[0.25, 1.0], help='Reconstruction error weights relative to z')
    parser.add_argument('--variants', nargs='+', default=None, help='Only these variants (plus z); default: all')
    parser.add_argument('--residual-epochs', type=int, default=10)
    parser.add_argument('--check-dir', default=None, help='Committed graph scores ({id}-graph-hitting-time-scores.csv) z must reproduce')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def knn_score(h0_codes: np.ndarray, h1_codes: np.ndarray, n_neighbors: int) -> np.ndarray:
    '''Share of H1 codes among each H1 code's nearest codes (as VAE Detect's kNN score).'''
    knn = KNeighborsClassifier(n_neighbors=n_neighbors).fit(np.vstack((h0_codes, h1_codes)), np.r_[np.zeros(len(h0_codes)), np.ones(len(h1_codes))])
    return knn.predict_proba(h1_codes)[:, 1]


def reconstruction_error(convae: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    '''Per-sample reconstruction error, as a one-column array: the ConvAE's loss (binary cross-entropy summed over the pixels).'''
    _, reconstructions = get_reconstructions(convae, images)
    x = images.detach().cpu().reshape(len(images), -1).float()
    return torch.nn.functional.binary_cross_entropy(reconstructions, x, reduction='none').sum(dim=1, keepdim=True).numpy()


def labelled_auc(codes: np.ndarray, truth: np.ndarray, seed: int) -> float:
    '''Offline diagnostic: cross-validated AUC of a logistic regression on the codes, given the truth (5 stratified folds).'''
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return float(roc_auc_score(truth, cross_val_predict(model, codes, truth, cv=folds, method='predict_proba')[:, 1]))


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)

    rows, lift_rows = [], []
    for seed in args.seeds:
        started = time.time()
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
        truth = h1_set_with_true_targets.targets.numpy()

        state_dict = checkpoint['vae_detect_model_state_dict']
        convae = ConvAE(latent_dim=state_dict['encoder.5.weight'].shape[0])
        convae.load_state_dict(state_dict)
        h0_z_t, h0_residuals = get_residuals(convae, h0_set.data)
        h1_z_t, h1_residuals = get_residuals(convae, h1_set.data)
        h0_z, h1_z = h0_z_t.numpy(), h1_z_t.numpy()
        # Per-sample reconstruction error: the ConvAE's loss (binary cross-entropy summed over pixels)
        h0_error, h1_error = (reconstruction_error(convae, images) for images in (h0_set.data, h1_set.data))

        codes: dict[str, tuple[np.ndarray, np.ndarray]] = {'z': (h0_z, h1_z)}
        for train_on, latent_dim in RESIDUAL_MODELS:
            tag = F"res{latent_dim}-{train_on}"
            training_residuals = h0_residuals if train_on == 'h0' else torch.cat((h0_residuals, h1_residuals))
            residual_ae = train_residual_ae(training_residuals, latent_dim, seed=1000 * seed + latent_dim + (500 if train_on == 'h0' else 0),
                                            epochs=args.residual_epochs)
            h0_res, h1_res = (get_reconstructions(residual_ae, residuals)[0].numpy() for residuals in (h0_residuals, h1_residuals))
            codes[F"z_res {tag}"] = (h0_res, h1_res)
            for weight in args.weights:
                codes[F"z + {tag} w{weight:g}"] = combine_codes(h0_z, h1_z, h0_res, h1_res, weight)
        for weight in args.error_weights:
            codes[F"z + error w{weight:g}"] = combine_codes(h0_z, h1_z, h0_error, h1_error, weight)
        if args.variants is not None:
            codes = {name: value for name, value in codes.items() if name == 'z' or name in args.variants}

        seed_scores = pd.DataFrame({'is_test': np.r_[np.zeros(l, dtype=int), np.ones(m, dtype=int)], 'truth': truth})
        for name, (h0_codes, h1_codes) in codes.items():
            for score_name, scores in (('hitting time', graph_scores(h0_codes, h1_codes, 'hitting_time', args.n_neighbors)),
                                       ('kNN', knn_score(h0_codes, h1_codes, args.n_neighbors))):
                seed_scores[F"{name} | {score_name}"] = scores
                row = summarize(F"{name} | {score_name}", seed, count_knockoffs(scores, truth, l, m, args.alpha), positive_size, args.alpha)
                rows.append(dict(row, code=name, score=score_name))

        # Checks: z alone reproduces the run's saved kNN scores and the committed hitting time scores
        saved_knn = pd.read_csv(os.path.join(args.results_dir, F"{experiment_id}-vae-detect-knn-scores.csv"), index_col=0).sort_index()
        assert np.allclose(seed_scores['z | kNN'].values, saved_knn['score'].values), F"Seed {seed}: z kNN scores differ from the saved ones"
        if args.check_dir is not None:
            # Up to floating-point noise (threaded distance sums can differ in the last bit), and the same discoveries
            committed = pd.read_csv(os.path.join(args.check_dir, F"{experiment_id}-graph-hitting-time-scores.csv"), index_col=0).sort_index()
            assert np.allclose(seed_scores['z | hitting time'].values, committed['score'].values, rtol=1e-10, atol=0), \
                F"Seed {seed}: z hitting time scores differ from {args.check_dir}"
            committed_rows = pd.read_csv(os.path.join(args.check_dir, 'graph-results.csv'))
            committed_row = committed_rows[(committed_rows['seed'] == seed) & (committed_rows['method'] == 'Graph hitting_time')].iloc[0]
            z_row = next(row for row in rows if row['seed'] == seed and row['method'] == 'z | hitting time')
            assert (z_row['discoveries'], z_row['false_discoveries']) == (committed_row['discoveries'], committed_row['false_discoveries']), \
                F"Seed {seed}: z hitting time discoveries differ from {args.check_dir}"

        # Offline lift diagnostic (uses the truth): of the positives z's hitting time ranks below the H1 median, the share each code's
        # hitting time puts in its top n_positives (the size of the top a perfect score would fill with positives)
        n_positives = int(truth.sum())
        z_ranks = rankdata(seed_scores['z | hitting time'].values)
        missed = (truth == 1) & (z_ranks <= np.median(z_ranks))
        for name in codes:
            ranks = rankdata(seed_scores[F"{name} | hitting time"].values)
            in_top = ranks > len(ranks) - n_positives
            lift_rows.append(dict(seed=seed, code=name, missed_positives=int(missed.sum()), missed_lifted_to_top=float(in_top[missed].mean()),
                                  positives_in_top=float(in_top[truth == 1].mean()), nulls_in_top=int(in_top[truth == 0].sum()),
                                  labelled_auc=labelled_auc(codes[name][1], truth, seed) if name in ('z', 'z_res res16-h0h1', 'z + res16-h0h1 w1') else np.nan))
        seed_scores.to_csv(os.path.join(args.output_dir, F"{experiment_id}-residual-scores.csv"), encoding='utf-8')
        z_row = next(row for row in rows if row['seed'] == seed and row['method'] == 'z | hitting time')
        print(F"seed {seed}: done in {time.time() - started:.0f}s, z hitting time TD% {z_row['tdr']:.1f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, 'residual-results.csv'), index=False)
        pd.DataFrame(lift_rows).to_csv(os.path.join(args.output_dir, 'lift-diagnostic.csv'), index=False)


if __name__ == '__main__':
    main()
