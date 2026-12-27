'''
Trains only the mixture-prior VAE (discovery/mixture_vae.py) on the data of a run_experiments seed, without retraining the
baselines, and scores the H1 samples with its responsibility, and with kNN and hitting time on its codes (knockoff counting).
The data and the H0/H1 split are rebuilt from the seed, as in run_graph_scores.py. The model's random numbers differ from a
run_experiments --latent-model mixture_vae run (there the baselines are trained first), so each seed's results differ from it.

For each seed, writes {seed}-mixture-vae-{responsibility,knn,hitting-time}-scores.csv to --output-dir, and a summary of all runs
to mixture-results.csv, with the learned positive share pi after each epoch, the share of positives the model puts in p1, and
the mean ELBO of the H1 samples under the mixture prior and under p0 alone (selection criteria, which use neither the
calibration/test split nor the truth). With --save-checkpoints, also saves each seed's model as {seed}-mixture-vae.pt.

Example (sparse setting, both collapse fixes):
    python run_mixture_vae.py --seeds 0 1 --max-training-size 3000 --max-test-positives 100 --warmup-epochs 5 \\
        --positive-components 3 --output-dir results/mixture-vae-sparse/both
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
from discovery.mixture_vae import MixturePriorVAE, MixtureResponsibilityScoreModel, get_elbos, get_posteriors, train_mixture_vae
from discovery.models import LatentKNNScoreModel, ScoreModel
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
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--warmup-epochs', type=int, default=0, help='Epochs before the first fit of p1 (only p0 is fitted until then)')
    parser.add_argument('--positive-components', type=int, default=1, help='Normals in p1')
    parser.add_argument('--positive-share-prior', type=float, nargs=2, default=[1, 10], metavar=('A', 'B'),
                        help='The Beta(a, b) prior on pi (default: 1 10)')
    parser.add_argument('--initial-positive-share', type=float, default=None,
                        help="Where pi starts in each fresh start of p1 (default: the prior's mean)")
    parser.add_argument('--positive-distribution', default='normal', choices=['normal', 'student_t'], help="p1's distribution")
    parser.add_argument('--positive-dof', type=float, default=10, help="Degrees of freedom of a Student-t p1 (fixed)")
    parser.add_argument('--positive-starts', type=int, default=0,
                        help='Extra random starts of each EM fit of p1; the fit with the highest H1 objective is kept')
    parser.add_argument('--model-seed-offset', type=int, default=0,
                        help="Seeds the model's random numbers with seed + this, to test the sensitivity to them on the same data")
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of the kNN score and of the hitting time graph')
    parser.add_argument('--save-checkpoints', action='store_true', help="Save each seed's model state dict")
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

        torch.manual_seed(seed + args.model_seed_offset) # The same model random numbers for every variant of a seed
        model = MixturePriorVAE(args.latent_dim, positive_components=args.positive_components,
                                positive_share_prior=(args.positive_share_prior[0], args.positive_share_prior[1]),
                                initial_positive_share=args.initial_positive_share, positive_distribution=args.positive_distribution,
                                positive_dof=args.positive_dof).to(common.DEVICE)
        loader = DataLoader(ConcatDataset(h0_set, h1_set), batch_size=args.batch_size, shuffle=True)
        model, _, _ = train_mixture_vae(model, loader, h0_set.data, h1_set.data, epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                                        positive_starts=args.positive_starts)

        # Share of the positives which the model puts in p1 (responsibility above 1/2)
        h1_mean, h1_var = get_posteriors(model, h1_set.data)
        in_positive = (model.positive_log_odds(h1_mean, h1_var) > 0).cpu().numpy()
        is_positive = h1_set_with_true_targets.targets.numpy() == 1
        mixture_elbos, null_elbos = get_elbos(model, h1_set.data)
        run_info = dict(positive_share=model.positive_share.item(), positives_in_p1=in_positive[is_positive].mean(),
                        nulls_in_p1=in_positive[~is_positive].mean(), h1_elbo=mixture_elbos.mean().item(),
                        h1_elbo_null_only=null_elbos.mean().item(), h1_elbo_gain=(mixture_elbos - null_elbos).mean().item(),
                        pi_by_epoch=' '.join(F"{share:.4f}" for share in model.positive_share_history))
        if args.save_checkpoints:
            torch.save(model.state_dict(), os.path.join(args.output_dir, F"{seed}-mixture-vae.pt"))

        h0_codes = get_posteriors(model, h0_set.data)[0].cpu()
        knn = KNeighborsClassifier(n_neighbors=args.n_neighbors).fit(torch.cat((h0_codes, h1_mean.cpu())).numpy(),
                                                                     np.r_[np.zeros(len(h0_codes)), np.ones(len(h1_mean))])
        score_models: dict[str, ScoreModel] = {
            'responsibility': MixtureResponsibilityScoreModel(model),
            'knn': LatentKNNScoreModel(model, knn),
            'hitting-time': LatentGraphScoreModel(model, h0_codes, 'hitting_time', args.n_neighbors)}
        for name, score_model in score_models.items():
            results = perform_knockoffs(score_model, h1_set, h1_set_with_true_targets, l, m, args.alpha)
            results['scores_df'].to_csv(os.path.join(args.output_dir, F"{seed}-mixture-vae-{name}-scores.csv"), encoding='utf-8')
            rows.append(summarize(F"Mixture VAE {name}", seed, results, positive_size, args.alpha) | run_info)
        print('\n'.join(F"seed {row['seed']} {row['method']:<28} discoveries {row['discoveries']:>4} (false {row['false_discoveries']:>3}), "
                        F"TD% {row['tdr']:5.1f}, AUC {row['auc']:.3f}, partial AUC (FDR range) {row['partial_auc_fdr']:.3f}"
                        for row in rows[-len(score_models):]), flush=True)
        print(F"seed {seed}: pi = {run_info['positive_share']:.4f}, positives in p1 {run_info['positives_in_p1']:.2f}, "
              F"nulls in p1 {run_info['nulls_in_p1']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, 'mixture-results.csv'), index=False)


if __name__ == '__main__':
    main()
