'''
Null probes (see discovery/null_probes.py): extra known nulls (A = A1 + A2) inside H1 reveal null variation that the ConvAE's
scores mistake for novelty. A1 finds the failures and fits a correction, A2 only chooses its settings (the AUC of the B + test
pool against A2), and knockoff counting then uses the calibration nulls B and the test samples exactly as run_discovery does.

Methods, each scored by hitting time and by kNN P(H1|z):
- control: the ConvAE trained on H0 + H1 with the probes in H1, no correction
- projection: correction 1 (failure directions projected out of the codes), settings chosen by the proxy
- pull-back: correction 2 (fine-tuning that pulls failing probes toward H0), settings chosen by the proxy
Both corrections can choose "no change" (the control), if no setting has a higher proxy.

Writes to --output-dir: {seed}-{method}-{score}-scores.csv (B + test, knockoff format), results.csv (one row per seed and method),
settings.csv (the chosen settings), grid.csv (every setting tried, with its proxy and, for evaluation only, its test AUCs),
{seed}-convae.pt, and summary.csv (means over seeds, with the committed reference).

Example (sparse, seeds 0-9):
    python run_null_probes.py --seeds 0 1 2 3 4 5 6 7 8 9 --output-dir results/null-probes/sparse
'''
import argparse
import glob
import os
import time
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader

from discovery import common
from discovery.analysis import get_fdr_max_fpr, get_test_roc
from discovery.data import ConcatDataset
from discovery.knockoffs import count_knockoffs
from discovery.models import ConvAE, LatentKNNScoreModel
from discovery.null_probes import (PROBE_SCORES, ProbeData, ProbeScore, encode, failing, get_probe_data, projection_rounds,
                                   proxy_auc, pull_back_finetune, score_h1)
from discovery.training import autoencoder_loss, train_VAE
from run_graph_scores import summarize

REFERENCE_METHODS = {'hitting_time': 'Graph hitting_time', 'knn': 'VAE Detect (kNN)'} # Committed graph-results.csv method names
REFERENCE_SCORE_FILES = {'hitting_time': 'graph-hitting-time', 'knn': 'vae-detect-knn'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--max-training-size', type=int, default=3000, help='Null training samples, H0 + calibration (sparse: 3000)')
    parser.add_argument('--max-test-positives', type=int, default=100)
    parser.add_argument('--a1-size', type=int, default=500, help='Probes that find failures and fit the correction')
    parser.add_argument('--a2-size', type=int, default=500, help='Held-out probes that choose the settings')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of both scores (graph and kNN classifier)')
    parser.add_argument('--n-reference', type=int, default=10, help='Nearest H0 codes each failing probe is compared with')
    parser.add_argument('--quantiles', type=float, nargs='+', default=[0.1, 0.2, 0.3], help='Failure rule: top share of A1 scores')
    parser.add_argument('--ranks', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8], help='Projection: directions removed per round')
    parser.add_argument('--rounds', type=int, default=3, help='Projection: most rounds')
    parser.add_argument('--weights', type=float, nargs='+', default=[1, 10, 100], help='Pull-back loss weights (lambda); 0 is always tried')
    parser.add_argument('--finetune-epochs', type=int, default=3)
    parser.add_argument('--no-pull-back', action='store_true', help='Skip correction 2')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--reference-dir', default='results/convae-sparse', help="The committed run, to check B and test are its sets")
    parser.add_argument('--reference-graph-dir', default='results/fiedler/sparse/k50', help='Committed graph scores (the reference)')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--summarize-only', action='store_true', help="Only rebuild summary.csv from the output directory's results")
    return parser.parse_args()


def check_against_reference(seed: int, data: ProbeData, reference_dir: str) -> None:
    '''The committed run's ConvAE and kNN classifier must reproduce its saved kNN scores on this seed's B + test.'''
    checkpoint_path, = glob.glob(os.path.join(reference_dir, F"2-{seed}-*.pt"))
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    state_dict = checkpoint['vae_detect_model_state_dict']
    encoder = ConvAE(latent_dim=state_dict['encoder.5.weight'].shape[0])
    encoder.load_state_dict(state_dict)
    encoder.eval()
    with torch.no_grad():
        _, scores = LatentKNNScoreModel(encoder, checkpoint['vae_detect_knn'])(data.h1_set.data[data.pool])
    saved = pd.read_csv(checkpoint_path[:-len('.pt')] + '-vae-detect-knn-scores.csv', index_col=0).sort_index()
    assert np.allclose(scores[:, 1].numpy(), saved['score'].values) and np.array_equal(data.truth, saved['truth'].values), \
        F"Seed {seed}: B + test are not the committed run's"


def test_aucs(pool_scores: np.ndarray, data: ProbeData, alpha: float) -> tuple[float, float]:
    '''Evaluation only (uses the truth): test AUC and the partial AUC over knockoff counting's FPR range.'''
    scores_df = pd.DataFrame(dict(score=pool_scores, is_test=np.r_[np.zeros(data.l), np.ones(data.m)], truth=data.truth))
    test_truth = data.truth[data.l:]
    max_fpr, _ = get_fdr_max_fpr((test_truth == 1).sum(), (test_truth == 0).sum(), alpha)
    auc, _, _, _ = get_test_roc(scores_df)
    _, partial_auc, _, _ = get_test_roc(scores_df, max_fpr)
    return auc, partial_auc


def calibration_ks(pool_scores: np.ndarray, data: ProbeData) -> float:
    '''Evaluation only: KS test p-value of B's scores against the test nulls' scores (they should be exchangeable).'''
    test_scores, test_truth = pool_scores[data.l:], data.truth[data.l:]
    return float(ks_2samp(pool_scores[:data.l], test_scores[test_truth == 0]).pvalue)


def choose(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    '''The candidate with the highest proxy AUC; on ties, the earliest (the control first, then simpler settings).'''
    best = max(range(len(candidates)), key=lambda index: (candidates[index]['proxy_auc'], -index))
    return candidates[best]


def run_seed(seed: int, args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    '''Returns: (results rows, chosen settings rows, grid rows) of one seed.'''
    data_config = dict(dataset_name='fashion_mnist', null_class=0, positive_class=6, max_training_size=args.max_training_size,
                       max_test_size=None, max_test_positives=args.max_test_positives)
    data = get_probe_data(seed, data_config, args.a1_size, args.a2_size)
    print(F"seed {seed}: H0 {len(data.h0_set)}, A1 {data.n_a1}, A2 {data.n_a2}, B {data.l}, test {data.m} "
          F"({data.positive_size} positives), probe overlap {data.overlap}", flush=True)
    if args.reference_dir:
        check_against_reference(seed, data, args.reference_dir)

    # Train the ConvAE as run_discovery does, on H0 + H1 (with the probes in H1)
    torch.manual_seed(seed)
    loader = DataLoader(ConcatDataset(data.h0_set, data.h1_set), batch_size=32, shuffle=True)
    model, _, _ = train_VAE(ConvAE(32).to(common.DEVICE), loader, autoencoder_loss)
    model.eval()
    torch.save(model.state_dict(), os.path.join(args.output_dir, F"{seed}-convae.pt"))
    h0_codes, h1_codes = encode(model, data.h0_set.data), encode(model, data.h1_set.data)

    grid: list[dict] = []
    candidates: dict[tuple[str, ProbeScore], list[dict[str, Any]]] = {}

    def add(correction: str, score: ProbeScore, h1_scores: np.ndarray, **settings: Any) -> None:
        auc, partial_auc = test_aucs(h1_scores[data.pool], data, args.alpha)
        row = dict(seed=seed, correction=correction, score=score, **settings, proxy_auc=proxy_auc(h1_scores, data),
                   eval_test_auc=auc, eval_test_partial_auc_fdr=partial_auc)
        grid.append(row)
        candidates.setdefault((correction, score), []).append(dict(row, h1_scores=h1_scores))

    control_scores = {score: score_h1(h0_codes, h1_codes, score, args.n_neighbors) for score in PROBE_SCORES}
    for score in PROBE_SCORES:
        for correction in ('control', 'projection') + (() if args.no_pull_back else ('pull_back',)):
            add(correction, score, control_scores[score]) # Every correction can choose no change

    # Correction 1: projection
    for score, quantile, rank in product(PROBE_SCORES, args.quantiles, args.ranks):
        rounds = projection_rounds(h0_codes, h1_codes, data, score, quantile, rank, args.rounds, args.n_reference, args.n_neighbors,
                                   control_scores[score])
        for round_number, h1_scores in enumerate(rounds, start=1):
            add('projection', score, h1_scores, quantile=quantile, rank=rank, rounds=round_number)
    print(F"seed {seed}: projection grid done", flush=True)

    # Correction 2: pull-back fine-tuning. The failing probes are those of the control's hitting time (the reference score).
    if not args.no_pull_back:
        a1_images = data.probe_images[:data.n_a1]
        pull_back_settings: list[tuple[float | None, float]] = [(None, 0.0), *product(args.quantiles, args.weights)]
        for quantile, weight in pull_back_settings:
            failing_images = a1_images if quantile is None else a1_images[failing(control_scores['hitting_time'][data.a1], quantile)]

            def after_epoch(epoch: int, tuned: ConvAE, pull: float) -> None:
                tuned_h0, tuned_h1 = encode(tuned, data.h0_set.data), encode(tuned, data.h1_set.data)
                for score in PROBE_SCORES:
                    add('pull_back', score, score_h1(tuned_h0, tuned_h1, score, args.n_neighbors), quantile=quantile, weight=weight,
                        epochs=epoch, pull_loss=pull)

            torch.manual_seed(seed) # The same batches for every setting
            pull_back_finetune(model, loader, data.h0_set.data, failing_images, weight, args.finetune_epochs, args.n_reference, seed,
                               after_epoch)
        print(F"seed {seed}: pull-back grid done", flush=True)

    results, settings = [], []
    for (correction, score), options in candidates.items():
        chosen = choose(options) if correction != 'control' else options[0]
        pool_scores = chosen['h1_scores'][data.pool]
        knockoffs = count_knockoffs(pool_scores, data.truth, data.l, data.m, args.alpha)
        knockoffs['scores_df'].to_csv(os.path.join(args.output_dir, F"{seed}-{correction}-{score}-scores.csv"), encoding='utf-8')
        row = summarize(F"{correction} {score}", seed, knockoffs, data.positive_size, args.alpha)
        results.append(dict(row, proxy_auc=chosen['proxy_auc'], ks_pvalue=calibration_ks(pool_scores, data)))
        settings.append({key: value for key, value in chosen.items() if key != 'h1_scores'})
        print(F"seed {seed} {row['method']:<24} discoveries {row['discoveries']:>4} (false {row['false_discoveries']:>3}), "
              F"TD% {row['tdr']:5.1f}, AUC {row['auc']:.3f}, partial AUC {row['partial_auc_fdr']:.3f}, proxy {chosen['proxy_auc']:.4f}",
              flush=True)
    return results, settings, grid


def reference_rows(args: argparse.Namespace, seeds: list[int]) -> pd.DataFrame:
    '''The committed reference (no probes), with the KS check out of its saved scores.'''
    committed = pd.read_csv(os.path.join(args.reference_graph_dir, 'graph-results.csv'))
    rows = []
    for score, method in REFERENCE_METHODS.items():
        for seed in seeds:
            row = committed[(committed['method'] == method) & (committed['seed'] == seed)].iloc[0].to_dict()
            directory = args.reference_graph_dir if score == 'hitting_time' else args.reference_dir
            path, = glob.glob(os.path.join(directory, F"2-{seed}-*-{REFERENCE_SCORE_FILES[score]}-scores.csv"))
            saved = pd.read_csv(path, index_col=0)
            calibration, test_nulls = saved[saved['is_test'] == 0], saved[(saved['is_test'] == 1) & (saved['truth'] == 0)]
            row.update(method=F"reference {score}", ks_pvalue=ks_2samp(calibration['score'], test_nulls['score']).pvalue)
            rows.append(row)
    return pd.DataFrame(rows)


def write_summary(args: argparse.Namespace) -> None:
    results = pd.read_csv(os.path.join(args.output_dir, 'results.csv'))
    seeds = sorted(results['seed'].unique())
    results = pd.concat((reference_rows(args, seeds), results), ignore_index=True)
    rows = []
    for method, runs in results.groupby('method', sort=False):
        runs = runs.set_index('seed').loc[seeds]
        reference = results[results['method'] == F"reference {method.split()[-1]}"].set_index('seed').loc[seeds]
        rows.append(dict(method=method, seeds=len(runs), mean_td=runs['tdr'].mean(), seeds_with_discoveries=int((runs['discoveries'] > 0).sum()),
                         mean_fdr=runs['fdr'].mean(), max_fdr=runs['fdr'].max(), mean_auc=runs['auc'].mean(),
                         mean_partial_auc_fdr=runs['partial_auc_fdr'].mean(),
                         td_wins=int((runs['tdr'] > reference['tdr']).sum()), td_losses=int((runs['tdr'] < reference['tdr']).sum()),
                         partial_auc_wins=int((runs['partial_auc_fdr'] > reference['partial_auc_fdr']).sum()),
                         partial_auc_losses=int((runs['partial_auc_fdr'] < reference['partial_auc_fdr']).sum()),
                         ks_p_below_005=int((runs['ks_pvalue'] < 0.05).sum()), min_ks_p=runs['ks_pvalue'].min()))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False)
    print(summary.to_string(index=False, float_format=lambda value: F"{value:.3f}"))


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.summarize_only:
        all_results, all_settings, all_grid = [], [], []
        for seed in args.seeds:
            start = time.time()
            results, settings, grid = run_seed(seed, args)
            all_results += [dict(row, seconds=time.time() - start) for row in results]
            all_settings += settings
            all_grid += grid
            # Written after every seed, so a crash keeps the finished seeds
            pd.DataFrame(all_results).to_csv(os.path.join(args.output_dir, 'results.csv'), index=False)
            pd.DataFrame(all_settings).to_csv(os.path.join(args.output_dir, 'settings.csv'), index=False)
            pd.DataFrame(all_grid).to_csv(os.path.join(args.output_dir, 'grid.csv'), index=False)
            print(F"seed {seed}: {time.time() - start:.0f} s", flush=True)
    write_summary(args)


if __name__ == '__main__':
    main()
