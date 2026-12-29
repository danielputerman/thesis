'''
Graph MRF scores: hidden null / positive labels on the kNN graph of H0 and H1 (discovery/mrf.py), with H0 clamped to null and the
bag score of mil_bags.py as each H1 sample's evidence. The posterior log-odds then go through knockoff counting.

The settings, the label-free rule for the coupling J and the comparisons were fixed first: see results/graph-mrf/PREREGISTRATION.md.
Only H0 / H1 membership goes into the evidence, the prior and the choice of J - never the calibration / test split or the truth
labels - and every H1 sample is treated alike, so knockoff counting stays valid.

Scores: mrf-selected (headline; J by the rule), mrf-default (J = 4), graph-only (no evidence), evidence-only (the bag score), and
mrf-J{J} (sensitivity). With --convae-dir, also the same model on the graph of the ConvAE codes (mrf-convae-*). References recomputed:
DINOv2 (and ConvAE) hitting time and the bags + hitting time rank average.

Writes, to --output-dir: {seed}-scores.csv, results.csv (knockoff counting per seed and score), selection.csv (the rule's criterion per
seed, graph, J and fold) and diagnostics.csv (evidence calibration, inference checks).

Example (sparse):
    PYTHONPATH=<dir with timm> python graph_mrf.py --max-training-size 3000 --max-test-positives 100 --convae-dir results/convae-sparse \\
        --cache-dir <feature cache> --data-root ../../../data --output-dir results/graph-mrf/sparse
'''
import argparse
import os
import time
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.special import logsumexp
from scipy.stats import rankdata, spearmanr

from density_ratio import fold_assignment, seed_features
from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.graph import build_knn_graph, hitting_time_to_nulls
from discovery.knockoffs import count_knockoffs
from discovery.mrf import MrfResult, belief_propagation, free_problem, matched_field, mean_field, mrf_log_odds, normalized_couplings
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from mil_bags import DEFAULT, MIL_SEED, N_FOLDS, check_references, fit_mil, fit_seed, membership_pauc
from run_graph_scores import summarize

STRENGTHS = (1.0, 2.0, 4.0, 8.0, 16.0) # J
FIELD_STRENGTHS = STRENGTHS[:4] # Version 1's grid (--prior field)
DEFAULT_STRENGTH = 4.0
TILTS = np.arange(2, 9) * 0.5 # 1 to 4: the slopes a mixed in f1
SHARE_PRIOR_NULLS = 8 # Beta(1, 9) on pi: 8 pseudo-counts of nulls
TILT_PSEUDO_COUNT = 1.0 # Dirichlet(2) on the tilts' weights
EM_STEPS = 2000


class Evidence(NamedTuple):
    in_sample: np.ndarray # The bag score of the H1 samples (mil_bags.py's headline)
    llr: np.ndarray # Its log-likelihood ratio
    held_out_h0: np.ndarray # Held-out log-likelihood ratios
    held_out_h1: np.ndarray
    folds0: np.ndarray # The membership fold of each H0 sample
    tilt: float # The mean slope (weights x slopes)
    share: float


def tilt_log_ratio(scores: np.ndarray, weights: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    '''log f1(s) / f0(s) = log sum_a g_a exp(a s + b_a): increasing in s.'''
    return np.asarray(logsumexp(np.outer(scores, TILTS) + offsets, b=weights, axis=1))


def fit_tilts(h0: np.ndarray, h1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    '''Fits f_H1 = (1 - pi) f0 + pi f1, with f1 = f0 sum_a g_a exp(a s + b_a), to held-out scores by EM (MAP). Returns g, b, pi.'''
    offsets = -np.log(np.exp(np.outer(h0, TILTS)).mean(0)) # So that every tilted density sums to 1
    ratios = np.exp(np.outer(h1, TILTS) + offsets)
    weights, share = np.full(len(TILTS), 1 / len(TILTS)), 0.1
    for _ in range(EM_STEPS):
        joint = share * weights * ratios
        responsibility = joint / (1 - share + joint.sum(1, keepdims=True))
        counts = responsibility.sum(0)
        share = counts.sum() / (len(h1) + SHARE_PRIOR_NULLS)
        weights = (counts + TILT_PSEUDO_COUNT) / (counts + TILT_PSEUDO_COUNT).sum()
    return weights, offsets, float(share)


def bag_evidence(seed: int, h0: np.ndarray, h1: np.ndarray) -> Evidence:
    '''The bag score of the H1 samples, turned into log-likelihood ratios with held-out membership scores (no labels).'''
    folds1 = fold_assignment(len(h1), seed) # The same folds as mil_bags.py's selection
    folds0 = np.random.default_rng([MIL_SEED, seed, len(h0)]).permutation(np.arange(len(h0)) % N_FOLDS)
    in_sample = fit_mil(DEFAULT, fit_seed(seed, DEFAULT, -1), h0, h1, [h1], None)[0][0]
    held0, held1 = np.empty(len(h0)), np.empty(len(h1))
    for fold in range(N_FOLDS):
        out0, out1 = folds0 == fold, folds1 == fold
        (s0, s1), _ = fit_mil(DEFAULT, fit_seed(seed, DEFAULT, fold), h0[~out0], h1[~out1], [h0[out0], h1[out1]], None)
        held0[out0], held1[out1] = (s0 - s0.mean()) / s0.std(), (s1 - s0.mean()) / s0.std()
    weights, offsets, share = fit_tilts(held0, held1)
    mapped = np.interp(rankdata(in_sample), np.arange(1, len(h1) + 1), np.sort(held1)) # Average ranks, so ties stay ties
    llr, llr0, llr1 = [tilt_log_ratio(s, weights, offsets) for s in (mapped, held0, held1)]
    return Evidence(in_sample, llr, llr0, llr1, folds0, float(weights @ TILTS), share)


def logit(p: float) -> float:
    return float(np.log(p) - np.log(1 - p))


def posterior(couplings: sp.csr_matrix, llr: np.ndarray, clamped: np.ndarray, strength: float, share: float, n1: int, prior: str) -> tuple[MrfResult, np.ndarray]:
    '''The model's result with the given treatment of the prior, and the theta it used.'''
    field = logit(share) if prior == 'field' else matched_field(couplings, llr, clamped, strength, share * n1)
    return mrf_log_odds(couplings, field + llr, clamped, strength), field + llr


def choose_strength(couplings: sp.csr_matrix, evidence: Evidence, prior: str) -> tuple[float, list[dict[str, Any]]]:
    '''The label-free rule for J: held-out H0 nodes are unclamped, and H1 should rank above them.'''
    n0, n1 = len(evidence.held_out_h0), len(evidence.held_out_h1)
    strengths = STRENGTHS if prior == 'matched' else FIELD_STRENGTHS
    llr = np.r_[evidence.held_out_h0, evidence.held_out_h1]
    values = np.empty((len(strengths), N_FOLDS))
    for fold in range(N_FOLDS):
        clamped = np.r_[evidence.folds0 != fold, np.zeros(n1, dtype=bool)]
        for s, strength in enumerate(strengths):
            log_odds = posterior(couplings, llr, clamped, strength, evidence.share, n1, prior)[0].log_odds
            values[s, fold] = membership_pauc(log_odds[:-n1], log_odds[-n1:])
    default = strengths.index(DEFAULT_STRENGTH)
    best = int(values.mean(1).argmax())
    gains = values[best] - values[default]
    chosen = best if best != default and gains.mean() > gains.std(ddof=1) / np.sqrt(N_FOLDS) else default
    assert n0 == len(evidence.folds0)
    return strengths[chosen], [dict(strength=strength, fold=fold, pauc=values[s, fold]) for s, strength in enumerate(strengths) for fold in range(N_FOLDS)]


def mrf_scores(codes: tuple[np.ndarray, np.ndarray], evidence: Evidence, n_neighbors: int, prefix: str, prior: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    '''Scores of the H1 samples, the rule's criterion, and inference checks, on the graph of the given H0 and H1 codes.'''
    n0, n1 = len(codes[0]), len(codes[1])
    clamped = np.r_[np.ones(n0, dtype=bool), np.zeros(n1, dtype=bool)]
    couplings = normalized_couplings(build_knn_graph(np.vstack(codes), n_neighbors))
    chosen, criterion = choose_strength(couplings, evidence, prior)
    llr = np.r_[np.zeros(n0), evidence.llr] # The clamped nodes' evidence isn't used
    fitted = {strength: posterior(couplings, llr, clamped, strength, evidence.share, n1, prior) for strength in (STRENGTHS if prior == 'matched' else FIELD_STRENGTHS)}
    runs = {strength: run for strength, (run, _) in fitted.items()}
    graph_only, _ = posterior(couplings, np.zeros(n0 + n1), clamped, chosen, evidence.share, n1, prior)
    scores = {F"mrf-{prefix}selected": runs[chosen].log_odds, F"mrf-{prefix}default": runs[DEFAULT_STRENGTH].log_odds,
              F"graph-only-{prefix}selected": graph_only.log_odds,
              **{F"mrf-{prefix}J{strength:g}": run.log_odds for strength, run in runs.items()}}
    # Checks: other starting points and mean field give (nearly) the same answer
    problem = free_problem(couplings, fitted[chosen][1], clamped, chosen)
    low, high = belief_propagation(*problem, start=-1.0), belief_propagation(*problem, start=1.0)
    field = mean_field(*problem)
    main_run = runs[chosen]
    checks = dict(J=chosen, field=float(fitted[chosen][1][0]), sweeps=max(run.sweeps for run in runs.values()), all_converged=all(run.converged for run in (*runs.values(), graph_only, low, high)),
                  start_gap=float(max(np.abs(low.log_odds - main_run.log_odds).max(), np.abs(high.log_odds - main_run.log_odds).max())),
                  mean_field_spearman=float(spearmanr(field.log_odds, main_run.log_odds)[0]), mean_field_converged=field.converged,
                  distinct=len(np.unique(main_run.log_odds)), n_h1=n1, posterior_share=float((1 / (1 + np.exp(-main_run.log_odds))).mean()))
    return scores, criterion, checks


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
    parser.add_argument('--n-neighbors', type=int, default=50)
    parser.add_argument('--prior', default='matched', choices=['matched', 'field'],
                        help="'matched': the field makes the mean posterior equal pi (default); 'field': the field is logit(pi)")
    parser.add_argument('--convae-dir', default=None, help='ConvAE checkpoints (2-{seed}-*.pt), to also run the model on their codes')
    parser.add_argument('--check-scores-dir', default=None, help="mil_bags.py results, whose bag and hitting time scores must be reproduced")
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    table = pretrained_feature_table('dinov2', args.dataset, (args.null_class, args.positive_class), os.path.join(args.cache_dir, 'dinov2-features.npz'))
    results: list[dict[str, Any]] = []
    selection: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for seed in args.seeds:
        start = time.time()
        data = load_seed_data(seed, data_config)
        images = {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()}
        names = ['dinov2'] + (['convae'] if args.convae_dir else [])
        features = seed_features(names, args.convae_dir or '', seed, images, table)
        scores: dict[str, np.ndarray] = {}
        evidence = bag_evidence(seed, features['dinov2']['h0'], features['dinov2']['h1'])
        scores['evidence-only'] = evidence.in_sample
        for name in names:
            h0, h1 = features[name]['h0'], features[name]['h1']
            is_null = np.r_[np.ones(len(h0), dtype=bool), np.zeros(len(h1), dtype=bool)]
            scores[F"{name}-hitting_time"] = hitting_time_to_nulls(build_knn_graph(np.vstack((h0, h1)), args.n_neighbors), is_null)[~is_null]
            graph_scores_, criterion, checks = mrf_scores((h0, h1), evidence, args.n_neighbors, '' if name == 'dinov2' else F"{name}-", args.prior)
            scores.update(graph_scores_)
            selection += [dict(seed=seed, graph=name, **row) for row in criterion]
            diagnostics.append(dict(seed=seed, graph=name, tilt=evidence.tilt, share=evidence.share, llr_median=float(np.median(evidence.llr)), llr_max=float(evidence.llr.max()), **checks))
        scores['bags+ht'] = (rankdata(evidence.in_sample) + rankdata(scores['dinov2-hitting_time'])) / 2
        check_references(args.check_scores_dir, seed, {'dinov2-mil-headline': evidence.in_sample, 'dinov2-mil-headline-rank_avg': scores['bags+ht'],
                                                       **{F"{name}-hitting_time": scores[F"{name}-hitting_time"] for name in names}})
        results += [summarize(name, seed, count_knockoffs(values, data.truth, data.l, data.m, args.alpha), data.positive_size, args.alpha)
                    for name, values in scores.items()]
        is_test = np.r_[np.zeros(data.l), np.ones(data.m)].astype(int)
        pd.DataFrame({'is_test': is_test, 'truth': data.truth, **scores}).to_csv(os.path.join(args.output_dir, F"{seed}-scores.csv"), index=False, float_format='%.10g')
        for file, rows in (('results', results), ('selection', selection), ('diagnostics', diagnostics)):
            pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, F"{file}.csv"), index=False)
        print(F"Seed {seed} done [{time.time() - start:.0f}s]", flush=True)


if __name__ == '__main__':
    main()
