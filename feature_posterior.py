'''
Two-groups posterior on frozen DINOv2 features: H1 is modelled as pi0 f0 + (1 - pi0) f1, and an H1 sample's score is its posterior
log-odds of being positive, log((1 - pi0) f1(x)) - log(pi0 f0(x)). Knockoff counting runs on those scores as for hitting time.

1. DINOv2 CLS features are reduced by PCA, fitted on H0 + H1 pooled, and whitened by the pooled standard deviations.
2. f0 is a variational Bayesian Gaussian mixture fitted on H0. Its number of components is chosen by held-out H0 likelihood.
3. f1 is a truncated Dirichlet process mixture of Gaussians, and pi0 has a Beta prior. Both are fitted on H1 by variational inference
   with f0 held fixed. Covariances are shrunk towards H0's covariance (inverse-Wishart prior). Of several starts, the largest evidence
   lower bound (ELBO) is kept. All densities are posterior predictive (Student-t mixtures).
4. The PCA dimension is chosen by the held-out bound on the Jensen-Shannon divergence between f_H1 and f0: log 2 minus the balanced
   log loss of telling H1 from H0 by r = f_H1 / f0. Held-out H0 samples enter it, so a model whose f1 only repairs a misfit of f0
   gains nothing, and a single outlier can't dominate it.

Ablation: 'single', the same model with one Gaussian for f1, at the same dimension.

Validity: only H0 / H1 membership is used, and every H1 sample is treated alike (folds and starts are random, from RNGs which see only
the seed and the set sizes), so calibration and test nulls stay exchangeable whether or not the model is right. Truth labels are used
only for evaluation and for the *_captured diagnostics.

Example (sparse setting):
    PYTHONPATH=<dir with timm> python feature_posterior.py --seeds 0 1 --max-training-size 3000 --max-test-positives 100 \\
        --cache-dir <feature cache> --data-root ../../data --output-dir results/feature-posterior/sparse
'''
import argparse
import os
import time
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import special # Its functions don't pickle by name from a script, so they're used through the module
from sklearn.cluster import kmeans_plusplus

from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from density_ratio import seed_features
from run_graph_scores import summarize

DIMENSIONS = (5, 10, 20, 40)
F0_COMPONENTS = (1, 2, 3, 5, 8, 12)
F1_COMPONENTS = {'flexible': 10, 'single': 1} # Truncation of f1's Dirichlet process
N_FOLDS = 5
N_STARTS, N_CV_STARTS = 12, 6
MAX_ITERATIONS, TOLERANCE = 500, 1e-6 # The tolerance is on the ELBO, per sample
KAPPA0 = 0.1 # A component's mean is about 1 / sqrt(KAPPA0) = 3 standard deviations from the prior mean
COVARIANCE_STRENGTH = 2 # The covariance prior counts as COVARIANCE_STRENGTH * dimension samples
POSITIVE_PRIOR = (1., 9.) # Beta prior on 1 - pi0
CONCENTRATION = 1. # Dirichlet process concentration
RNG_SEED = 20261229


class Prior(NamedTuple):
    '''Normal-inverse-Wishart prior of a component's mean and covariance.'''
    mean: np.ndarray
    kappa: float
    nu: float
    scale: np.ndarray


class Mixture(NamedTuple):
    '''A variational posterior of a Gaussian mixture, possibly next to a fixed component.'''
    mean: np.ndarray # (components, dimension)
    kappa: np.ndarray
    nu: np.ndarray
    scale: np.ndarray # (components, dimension, dimension)
    sticks: np.ndarray # (components, 2): Beta parameters
    share: tuple[float, float] # Beta parameters of the mixture's share against the fixed component
    elbo: float


def make_prior(mean: np.ndarray, covariance: np.ndarray) -> Prior:
    d = len(mean)
    nu = d + 2. + COVARIANCE_STRENGTH * d
    return Prior(mean, KAPPA0, nu, covariance * (nu - d - 1))


def quadratic(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''(x - mean)' scale^-1 (x - mean) per sample and component, and log|scale| per component.'''
    chol = np.linalg.cholesky(scale)
    inverse = np.linalg.inv(chol)
    projected = np.stack([(x - m) @ inv.T for m, inv in zip(mean, inverse)], axis=1)
    return (projected ** 2).sum(-1), 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(-1)


def expected_log_sticks(sticks: np.ndarray) -> np.ndarray:
    total = special.digamma(sticks.sum(1))
    return special.digamma(sticks[:, 0]) - total + np.r_[0, np.cumsum(special.digamma(sticks[:, 1]) - total)[:-1]]


def beta_kl(a: np.ndarray, b: np.ndarray, a0: float, b0: float) -> np.ndarray:
    return (special.betaln(a0, b0) - special.betaln(a, b) + (a - a0) * special.digamma(a) + (b - b0) * special.digamma(b)
            + (a0 - a + b0 - b) * special.digamma(a + b))


def update(x: np.ndarray, resp: np.ndarray, prior: Prior, fixed_total: float | None) -> tuple[Mixture, float]:
    '''The variational posterior given responsibilities (samples, components), and its KL divergence from the prior.'''
    resp = resp[:, np.argsort(-resp.sum(0), kind='stable')] # Largest first, the best order for the sticks
    d, components = x.shape[1], resp.shape[1]
    counts = resp.sum(0)
    kappa, nu = prior.kappa + counts, prior.nu + counts
    mean = (prior.kappa * prior.mean + resp.T @ x) / kappa[:, None]
    outer = prior.scale + prior.kappa * np.outer(prior.mean, prior.mean)
    scale = np.stack([outer + (x * resp[:, [k]]).T @ x - kappa[k] * np.outer(mean[k], mean[k]) for k in range(components)])
    scale = (scale + scale.transpose(0, 2, 1)) / 2
    after = counts[::-1].cumsum()[::-1] - counts
    sticks = np.stack((1 + counts, CONCENTRATION + after), axis=1)
    sticks[-1] = (1e6, 1e-6 * 1e6) # The last stick is the rest (its KL is left out: it isn't a parameter)
    kl = beta_kl(sticks[:-1, 0], sticks[:-1, 1], 1., CONCENTRATION).sum()

    share = (1., 0.)
    if fixed_total is not None:
        share = (POSITIVE_PRIOR[0] + counts.sum(), POSITIVE_PRIOR[1] + fixed_total)
        kl += float(beta_kl(np.array(share[0]), np.array(share[1]), *POSITIVE_PRIOR))

    inverse = np.linalg.inv(scale)
    log_det, log_det0 = np.linalg.slogdet(scale)[1], np.linalg.slogdet(prior.scale)[1]
    shift = mean - prior.mean
    kl += (0.5 * (d * np.log(kappa / prior.kappa) - d + d * prior.kappa / kappa
                  + prior.kappa * nu * np.einsum('ki,kij,kj->k', shift, inverse, shift))).sum()
    psi_d = special.digamma((nu[:, None] - np.arange(d)) / 2).sum(1)
    kl += (prior.nu / 2 * (log_det - log_det0) + nu / 2 * (np.einsum('ij,kji->k', prior.scale, inverse) - d)
           + special.multigammaln(prior.nu / 2, d) - np.array([special.multigammaln(v / 2, d) for v in nu]) + (nu - prior.nu) / 2 * psi_d).sum()
    return Mixture(mean, kappa, nu, scale, sticks, share, -np.inf), float(kl)


def expected_log_joint(x: np.ndarray, q: Mixture) -> np.ndarray:
    d = x.shape[1]
    distance, log_det = quadratic(x, q.mean, q.scale)
    psi_d = special.digamma((q.nu[:, None] - np.arange(d)) / 2).sum(1)
    sticks = expected_log_sticks(q.sticks)
    if len(sticks) > 1: # The last stick takes the rest
        head = q.sticks[:-1]
        sticks[-1] = (special.digamma(head[:, 1]) - special.digamma(head.sum(1))).sum()
    else:
        sticks[-1] = 0.
    return sticks + 0.5 * (psi_d - log_det - d * np.log(np.pi)) - 0.5 * (d / q.kappa + q.nu * distance)


def fit_mixture(x: np.ndarray, resp: np.ndarray, prior: Prior, fixed_log_density: np.ndarray | None) -> Mixture:
    '''Coordinate ascent from initial responsibilities. With fixed_log_density, the mixture competes with that fixed density.'''
    elbo = -np.inf
    q, kl = update(x, resp, prior, None if fixed_log_density is None else len(x) - resp.sum())
    for iteration in range(MAX_ITERATIONS):
        joint = expected_log_joint(x, q)
        if fixed_log_density is not None:
            total = special.digamma(sum(q.share))
            joint = np.column_stack((joint + special.digamma(q.share[0]) - total, fixed_log_density + special.digamma(q.share[1]) - total))
        norm = special.logsumexp(joint, axis=1)
        new_elbo = float(norm.sum()) - kl
        q = q._replace(elbo=new_elbo)
        if new_elbo - elbo < TOLERANCE * len(x) and iteration > 0:
            break
        elbo = new_elbo
        resp = np.exp(joint - norm[:, None])
        mixture_resp = resp if fixed_log_density is None else resp[:, :-1]
        q, kl = update(x, mixture_resp, prior, None if fixed_log_density is None else float(resp[:, -1].sum()))
        q = q._replace(elbo=new_elbo)
    return q


def log_predictive(x: np.ndarray, q: Mixture) -> np.ndarray:
    '''Log posterior predictive density of the mixture (without the fixed component): a mixture of Student-t densities.'''
    d = x.shape[1]
    dof = q.nu + 1 - d
    factor = (q.kappa + 1) / (q.kappa * dof)
    distance, log_det = quadratic(x, q.mean, q.scale)
    means = q.sticks[:, 0] / q.sticks.sum(1)
    means[-1] = 1.
    log_weights = np.log(means) + np.r_[0, np.cumsum(np.log1p(-means[:-1]))]
    log_t = (special.gammaln((dof + d) / 2) - special.gammaln(dof / 2) - 0.5 * (d * np.log(dof * np.pi) + log_det + d * np.log(factor))
             - (dof + d) / 2 * np.log1p(distance / (factor * dof)))
    return special.logsumexp(log_t + log_weights, axis=1)


def nearest_responsibilities(x: np.ndarray, centers: np.ndarray, member: np.ndarray, weight: float) -> np.ndarray:
    '''Members give weight to their nearest center.'''
    nearest = ((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
    resp = np.zeros((len(x), len(centers)))
    resp[np.arange(len(x)), nearest] = weight * member
    return resp


def fit_f0(h0: np.ndarray, components: int, rng: np.random.Generator, starts: int = 4) -> Mixture:
    prior = make_prior(h0.mean(0), np.cov(h0.T))
    best: Mixture | None = None
    for _ in range(1 if components == 1 else starts):
        centers, _ = kmeans_plusplus(h0, components, random_state=int(rng.integers(2 ** 31)))
        q = fit_mixture(h0, nearest_responsibilities(h0, centers, np.ones(len(h0)), 1.), prior, None)
        best = q if best is None or q.elbo > best.elbo else best
    assert best is not None
    return best


def choose_f0(h0: np.ndarray, rng: np.random.Generator) -> tuple[int, dict[int, float]]:
    '''The number of f0 components with the largest held-out H0 log likelihood.'''
    folds = rng.permutation(np.arange(len(h0)) % N_FOLDS)
    held_out = {components: float(np.mean(np.concatenate([log_predictive(h0[folds == fold], fit_f0(h0[folds != fold], components, rng, 2))
                                                      for fold in range(N_FOLDS)])))
                for components in F0_COMPONENTS}
    return max(held_out, key=lambda components: held_out[components]), held_out


def fit_f1(h1: np.ndarray, log_f0: np.ndarray, covariance: np.ndarray, components: int, starts: int, rng: np.random.Generator) -> Mixture:
    '''f1 and the positive share, with f0 fixed. Starts put f1 on the H1 samples f0 explains worst (the lowest 5-50% by log f0), or on
    random centers of the whole H1.'''
    prior = make_prior(h1.mean(0), covariance)
    best: Mixture | None = None
    for start in range(starts):
        share = max((0.05, 0.15, 0.5, 1.)[start % 4], 3 * components / len(h1)) # At least 3 samples per center
        member = (log_f0 <= np.quantile(log_f0, share)).astype(float)
        centers, _ = kmeans_plusplus(h1[member > 0], components, random_state=int(rng.integers(2 ** 31)))
        q = fit_mixture(h1, nearest_responsibilities(h1, centers, member, 0.9 if share < 1 else 0.3), prior, log_f0)
        best = q if best is None or q.elbo > best.elbo else best
    assert best is not None
    return best


def log_odds(x: np.ndarray, log_f0: np.ndarray, q: Mixture) -> np.ndarray:
    return np.log(q.share[0]) - np.log(q.share[1]) + log_predictive(x, q) - log_f0


def log_ratio(odds: np.ndarray, q: Mixture) -> np.ndarray:
    '''log f_H1 / f0, from the posterior log-odds.'''
    return np.log(q.share[1] / sum(q.share)) + np.logaddexp(0, odds)


def held_out_bound(h0: np.ndarray, h1: np.ndarray, f0_components: int, f1_components: int, rng: np.random.Generator) -> float:
    '''Held-out bound on the Jensen-Shannon divergence between f_H1 and f0, averaged over folds.'''
    folds0, folds1 = rng.permutation(np.arange(len(h0)) % N_FOLDS), rng.permutation(np.arange(len(h1)) % N_FOLDS)
    bounds = []
    for fold in range(N_FOLDS):
        train0, train1, test0, test1 = h0[folds0 != fold], h1[folds1 != fold], h0[folds0 == fold], h1[folds1 == fold]
        f0 = fit_f0(train0, f0_components, rng, 2)
        q = fit_f1(train1, log_predictive(train1, f0), np.cov(train0.T), f1_components, N_CV_STARTS, rng)
        ratio0, ratio1 = (log_ratio(log_odds(x, log_predictive(x, f0), q), q) for x in (test0, test1))
        bounds.append(np.log(2) - (np.logaddexp(0, -ratio1).mean() + np.logaddexp(0, ratio0).mean()) / 2)
    return float(np.mean(bounds))


def null_mass(h0: np.ndarray, f0_components: int, f1_components: int, rng: np.random.Generator) -> float:
    '''Label-free check: the share f1 takes when H1 is replaced by a held-out third of H0 (it should be close to 0).'''
    held_out = rng.permutation(np.arange(len(h0)) % 3) == 0
    f0 = fit_f0(h0[~held_out], f0_components, rng)
    q = fit_f1(h0[held_out], log_predictive(h0[held_out], f0), np.cov(h0[~held_out].T), f1_components, N_CV_STARTS, rng)
    return q.share[0] / sum(q.share)


def reduce(h0: np.ndarray, h1: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    '''The first d whitened principal components of H0 + H1 pooled.'''
    pooled = np.vstack((h0, h1)).astype(np.float64)
    center = pooled.mean(0)
    values, vectors = np.linalg.eigh(np.cov(pooled.T))
    basis = vectors[:, ::-1][:, :d] / np.sqrt(values[::-1][:d])
    return (h0 - center) @ basis, (h1 - center) @ basis


def posterior_scores(h0: np.ndarray, h1: np.ndarray, seed: int, dimensions: tuple[int, ...] = DIMENSIONS
                     ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    '''Scores of the H1 samples per model and dimension ('{model}-d{d}') and at the chosen dimension ('{model}'), and the fits' rows.'''
    scores: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for d in dimensions:
        rng = np.random.default_rng([RNG_SEED, seed, d])
        z0, z1 = reduce(h0, h1, d)
        f0_components, _ = choose_f0(z0, rng)
        f0 = fit_f0(z0, f0_components, rng)
        log_f0 = log_predictive(z1, f0)
        for model, components in F1_COMPONENTS.items():
            q = fit_f1(z1, log_f0, np.cov(z0.T), components, N_STARTS, rng)
            scores[F"{model}-d{d}"] = log_odds(z1, log_f0, q)
            rows.append(dict(model=model, d=d, f0_components=f0_components, positive_share=q.share[0] / sum(q.share),
                             f1_components=int((q.kappa - KAPPA0 > 1).sum()), elbo=q.elbo,
                             held_out_bound=held_out_bound(z0, z1, f0_components, components, rng),
                             null_mass=null_mass(z0, f0_components, components, rng)))
    flexible = [row for row in rows if row['model'] == 'flexible']
    chosen = max(flexible, key=lambda row: row['held_out_bound'])['d']
    for model in F1_COMPONENTS: # The ablation uses the flexible model's dimension, so that only f1 differs
        scores[model] = scores[F"{model}-d{chosen}"]
    return scores, [dict(row, chosen=row['d'] == chosen) for row in rows]


def run_seed(seed: int, data_config: dict[str, Any], cache_dir: str, data_root: str, output_dir: str, alpha: float
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    torch.set_num_threads(1)
    common.DATA_ROOT = data_root
    start = time.time()
    table = pretrained_feature_table('dinov2', data_config['dataset_name'], (data_config['null_class'], data_config['positive_class']),
                                     os.path.join(cache_dir, 'dinov2-features.npz'))
    data = load_seed_data(seed, data_config)
    sets = seed_features(['dinov2'], '', seed, {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()}, table)['dinov2']
    scores, fits = posterior_scores(sets['h0'], sets['h1'], seed)
    is_test = np.r_[np.zeros(data.l), np.ones(data.m)].astype(int)
    pd.DataFrame({'is_test': is_test, 'truth': data.truth, **scores}).to_csv(os.path.join(output_dir, F"{seed}-scores.csv"), index=False,
                                                                          float_format='%.9g')
    results = [summarize(name, seed, count_knockoffs(values, data.truth, data.l, data.m, alpha), data.positive_size, alpha)
               for name, values in scores.items()]
    for row in fits: # After-the-fact diagnostics, from the truth labels
        posterior = 1 / (1 + np.exp(-scores[F"{row['model']}-d{row['d']}"]))
        row.update(seed=seed, true_positive_share=float(data.truth.mean()), positives_captured=float(posterior[data.truth == 1].mean()),
                   nulls_captured=float(posterior[data.truth == 0].mean()))
    print(F"Seed {seed}: H0 {len(data.h0_set)}, H1 {len(data.h1_set)}, {int(data.truth.sum())} positives [{time.time() - start:.0f}s]", flush=True)
    return results, fits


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
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--n-jobs', type=int, default=4, help='Seeds run in parallel, one core each')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    done = Parallel(n_jobs=args.n_jobs)(delayed(run_seed)(seed, data_config, args.cache_dir, os.path.abspath(args.data_root), args.output_dir,
                                                         args.alpha) for seed in args.seeds)
    pd.DataFrame([row for results, _ in done for row in results]).to_csv(os.path.join(args.output_dir, 'results.csv'), index=False)
    pd.DataFrame([row for _, fits in done for row in fits]).to_csv(os.path.join(args.output_dir, 'fits.csv'), index=False)


if __name__ == '__main__':
    main()
