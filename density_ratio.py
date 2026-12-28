'''
Density-ratio scores: a classifier of H0 (label 0) against H1 (label 1) membership, on frozen features, scores the H1 samples, and
knockoff counting runs on those scores exactly as for hitting time.

Why: P(H1 member | x) is monotone in f_H1 / f_H0 = (1 - pi) + pi * f1 / f0, so it ranks the H1 samples like the likelihood ratio
f1 / f0 of positives to nulls. Unlike distance-based scores (kNN, hitting time), a classifier can use a separating direction.

Validity: only H0 / H1 membership goes into the scores, the fold assignment and the hyperparameter choices - never the calibration /
test split or the truth labels. Fold assignment is a random partition of H1 from its own RNG, so the scores are, in distribution, a
symmetric function of the H1 samples, and calibration and test nulls stay exchangeable. Truth labels are used only for evaluation and
for the labelled limit (an offline reference, which never goes to knockoff counting).

Features (frozen): convae (the run's ConvAE codes, from its checkpoint), dinov2 (DINOv2 ViT-S/14 CLS token, cached by
encoder_diagnostic.py) and pixels_unit (each image's 784 pixels divided by their norm).

Classifiers: logistic (L2, standardized, class-balanced, C by inner cross-validation of log loss), knn (k by inner cross-validation of
log loss), hgb (histogram gradient boosting, class-balanced, iterations by early stopping on membership log loss), mlp (one hidden
layer, iterations by early stopping).

Variants: cross_fitted (H1 split into 5 random folds; each fold scored by a model fitted on all H0 and the other 4 H1 folds) and
in_sample (fitted on all H0 and all H1, then scores H1). Also rank_avg: the mean of the ranks of a cross-fitted score and of ConvAE
hitting time (50 neighbours, as main).

Writes, to --output-dir: {seed}-scores.csv (every score of the seed's H1 samples, with is_test and truth), results.csv (knockoff
counting summary per seed and score), summary.csv (means per score, and seeds better / worse than ConvAE hitting time, next to the
reference methods), labelled.csv (the labelled limit), hyperparameters.csv and timing.csv.

Example (sparse setting):
    PYTHONPATH=<dir with timm> python density_ratio.py --seeds 0 1 --max-training-size 3000 --max-test-positives 100 \\
        --convae-dir results/convae-sparse --reference-dir results/fiedler/sparse/k50 --cache-dir <feature cache> \\
        --data-root ../../data --output-dir results/density-ratio/sparse

Example (medium setting, the two best sparse variants only):
    PYTHONPATH=<dir with timm> python density_ratio.py --max-training-size 1000 --max-test-size 500 --features dinov2 pixels_unit \
        --classifiers logistic --convae-dir results/convae-medium --reference-dir results/fiedler/medium/k50 \
        --pixel-reference-dir results/unit-pixels/medium --cache-dir <feature cache> --output-dir results/density-ratio/medium
'''
import argparse
import glob
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.graph import graph_scores
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import Features, convae_features, convae_from_checkpoint, labelled_metrics, load_seed_data, lookup, pretrained_feature_table
from run_graph_scores import summarize

FEATURES = ('convae', 'dinov2', 'pixels_unit')
CLASSIFIERS = ('logistic', 'knn', 'hgb', 'mlp')
N_FOLDS = 5
FOLD_SEED = 20261227 # Fold assignment RNG: fixed, and independent of the data seed's calibration / test split


def make_classifier(name: str, seed: int) -> BaseEstimator:
    '''An unfitted membership classifier. Its hyperparameters are chosen inside fit, from membership only.'''
    inner_cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-6, 2, 9), cv=inner_cv, scoring='neg_log_loss',
                                                                    class_weight='balanced', max_iter=5000))
    if name == 'knn':
        return GridSearchCV(KNeighborsClassifier(), {'n_neighbors': [10, 25, 50, 100, 200, 400, 800]}, scoring='neg_log_loss', cv=inner_cv)
    if name == 'hgb':
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000, max_leaf_nodes=15, l2_regularization=1.0,
                                              early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, scoring='loss',
                                              class_weight='balanced', random_state=seed)
    if name == 'mlp':
        return make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                                                             n_iter_no_change=20, max_iter=500, random_state=seed))
    raise ValueError(name)


def membership_score(model: BaseEstimator, x: np.ndarray) -> np.ndarray:
    '''A score monotone in the fitted P(H1 | x): the log-odds where the model has them (no ties from saturated probabilities).'''
    if hasattr(model, 'decision_function') and not isinstance(model, GridSearchCV):
        return np.asarray(model.decision_function(x))
    return np.asarray(model.predict_proba(x))[:, 1]


def chosen_hyperparameters(name: str, model: BaseEstimator) -> str:
    if name == 'logistic':
        return F"C={model[-1].C_[0]:g}"
    if name == 'knn':
        return F"k={model.best_params_['n_neighbors']}"
    if name == 'hgb':
        return F"iterations={model.n_iter_}"
    return F"iterations={model[-1].n_iter_}"


def fit_and_score(name: str, seed: int, h0: np.ndarray, h1_train: np.ndarray, h1_score: np.ndarray) -> tuple[np.ndarray, str]:
    '''Fits a membership classifier on H0 (0) and h1_train (1), and scores h1_score. Returns the scores and the chosen hyperparameters.'''
    model = clone(make_classifier(name, seed))
    model.fit(np.vstack((h0, h1_train)), np.r_[np.zeros(len(h0)), np.ones(len(h1_train))])
    return membership_score(model, h1_score), chosen_hyperparameters(name, model)


def fold_assignment(n: int, seed: int) -> np.ndarray:
    '''A random partition of n H1 samples into N_FOLDS near-equal folds, from an RNG that sees nothing but n and the seed.'''
    folds = np.arange(n) % N_FOLDS
    return np.random.default_rng([FOLD_SEED, seed]).permutation(folds)


def density_ratio_scores(name: str, seed: int, h0: np.ndarray, h1: np.ndarray, n_jobs: int) -> tuple[dict[str, np.ndarray], list[str]]:
    '''Cross-fitted and in-sample scores of the H1 samples. Returns {variant: scores}, and the hyperparameters chosen per fit.'''
    folds = fold_assignment(len(h1), seed)
    jobs = [(h1[folds != fold], h1[folds == fold]) for fold in range(N_FOLDS)] + [(h1, h1)]
    fitted = Parallel(n_jobs=n_jobs)(delayed(fit_and_score)(name, seed, h0, train, score) for train, score in jobs)
    cross_fitted = np.empty(len(h1))
    for fold in range(N_FOLDS):
        cross_fitted[folds == fold] = fitted[fold][0]
    return {'cross_fitted': cross_fitted, 'in_sample': fitted[-1][0]}, [params for _, params in fitted]


def seed_features(names: list[str], convae_dir: str, seed: int, images: dict[str, torch.Tensor], table: dict[str, np.ndarray]) -> dict[str, Features]:
    '''The named feature sets of H0 and H1.'''
    pixels = {name: x.reshape(len(x), -1).numpy() for name, x in images.items()}
    features: dict[str, Features] = {}
    if 'convae' in names:
        features['convae'] = convae_features(convae_from_checkpoint(convae_dir, seed), images)
    if 'dinov2' in names:
        features['dinov2'] = lookup(table, images, slice(0, next(iter(table.values())).shape[0] // 2)) # The CLS token (then the mean patch token)
    if 'pixels_unit' in names:
        features['pixels_unit'] = {name: x / np.linalg.norm(x, axis=1, keepdims=True) for name, x in pixels.items()}
    return {feature: {name: values.astype(np.float32) for name, values in sets.items()} for feature, sets in features.items()}


def check_hitting_time(reference_dir: str | None, seed: int, scores: np.ndarray) -> None:
    '''ConvAE hitting time here must reproduce main's saved scores for the seed (so the data and the codes are the same).'''
    if reference_dir is None:
        return
    path, = glob.glob(os.path.join(reference_dir, F"2-{seed}-*-graph-hitting-time-scores.csv"))
    saved = pd.read_csv(path, index_col=0).sort_index()['score'].values
    assert np.allclose(saved, scores, rtol=1e-4, atol=1e-6), F"Seed {seed}: ConvAE hitting time doesn't reproduce {path}"


def summary(results: pd.DataFrame, reference_path: str | None, pixel_reference_path: str | None, n_neighbors: int,
            baseline: str = 'convae-hitting_time') -> pd.DataFrame:
    '''Per score: mean TD%, seeds with discoveries, mean FDR (realised FDP, 0 without discoveries), mean AUC and partial AUC (test
    samples), and per-seed wins / ties / losses against baseline (default: ConvAE hitting time). Main's kNN, AdaDetect and supervised CNN are added from
    reference_path (main's graph-results.csv), and unit-length and standardized pixel hitting time (at n_neighbors) from
    pixel_reference_path (run_unit_pixels.py's results.csv), when given.'''
    if reference_path is not None:
        reference = pd.read_csv(reference_path)
        reference = reference[reference['method'].isin(['VAE Detect (kNN)', 'AdaDetect', 'Supervised CNN']) & reference['seed'].isin(results['seed'])]
        results = pd.concat((results, reference.assign(feature='main', classifier=reference['method'], variant='reference')))
    if pixel_reference_path is not None:
        pixels = pd.read_csv(pixel_reference_path)
        pixels = pixels[pixels['variant'].isin(['unit_pixels', 'standardized_pixels']) & (pixels['score'] == 'hitting_time')
                        & (pixels['k'] == n_neighbors) & pixels['seed'].isin(results['seed'])]
        results = pd.concat((results, pixels.assign(feature=pixels['variant'], classifier='hitting_time', variant='reference')))
    hitting = results[results['method'] == baseline].set_index('seed')
    rows = []
    for (method, feature, classifier, variant), group in results.groupby(['method', 'feature', 'classifier', 'variant'], sort=False):
        group = group.set_index('seed')
        td, pauc = group['tdr'] - hitting.loc[group.index, 'tdr'], group['partial_auc_fdr'] - hitting.loc[group.index, 'partial_auc_fdr']
        rows.append(dict(method=method, feature=feature, classifier=classifier, variant=variant, seeds=len(group), mean_td=group['tdr'].mean(),
                         seeds_with_discoveries=int((group['discoveries'] > 0).sum()), mean_fdr=group['fdr'].mean() / 100,
                         auc=group['auc'].mean(), partial_auc_fdr=group['partial_auc_fdr'].mean(),
                         td_wins_ties_losses=F"{(td > 0).sum()}/{(td == 0).sum()}/{(td < 0).sum()}",
                         pauc_wins_losses=F"{(pauc > 0).sum()}/{(pauc < 0).sum()}"))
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
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of the hitting time graph (default: 50, as main)')
    parser.add_argument('--features', nargs='+', default=list(FEATURES), choices=FEATURES)
    parser.add_argument('--classifiers', nargs='+', default=list(CLASSIFIERS), choices=CLASSIFIERS)
    parser.add_argument('--no-labelled', action='store_true', help='Skip the labelled limit')
    parser.add_argument('--convae-dir', required=True, help='Results directory of the ConvAE runs (checkpoints 2-{seed}-*.pt)')
    parser.add_argument('--reference-dir', default=None, help="Main's graph scores of the same runs, to check ConvAE hitting time against")
    parser.add_argument('--pixel-reference-dir', default=None, help="run_unit_pixels.py's results of the same setting, for the summary")
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--feature-device', default='mps', choices=['cpu', 'mps', 'cuda'], help='Device for DINOv2, if not cached')
    parser.add_argument('--n-jobs', type=int, default=6)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    table: dict[str, np.ndarray] = {}
    if 'dinov2' in args.features:
        common.DEVICE = torch.device(args.feature_device)
        table = pretrained_feature_table('dinov2', args.dataset, (args.null_class, args.positive_class), os.path.join(args.cache_dir, 'dinov2-features.npz'))
        common.DEVICE = torch.device('cpu')
    results: list[dict[str, Any]] = []
    labelled: list[dict[str, Any]] = []
    hyperparameters: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []

    def record(name: str, feature: str, classifier: str, variant: str, values: np.ndarray, seed_scores: dict[str, np.ndarray]) -> dict[str, Any]:
        seed_scores[name] = values
        row = summarize(name, seed, count_knockoffs(values, data.truth, data.l, data.m, args.alpha), data.positive_size, args.alpha)
        results.append(dict(row, feature=feature, classifier=classifier, variant=variant))
        return results[-1]

    for seed in args.seeds:
        data = load_seed_data(seed, data_config)
        print(F"Seed {seed}: H0 {len(data.h0_set)}, H1 {len(data.h1_set)} ({int(data.truth.sum())} positives; l={data.l}, m={data.m})", flush=True)
        images = {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()} # The H0/H1 copies carry a graph
        features = seed_features(args.features, args.convae_dir, seed, images, table)
        seed_scores: dict[str, np.ndarray] = {'is_test': np.r_[np.zeros(data.l), np.ones(data.m)].astype(int), 'truth': data.truth}

        convae = features if 'convae' in features else seed_features(['convae'], args.convae_dir, seed, images, table)
        hitting_time = graph_scores(convae['convae']['h0'], convae['convae']['h1'], 'hitting_time', args.n_neighbors)
        check_hitting_time(args.reference_dir, seed, hitting_time)
        reference = record('convae-hitting_time', 'convae', 'hitting_time', 'graph', hitting_time, seed_scores)
        print(F"  {'convae hitting time':<36} TD% {reference['tdr']:5.1f}, AUC {reference['auc']:.3f}, partial AUC {reference['partial_auc_fdr']:.3f}", flush=True)

        for feature, sets in features.items():
            for classifier in args.classifiers:
                start = time.time()
                scores, params = density_ratio_scores(classifier, seed, sets['h0'], sets['h1'], args.n_jobs)
                hyperparameters += [dict(seed=seed, feature=feature, classifier=classifier, fit=('in_sample' if i == N_FOLDS else F"fold_{i}"), chosen=p)
                                    for i, p in enumerate(params)]
                ranked = {**scores, 'rank_avg': (rankdata(scores['cross_fitted']) + rankdata(hitting_time)) / 2}
                for variant, values in ranked.items():
                    row = record(F"{feature}-{classifier}-{variant}", feature, classifier, variant, values, seed_scores)
                    print(F"  {feature + ' ' + classifier + ' ' + variant:<36} TD% {row['tdr']:5.1f}, FDP {row['fdr'] / 100:.3f}, AUC {row['auc']:.3f}, "
                          F"partial AUC {row['partial_auc_fdr']:.3f}", flush=True)
                timing.append(dict(seed=seed, feature=feature, classifier=classifier, seconds=time.time() - start))
                print(F"    [{time.time() - start:.0f}s; {', '.join(params)}]", flush=True)
            if not args.no_labelled:
                labelled += [dict(row, seed=seed, feature=feature) for row in labelled_metrics(sets['h1'], data.truth, seed_scores['is_test'])]

        pd.DataFrame(seed_scores).to_csv(os.path.join(args.output_dir, F"{seed}-scores.csv"), index=False, float_format='%.7g')
        for name, rows in (('results', results), ('labelled', labelled), ('hyperparameters', hyperparameters), ('timing', timing)):
            pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, F"{name}.csv"), index=False)
    reference_path = None if args.reference_dir is None else os.path.join(args.reference_dir, 'graph-results.csv')
    pixel_reference_path = None if args.pixel_reference_dir is None else os.path.join(args.pixel_reference_dir, 'results.csv')
    summary_table = summary(pd.DataFrame(results), reference_path, pixel_reference_path, args.n_neighbors)
    summary_table.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False, float_format='%.4g')
    print(summary_table.to_string(index=False, float_format=lambda value: F"{value:.3f}"))


if __name__ == '__main__':
    main()
