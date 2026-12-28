'''
Multiple-instance (bag) membership scores: an instance scorer f(x) on frozen features is trained on bags - H1 bags (n random H1
samples, label 1) against H0 bags (n random H0 samples, label 0) - with the bag score a pooling of its instance scores. Each H1
sample is then scored by f(x), and knockoff counting runs on those scores exactly as for hitting time.

Why: a single H1 sample is a positive with probability pi (4.5% on sparse), so a single-sample H0 / H1 classifier sees a density
ratio close to 1 everywhere. A bag of n H1 samples holds a positive with probability 1 - (1 - pi)^n (60% at n = 20 on sparse), and
pooling (max, log-sum-exp, attention, noisy-OR) puts the gradient on the instances that make an H1 bag look unlike H0 bags.

Validity: only H0 / H1 membership goes into the training, the bags, the folds and the setting choice - never the calibration / test
split or the truth labels. Bags and folds come from RNGs that see nothing but the set sizes and the seed, so the scores are, in
distribution, a symmetric function of the H1 samples, and calibration and test nulls stay exchangeable. Truth labels are used only
for evaluation.

Pre-registered default (fixed before any knockoff or labelled result was seen): MLP (one hidden layer of 64 ReLU units), bag size 20, log-sum-exp pooling
(log-mean-exp, temperature 1), in-sample fit. Training (all settings): standardized features (mean / std of the training H0 and H1),
Adam (learning rate 1e-3, weight decay 1e-2), 300 steps of 512 instances per class (512 / n bags per class), bags drawn from a
fresh random partition of each class every epoch.

Grid (sensitivity): model in (linear, mlp) x bag size in (5, 10, 20, 50) x pooling in (max, lse, attention, noisy_or, mean), plus
bag size 1 (a single-sample classifier, where every pooling is the identity) per model.

Label-free setting choice, per seed: 5 random membership folds (H0 and H1 each split at random). For every grid setting, a model is
fitted on 4 folds of H0 and of H1 and evaluated on the held-out fold:
    pauc (primary):  partial AUC (FPR <= 0.2) of held-out H1 against held-out H0 instance scores. Since H1 = (1 - pi) nulls + pi
                     positives, membership TPR = (1 - pi) FPR + pi TPR(positives), so it is, in expectation, an increasing affine
                     function of the partial AUC of positives against nulls, and comparable across bag sizes and poolings.
    bag_loss:        log loss of the bag label on 500 random held-out bags per class, of the setting's own size and pooling. Larger
                     bags are easier to label, so it favours large n whatever the instance ranking - reported, but secondary.

Variants: in_sample (fitted on all H0 and all H1, then scores H1) and cross_fitted (H1 split into 5 random folds, the same as
density_ratio.py's; each fold scored by a model fitted on all H0 and the other 4 H1 folds), for the default and the chosen settings.
rank_avg: the mean of the ranks of a bag score and of hitting time (50 neighbours) on the same features.

References, recomputed per seed: hitting time (50 neighbours) and in-sample logistic membership (density_ratio.py) on ConvAE and
DINOv2 features. ConvAE hitting time is checked against main's saved scores. With --features dinov2, ConvAE is skipped (no checkpoint
needed): the DINOv2 scores are the same as with both features, and the summary's wins / losses are against DINOv2 hitting time only.

Writes, to --output-dir: {seed}-scores.csv, results.csv (knockoff counting summary per seed and score), summary.csv (means and paired
wins / losses against ConvAE and DINOv2 hitting time), selection.csv (the held-out criteria per seed, feature and setting),
chosen.csv, sensitivity.csv (the in-sample grid, averaged over seeds), diagnostics.csv (held-out membership AUC of the single-sample
classifiers and the bag scores) and timing.csv.

Example (sparse setting):
    PYTHONPATH=<dir with timm> python mil_bags.py --max-training-size 3000 --max-test-positives 100 --convae-dir results/convae-sparse \\
        --reference-dir results/fiedler/sparse/k50 --cache-dir <feature cache> --data-root ../../../data --output-dir results/mil-bags/sparse
'''
import argparse
import os
import time
import zlib
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torch import nn

from density_ratio import check_hitting_time, fit_and_score, fold_assignment, seed_features, summary
from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.graph import graph_scores
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from run_graph_scores import summarize

FEATURES = ('convae', 'dinov2')
MODELS = ('linear', 'mlp')
BAG_SIZES = (5, 10, 20, 50)
POOLINGS = ('max', 'lse', 'attention', 'noisy_or', 'mean')
N_FOLDS = 5
MIL_SEED = 1227 # Seeds the bags, the membership folds of H0 and the model initialisation, together with the data seed
STEPS = 300 # Steps and weight decay set by a label-free check (held-out membership partial AUC, sparse seed 0)
INSTANCES_PER_STEP = 512 # Per class
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
HIDDEN = 64
ATTENTION_HIDDEN = 32
TEMPERATURE = 1.0
EVAL_BAGS = 500 # Held-out bags per class for the bag loss
PAUC_MAX_FPR = 0.2


class MilConfig(NamedTuple):
    model: str
    bag_size: int
    pooling: str

    @property
    def name(self) -> str:
        return F"{self.model}-n{self.bag_size}-{self.pooling}"


DEFAULT = MilConfig('mlp', 20, 'lse')
GRID = [MilConfig(model, 1, 'single') for model in MODELS] + [MilConfig(model, n, pooling) for model in MODELS for n in BAG_SIZES for pooling in POOLINGS]


class InstanceScorer(nn.Module):
    '''Instance logits f(x) (linear, or one hidden layer), and the bag logit of a pooling of them.'''

    def __init__(self, dim: int, config: MilConfig) -> None:
        super().__init__()
        self.config = config
        self.body: nn.Module = nn.Identity() if config.model == 'linear' else nn.Sequential(nn.Linear(dim, HIDDEN), nn.ReLU())
        width = dim if config.model == 'linear' else HIDDEN
        self.head = nn.Linear(width, 1)
        self.attention = nn.Sequential(nn.Linear(width, ATTENTION_HIDDEN), nn.Tanh(), nn.Linear(ATTENTION_HIDDEN, 1)) if config.pooling == 'attention' else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)

    def bag_loss(self, bags: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        '''Per-bag log loss of the bag labels; bags is (bags, n, dim).'''
        hidden = self.body(bags)
        logits = self.head(hidden).squeeze(-1) # (bags, n)
        pooling = self.config.pooling
        if pooling == 'noisy_or': # P(bag) = 1 - prod(1 - sigmoid(s)); log(1 - P) = -sum softplus(s)
            log_none = (-nn.functional.softplus(logits).sum(1)).clamp(max=-1e-7)
            return torch.where(labels == 1, -torch.log(-torch.expm1(log_none)), -log_none)
        if pooling in ('single', 'mean'):
            bag_logits = logits.mean(1)
        elif pooling == 'max':
            bag_logits = logits.max(1).values
        elif pooling == 'lse': # Log-mean-exp, so the bag logit doesn't grow with n
            bag_logits = TEMPERATURE * (torch.logsumexp(logits / TEMPERATURE, 1) - np.log(logits.shape[1]))
        elif pooling == 'attention':
            assert self.attention is not None
            weights = torch.softmax(self.attention(hidden).squeeze(-1), 1)
            bag_logits = (weights * logits).sum(1)
        else:
            raise ValueError(pooling)
        return nn.functional.binary_cross_entropy_with_logits(bag_logits, labels, reduction='none')


class IndexStream:
    '''Indices of a set, epoch after epoch, each epoch a fresh random permutation (so bags are a fresh random partition per epoch).'''

    def __init__(self, size: int, rng: np.random.Generator) -> None:
        self.size, self.rng, self.buffer = size, rng, np.empty(0, dtype=int)

    def take(self, count: int) -> np.ndarray:
        while len(self.buffer) < count:
            self.buffer = np.r_[self.buffer, self.rng.permutation(self.size)]
        taken, self.buffer = self.buffer[:count], self.buffer[count:]
        return taken


def fit_seed(seed: int, config: MilConfig, fold: int) -> int:
    '''The RNG seed of one fit: from the data seed, the setting and the fold (-1 for in-sample) only.'''
    return int(np.random.SeedSequence([MIL_SEED, seed, zlib.crc32(config.name.encode()), fold + 1]).generate_state(1)[0])


def fit_mil(config: MilConfig, rng_seed: int, h0: np.ndarray, h1: np.ndarray, to_score: list[np.ndarray],
            held_out: tuple[np.ndarray, np.ndarray] | None) -> tuple[list[np.ndarray], float]:
    '''Trains an instance scorer on bags of h0 (0) and h1 (1). Returns the instance scores of each array in to_score, and the mean log
    loss of random held-out bags (of held_out = (H0, H1)), or nan.'''
    torch.set_num_threads(1)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    train = np.vstack((h0, h1))
    mean, std = train.mean(0), train.std(0) + 1e-6
    x0 = torch.tensor((h0 - mean) / std, dtype=torch.float32)
    x1 = torch.tensor((h1 - mean) / std, dtype=torch.float32)
    model = InstanceScorer(h0.shape[1], config)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    n = config.bag_size
    bags = max(1, round(INSTANCES_PER_STEP / n))
    streams = (IndexStream(len(h0), rng), IndexStream(len(h1), rng))
    labels = torch.cat((torch.zeros(bags), torch.ones(bags)))
    model.train()
    for _ in range(STEPS):
        batch = torch.cat((x0[streams[0].take(bags * n)].view(bags, n, -1), x1[streams[1].take(bags * n)].view(bags, n, -1)))
        loss = model.bag_loss(batch, labels).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = [model(torch.tensor((x - mean) / std, dtype=torch.float32)).numpy().astype(np.float64) for x in to_score]
        bag_loss = float('nan')
        if held_out is not None:
            eval_rng = np.random.default_rng([rng_seed, 1])
            sets = [torch.tensor((x - mean) / std, dtype=torch.float32) for x in held_out]
            batch = torch.stack([s[eval_rng.choice(len(s), n, replace=n > len(s))] for s in sets for _ in range(EVAL_BAGS)])
            bag_loss = float(model.bag_loss(batch, torch.cat((torch.zeros(EVAL_BAGS), torch.ones(EVAL_BAGS)))).mean())
    return scores, bag_loss


def membership_pauc(h0_scores: np.ndarray, h1_scores: np.ndarray) -> float:
    '''Partial AUC (FPR <= PAUC_MAX_FPR, McClish-standardized) of H1 against H0 scores: a label-free criterion.'''
    return float(roc_auc_score(np.r_[np.zeros(len(h0_scores)), np.ones(len(h1_scores))], np.r_[h0_scores, h1_scores], max_fpr=PAUC_MAX_FPR))


def membership_auc(h0_scores: np.ndarray, h1_scores: np.ndarray) -> float:
    '''AUC of H1 against H0 scores (label-free; recorded, not used for the choice).'''
    return float(roc_auc_score(np.r_[np.zeros(len(h0_scores)), np.ones(len(h1_scores))], np.r_[h0_scores, h1_scores]))


def held_out_logistic(seed: int, h0: np.ndarray, h1: np.ndarray, folds0: np.ndarray, folds1: np.ndarray) -> float:
    '''The selection criterion (held-out membership partial AUC) of the single-sample logistic classifier, on the same folds.'''
    values = []
    for fold in range(N_FOLDS):
        held_h0, held_h1 = h0[folds0 == fold], h1[folds1 == fold]
        scores, _ = fit_and_score('logistic', seed, h0[folds0 != fold], h1[folds1 != fold], np.vstack((held_h0, held_h1)))
        values.append(membership_pauc(scores[:len(held_h0)], scores[len(held_h0):]))
    return float(np.mean(values))


def mil_scores(seed: int, feature: str, h0: np.ndarray, h1: np.ndarray, n_jobs: int) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, MilConfig]]:
    '''In-sample scores of every grid setting, the label-free choices, and the cross-fitted scores of the default and the chosen
    settings. Returns {score name: H1 scores}, the selection rows and {selector: chosen setting}.'''
    folds1 = fold_assignment(len(h1), seed) # The same random H1 folds as density_ratio.py's cross-fitting
    folds0 = np.random.default_rng([MIL_SEED, seed, len(h0)]).permutation(np.arange(len(h0)) % N_FOLDS)
    jobs: list[tuple[MilConfig, int, np.ndarray, np.ndarray, list[np.ndarray], tuple[np.ndarray, np.ndarray] | None]]
    jobs = [(config, -1, h0, h1, [h1], None) for config in GRID]
    jobs += [(config, fold, h0[folds0 != fold], h1[folds1 != fold], [h0[folds0 == fold], h1[folds1 == fold]], (h0[folds0 == fold], h1[folds1 == fold]))
             for config in GRID for fold in range(N_FOLDS)]
    fitted = Parallel(n_jobs=n_jobs)(delayed(fit_mil)(config, fit_seed(seed, config, fold), a, b, s, held) for config, fold, a, b, s, held in jobs)
    scores = {F"{feature}-mil-{config.name}-in_sample": fitted[i][0][0] for i, config in enumerate(GRID)}
    selection = []
    for i, config in enumerate(GRID):
        folds = fitted[len(GRID) + i * N_FOLDS: len(GRID) + (i + 1) * N_FOLDS]
        selection.append(dict(seed=seed, feature=feature, setting=config.name, model=config.model, bag_size=config.bag_size, pooling=config.pooling,
                              pauc=np.mean([membership_pauc(s[0], s[1]) for s, _ in folds]), bag_loss=np.mean([loss for _, loss in folds]),
                              auc=np.mean([membership_auc(s[0], s[1]) for s, _ in folds])))
    table = pd.DataFrame(selection)
    chosen = {'pauc': GRID[int(table['pauc'].values.argmax())], 'bag_loss': GRID[int(table['bag_loss'].values.argmin())]}

    cross_configs = list(dict.fromkeys([DEFAULT, *chosen.values()]))
    cross_jobs = [(config, fold) for config in cross_configs for fold in range(N_FOLDS)]
    cross_fitted = Parallel(n_jobs=n_jobs)(delayed(fit_mil)(config, fit_seed(seed, config, N_FOLDS + fold), h0, h1[folds1 != fold], [h1[folds1 == fold]], None)
                                           for config, fold in cross_jobs)
    for c, config in enumerate(cross_configs):
        values = np.empty(len(h1))
        for fold in range(N_FOLDS):
            values[folds1 == fold] = cross_fitted[c * N_FOLDS + fold][0][0]
        scores[F"{feature}-mil-{config.name}-cross_fitted"] = values
    return scores, selection, chosen


def paired(results: pd.DataFrame, baseline: str) -> pd.DataFrame:
    '''Per method: seeds with higher / equal / lower TD%, and higher / lower partial AUC, than the baseline method (same seed).'''
    base = results[results['method'] == baseline].set_index('seed')
    rows = []
    for method, group in results.groupby('method', sort=False):
        group = group.set_index('seed')
        td, pauc = group['tdr'] - base.loc[group.index, 'tdr'], group['partial_auc_fdr'] - base.loc[group.index, 'partial_auc_fdr']
        rows.append(dict(method=method, td=F"{(td > 0).sum()}/{(td == 0).sum()}/{(td < 0).sum()}", pauc=F"{(pauc > 0).sum()}/{(pauc < 0).sum()}"))
    return pd.DataFrame(rows).set_index('method')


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
    parser.add_argument('--features', nargs='+', default=list(FEATURES), choices=FEATURES, help='Feature spaces (default: both)')
    parser.add_argument('--convae-dir', default=None, help='Results directory of the ConvAE runs (checkpoints 2-{seed}-*.pt); needed for convae')
    parser.add_argument('--reference-dir', default=None, help="Main's graph scores of the same runs, to check ConvAE hitting time against")
    parser.add_argument('--check-scores-dir', default=None, help='A directory of {seed}-*scores.csv with reference scores to check against')
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--n-jobs', type=int, default=8)
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    if 'convae' in args.features and args.convae_dir is None:
        parser.error('--convae-dir is needed for the convae features')
    return args


def check_references(check_dir: str | None, seed: int, scores: dict[str, np.ndarray]) -> None:
    '''Recomputed reference scores must match saved ones of the same names (where saved), up to float rounding.'''
    if check_dir is None:
        return
    for path in sorted(p for p in os.listdir(check_dir) if p.startswith(F"{seed}-") and p.endswith('scores.csv')):
        saved = pd.read_csv(os.path.join(check_dir, path))
        for name in set(saved.columns) & set(scores) - {'is_test', 'truth'}:
            assert np.allclose(saved[name].values, scores[name], rtol=1e-3, atol=1e-5), F"Seed {seed}: {name} doesn't match {path}"
            print(F"  checked {name} against {path}", flush=True)


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    table = pretrained_feature_table('dinov2', args.dataset, (args.null_class, args.positive_class), os.path.join(args.cache_dir, 'dinov2-features.npz'))
    results: list[dict[str, Any]] = []
    selection: list[dict[str, Any]] = []
    chosen_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []

    for seed in args.seeds:
        start = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        data = load_seed_data(seed, data_config)
        print(F"Seed {seed}: H0 {len(data.h0_set)}, H1 {len(data.h1_set)} ({int(data.truth.sum())} positives; l={data.l}, m={data.m})", flush=True)
        images = {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()}
        features = seed_features(args.features, args.convae_dir or '', seed, images, table)
        seed_scores: dict[str, np.ndarray] = {'is_test': np.r_[np.zeros(data.l), np.ones(data.m)].astype(int), 'truth': data.truth}
        labels: dict[str, tuple[str, str, str]] = {} # score name -> feature, kind, variant

        for feature, sets in features.items():
            h0, h1 = sets['h0'], sets['h1']
            hitting_time = graph_scores(h0, h1, 'hitting_time', args.n_neighbors)
            if feature == 'convae':
                check_hitting_time(args.reference_dir, seed, hitting_time)
            logistic, chosen_c = fit_and_score('logistic', seed, h0, h1, h1)
            seed_scores[F"{feature}-hitting_time"], labels[F"{feature}-hitting_time"] = hitting_time, (feature, 'hitting_time', 'reference')
            seed_scores[F"{feature}-logistic-in_sample"], labels[F"{feature}-logistic-in_sample"] = logistic, (feature, 'logistic', 'reference')

            fit_start = time.time()
            scores, rows, chosen = mil_scores(seed, feature, h0, h1, args.n_jobs)
            selection += rows
            chosen_rows += [dict(seed=seed, feature=feature, selector=selector, setting=config.name) for selector, config in chosen.items()]
            for name, values in scores.items():
                seed_scores[name], labels[name] = values, (feature, name[len(feature) + 5:].rsplit('-', 1)[0], name.rsplit('-', 1)[1])
            named = {'headline': F"{DEFAULT.name}-in_sample", 'headline_cross_fitted': F"{DEFAULT.name}-cross_fitted",
                     'selected': F"{chosen['pauc'].name}-in_sample", 'selected_cross_fitted': F"{chosen['pauc'].name}-cross_fitted",
                     'selected_bag_loss': F"{chosen['bag_loss'].name}-in_sample"}
            for alias, source in named.items():
                seed_scores[F"{feature}-mil-{alias}"], labels[F"{feature}-mil-{alias}"] = scores[F"{feature}-mil-{source}"], (feature, 'mil', alias)
            for alias in ('headline', 'selected'):
                name = F"{feature}-mil-{alias}-rank_avg"
                seed_scores[name] = (rankdata(seed_scores[F"{feature}-mil-{alias}"]) + rankdata(hitting_time)) / 2
                labels[name] = (feature, 'mil', F"{alias}_rank_avg")
            logistic_pauc = held_out_logistic(seed, h0, h1, np.random.default_rng([MIL_SEED, seed, len(h0)]).permutation(np.arange(len(h0)) % N_FOLDS),
                                              fold_assignment(len(h1), seed))
            selected_rows = pd.DataFrame(rows).set_index('setting')
            diagnostics.append(dict(seed=seed, feature=feature, logistic_C=chosen_c, logistic_pauc=logistic_pauc,
                                    **{F"{model}_n1_pauc": selected_rows.loc[F"{model}-n1-single", 'pauc'] for model in MODELS},
                                    default_pauc=selected_rows.loc[DEFAULT.name, 'pauc'], chosen=chosen['pauc'].name,
                                    chosen_pauc=selected_rows.loc[chosen['pauc'].name, 'pauc'],
                                    logistic_spread=float(np.std(logistic)), default_spread=float(np.std(scores[F"{feature}-mil-{DEFAULT.name}-in_sample"]))))
            timing.append(dict(seed=seed, feature=feature, seconds=time.time() - fit_start))
            print(F"  {feature}: chosen {chosen['pauc'].name} (pauc), {chosen['bag_loss'].name} (bag loss); logistic {chosen_c}; "
                  F"held-out membership pAUC logistic {logistic_pauc:.4f}, default {diagnostics[-1]['default_pauc']:.4f}, "
                  F"chosen {diagnostics[-1]['chosen_pauc']:.4f} [{time.time() - fit_start:.0f}s]", flush=True)

        check_references(args.check_scores_dir, seed, seed_scores)
        for name, (feature, kind, variant) in labels.items():
            row = summarize(name, seed, count_knockoffs(seed_scores[name], data.truth, data.l, data.m, args.alpha), data.positive_size, args.alpha)
            results.append(dict(row, feature=feature, classifier=kind, variant=variant))
            if variant not in ('in_sample', 'cross_fitted'):
                print(F"  {name:<44} TD% {row['tdr']:5.1f}, FDP {row['fdr'] / 100:.3f}, AUC {row['auc']:.3f}, partial AUC {row['partial_auc_fdr']:.3f}", flush=True)
        print(F"  [{time.time() - start:.0f}s]", flush=True)
        pd.DataFrame(seed_scores).to_csv(os.path.join(args.output_dir, F"{seed}-scores.csv"), index=False, float_format='%.7g')
        for name, rows_ in (('results', results), ('selection', selection), ('chosen', chosen_rows), ('diagnostics', diagnostics), ('timing', timing)):
            pd.DataFrame(rows_).to_csv(os.path.join(args.output_dir, F"{name}.csv"), index=False)

    frame = pd.DataFrame(results) # density_ratio.summary's default baseline is 'convae-hitting_time', as named here
    with_convae = 'convae' in args.features
    table_ = summary(frame, None, None, args.n_neighbors, 'convae-hitting_time' if with_convae else 'dinov2-hitting_time').set_index('method')
    table_['td_vs_dinov2_ht'] = paired(frame, 'dinov2-hitting_time')['td']
    table_['pauc_vs_dinov2_ht'] = paired(frame, 'dinov2-hitting_time')['pauc']
    if with_convae:
        table_ = table_.rename(columns={'td_wins_ties_losses': 'td_vs_convae_ht', 'pauc_wins_losses': 'pauc_vs_convae_ht'}).reset_index()
    else: # The same wins / losses as td_vs_dinov2_ht
        table_ = table_.drop(columns=['td_wins_ties_losses', 'pauc_wins_losses']).reset_index()
    table_.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False, float_format='%.4g')
    grid = table_[table_['variant'] == 'in_sample'].copy()
    grid['setting'] = grid['method'].str.split('-mil-').str[1].str.rsplit('-', n=1).str[0]
    crit = pd.DataFrame(selection).groupby(['feature', 'setting'])[['pauc', 'bag_loss']].mean().reset_index()
    sensitivity = grid.merge(crit, on=['feature', 'setting'])
    sensitivity.to_csv(os.path.join(args.output_dir, 'sensitivity.csv'), index=False, float_format='%.4g')
    shown = table_[~table_['variant'].isin(['in_sample', 'cross_fitted'])]
    print(shown.drop(columns=['classifier', 'seeds']).to_string(index=False, float_format=lambda value: F"{value:.3f}"))


if __name__ == '__main__':
    main()
