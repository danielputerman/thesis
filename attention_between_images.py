'''
Attention between images (discovery/attention.py) as the score of H1, on the sparse Fashion-MNIST setting. The plan, fixed before any
discovery count on T-shirts against Shirts, is results/attention-between-images/PLAN.md. Two versions:

    transfer:  the attention-adadetect project's checkpoints, trained on CIFAR-100 problems, used unchanged with its PCA.
    retrained: the same architecture trained on simulated problems from the 8 Fashion-MNIST classes other than T-shirt and Shirt.

Steps (in this order):
    features:   frozen DINOv2 features of all of Fashion-MNIST, preprocessed as the project does (needs timm on PYTHONPATH).
    reproduce:  re-runs some of the project's own final evaluation, against its saved results, with this repository's code.
    select:     cross-validation of the retrained version over held-out pairs of the 8 classes (variant and number of steps).
    train:      trains the selected variants on all 8 classes.
    score:      scores the seeds' H1, and the all-null H1 (its positives removed), and runs knockoff counting.
'''
import argparse
import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import datasets

from discovery import common
from discovery.attention import FEATURE_DIM, AttentionScorer
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import image_keys, load_seed_data
from run_graph_scores import summarize

DATA_CONFIG: dict[str, Any] = dict(dataset_name='fashion_mnist', null_class=0, positive_class=6, max_training_size=3000, max_test_size=None, max_test_positives=100)
TRAIN_CLASSES = (1, 2, 3, 4, 5, 7, 8, 9)
FOLDS = ((2, 4), (5, 7), (1, 3), (8, 9)) # Held-out classes: Pullover / Coat, Sandal / Sneaker, Trouser / Dress, Bag / Ankle boot
N0, L, M, POSITIVES = 1900, 1100, 1100, 100 # The sparse setting's sizes
STEPS, CHECKS = 2000, 12 # As the project
VALIDATION_EPISODES = 20 # Per ordered pair of held-out classes
ALPHA = 0.1


# ---------------------------------------------------------------- features

def dinov2_cls(images: np.ndarray, device: str) -> np.ndarray:
    '''The project's features.py: DINOv2-small CLS features of uint8 RGB images (n, height, width, 3).'''
    import timm
    model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 128):
            batch = torch.from_numpy(images[i:i + 128]).permute(0, 3, 1, 2).float() / 255
            batch = F.interpolate(batch, size=224, mode='bicubic', antialias=False).clamp(0, 1).to(device) # Resized on the CPU: older MPS lacks bicubic
            out.append(model((batch - mean) / std).float().cpu())
    return torch.cat(out).numpy()


class Whitening:
    '''PCA whitening to FEATURE_DIM dimensions, as the project's Pool.'''
    def __init__(self, fit: np.ndarray) -> None:
        fit = fit.astype(np.float64)
        self.mean = fit.mean(0)
        _, s, self.vt = np.linalg.svd(fit - self.mean, full_matrices=False)
        self.scale = s[:FEATURE_DIM] / np.sqrt(len(fit))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float64) - self.mean) @ self.vt[:FEATURE_DIM].T / self.scale).astype(np.float32)


def project_whitening(project_dir: str) -> tuple[Whitening, np.ndarray, np.ndarray, np.ndarray]:
    '''The project's PCA (fitted on its 64 CIFAR-100 training classes), its class permutation, and its features and labels.'''
    saved = np.load(os.path.join(project_dir, 'features.npz'))
    x, y = saved['x'], saved['y']
    classes = np.random.default_rng(0).permutation(100)
    return Whitening(x[np.isin(y, classes[:64])]), classes, x, y


def extract_features(args: argparse.Namespace) -> None:
    # Check: the same features as the project's, on its first CIFAR-100 images
    cifar = datasets.CIFAR100(args.cifar_root, train=True, download=False).data[:256]
    expected = np.load(os.path.join(args.project_dir, 'features.npz'))['x'][:256]
    error = np.abs(dinov2_cls(cifar, args.device) - expected).max()
    print(F"Largest difference from the project's features: {error:.2e} (their largest value: {np.abs(expected).max():.1f})", flush=True)
    assert error < 0.05
    splits = [datasets.FashionMNIST(common.DATA_ROOT, train=train, download=False) for train in (True, False)]
    images = torch.cat([split.data for split in splits])
    x = dinov2_cls(np.repeat(images.numpy()[..., None], 3, axis=-1), args.device)
    np.savez(args.features, x=x, y=torch.cat([split.targets for split in splits]).numpy(), keys=np.array(image_keys(images.float() / 255)))
    print('Saved', x.shape, bool(np.isfinite(x).all()))


# ---------------------------------------------------------------- scores and counting

def load_scorer(state: dict[str, torch.Tensor], use_mixed: bool, device: str) -> AttentionScorer:
    model = AttentionScorer(use_mixed)
    model.load_state_dict(state)
    return model.eval().to(device)


def score(model: AttentionScorer, h0: np.ndarray, h1: np.ndarray, device: str) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(h0).to(device), torch.from_numpy(h1).to(device)).cpu().numpy()


def fast_count(calibration: np.ndarray, test: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    '''Which test samples count_knockoffs discovers (the same threshold, vectorized).'''
    thresholds = np.unique(np.r_[calibration, test])
    ktest = len(test) - np.searchsorted(np.sort(test), thresholds, 'left')
    v = len(calibration) - np.searchsorted(np.sort(calibration), thresholds, 'left')
    passed = ((v + 1) / (len(calibration) + 1)) * (len(test) / np.maximum(ktest, 1e-9)) <= alpha
    return test >= thresholds[passed].min() if passed.any() else np.zeros(len(test), dtype=bool)


def evaluate(calibration: np.ndarray, test: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    found = fast_count(calibration, test)
    return dict(n_rej=int(found.sum()), power=float(found[truth == 1].mean()), fdp=float((truth[found] == 0).mean()) if found.any() else 0.0,
                auroc=float(roc_auc_score(truth, test)))


def reproduce(args: argparse.Namespace) -> None:
    '''The first repeats of the project's final evaluation (its episode function, reimplemented), against its results.json.'''
    whitening, classes, x, y = project_whitening(args.project_dir)
    z = whitening(x)
    pca = np.stack([z[y == c] for c in range(100)])
    with open(os.path.join(args.project_dir, 'results.json')) as file:
        saved = json.load(file)
    models = {tag: load_scorer(torch.load(os.path.join(args.project_dir, F"attn_{tag}.pt"), map_location='cpu')['state'], tag == 'mixed', args.device)
              for tag in ('ref', 'mixed')}
    for index, (scenario, n_classes) in enumerate({'spread': 10, 'clustered': 1}.items()):
        rng = np.random.default_rng(5000 + index)
        for repeat in range(args.repeats):
            order = rng.permutation(classes[80:])
            pool = rng.permutation(np.stack(np.meshgrid(order[:10], np.arange(600), indexing='ij'), -1).reshape(-1, 2))
            h0, calibration, test_nulls = np.split(pool[:4900], [3000, 4000])
            novel = np.stack(np.meshgrid(order[10:10 + n_classes], np.arange(600), indexing='ij'), -1)
            test = np.concatenate([test_nulls, *[rng.permutation(p)[:100 // n_classes] for p in novel]])
            shuffle = rng.permutation(1000)
            test, truth = test[shuffle], np.r_[np.zeros(900), np.ones(100)][shuffle]
            h1 = np.concatenate([calibration, test])
            for tag, model in models.items():
                s = score(model, pca[h0[:, 0], h0[:, 1]], pca[h1[:, 0], h1[:, 1]], args.device)
                own, theirs = evaluate(s[:1000], s[1000:], truth), saved[F"{scenario}|attention_{tag}"][repeat]
                print(F"{scenario} {repeat} {tag}: discoveries {own['n_rej']} (saved {theirs['n_rej']}), AUC {own['auroc']:.5f} (saved {theirs['auroc']:.5f})", flush=True)


# ---------------------------------------------------------------- training on the other Fashion-MNIST classes

def make_episode(data: dict[int, np.ndarray], null: int, novel: int, positives: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    '''H0 and H1 (its nulls, then its positives) with the sparse setting's sizes, from one null and one novel class.'''
    nulls = data[null][rng.permutation(len(data[null]))[:N0 + L + M - positives]]
    return nulls[:N0], np.concatenate([nulls[N0:], data[novel][rng.permutation(len(data[novel]))[:positives]]])


def validation_scores(model: AttentionScorer, data: dict[int, np.ndarray], held_out: tuple[int, int], device: str) -> dict[str, float]:
    rng = np.random.default_rng(1000)
    model.eval()
    rows = []
    for null, novel in (held_out, held_out[::-1]):
        for _ in range(VALIDATION_EPISODES):
            h0, h1 = make_episode(data, null, novel, POSITIVES, rng)
            s = score(model, h0, h1, device) # H1: L calibration nulls, M - POSITIVES test nulls, positives (exchangeable nulls)
            rows.append(evaluate(s[:L], s[L:], np.r_[np.zeros(M - POSITIVES), np.ones(POSITIVES)]))
    model.train()
    return {name: float(np.mean([row[name] for row in rows])) for name in ('power', 'fdp', 'auroc')}


def train_scorer(data: dict[int, np.ndarray], classes: tuple[int, ...], held_out: tuple[int, int] | None, use_mixed: bool, learn_metric: bool,
                 stop: int, seed: int, device: str) -> tuple[AttentionScorer, list[dict[str, Any]]]:
    '''The project's training loop (AdamW, one-cycle schedule over STEPS), stopped after stop steps. Validates CHECKS times.'''
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AttentionScorer(use_mixed, learn_metric).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=STEPS, pct_start=0.1)
    history: list[dict[str, Any]] = []
    total, start = 0.0, time.time()
    for step in range(1, stop + 1):
        null, novel = rng.choice(classes, size=2, replace=False)
        positives = int(rng.integers(10, 201))
        h0, h1 = make_episode(data, int(null), int(novel), positives, rng)
        target = torch.zeros(len(h1), device=device)
        target[len(h1) - positives:] = 1
        loss = F.binary_cross_entropy_with_logits(model(torch.from_numpy(h0).to(device), torch.from_numpy(h1).to(device)), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        total += loss.item()
        if step % (STEPS // CHECKS) == 0:
            row: dict[str, Any] = dict(step=step, loss=total / (STEPS // CHECKS), seconds=time.time() - start)
            if held_out is not None:
                row.update(validation_scores(model, data, held_out, device))
            history.append(row)
            print(F"mixed={use_mixed} learn_metric={learn_metric} held_out={held_out} seed={seed} " + ' '.join(F"{k}={v:.4g}" for k, v in row.items()), flush=True)
            total = 0.0
    return model, history


def other_classes(features_path: str) -> tuple[np.ndarray, np.ndarray]:
    '''The features and labels of the 8 other classes only.'''
    saved = np.load(features_path)
    keep = np.isin(saved['y'], TRAIN_CLASSES)
    return saved['x'][keep], saved['y'][keep]


def select(args: argparse.Namespace) -> None:
    x, y = other_classes(args.features)
    rows: list[dict[str, Any]] = []
    for held_out in FOLDS:
        classes = tuple(c for c in TRAIN_CLASSES if c not in held_out)
        z = Whitening(x[np.isin(y, classes)])(x)
        data = {c: z[y == c] for c in TRAIN_CLASSES}
        for use_mixed in (True, False):
            for learn_metric in (True, False):
                _, history = train_scorer(data, classes, held_out, use_mixed, learn_metric, STEPS, 0, args.device)
                rows += [dict(use_mixed=use_mixed, learn_metric=learn_metric, held_out=F"{held_out[0]}/{held_out[1]}", **row) for row in history]
                pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, 'selection.csv'), index=False, float_format='%.6g')


def selected_settings(output_dir: str) -> dict[bool, tuple[bool, int]]:
    '''For each of use_mixed: the variant (learn_metric) and steps with the highest power, averaged over the 4 folds (ties: AUC).'''
    table = pd.read_csv(os.path.join(output_dir, 'selection.csv'))
    means = table.groupby(['use_mixed', 'learn_metric', 'step'], as_index=False).agg(folds=('held_out', 'nunique'), power=('power', 'mean'), auroc=('auroc', 'mean'))
    assert (means['folds'] == len(FOLDS)).all()
    best = means.sort_values(['power', 'auroc'], ascending=False).groupby('use_mixed').head(1)
    return {bool(row.use_mixed): (bool(row.learn_metric), int(row.step)) for row in best.itertuples()}


def train(args: argparse.Namespace) -> None:
    x, y = other_classes(args.features)
    whitening = Whitening(x)
    z = whitening(x)
    data = {c: z[y == c] for c in TRAIN_CLASSES}
    for use_mixed, (learn_metric, steps) in selected_settings(args.output_dir).items():
        for seed in range(3):
            model, _ = train_scorer(data, TRAIN_CLASSES, None, use_mixed, learn_metric, steps, seed, args.device)
            torch.save({'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'use_mixed': use_mixed, 'learn_metric': learn_metric, 'steps': steps, 'seed': seed},
                       os.path.join(args.output_dir, F"retrained-{'mixed' if use_mixed else 'ref'}-{seed}.pt"))


# ---------------------------------------------------------------- the sparse setting

def score_seeds(args: argparse.Namespace) -> None:
    saved = np.load(args.features)
    table = dict(zip(saved['keys'], saved['x']))
    x, _ = other_classes(args.features)
    whitenings = {'transfer': project_whitening(args.project_dir)[0], 'retrained': Whitening(x)}
    models: dict[str, tuple[AttentionScorer, str]] = {}
    for tag in ('mixed', 'ref'):
        state = torch.load(os.path.join(args.project_dir, F"attn_{tag}.pt"), map_location='cpu')['state']
        models[F"transfer-{tag}"] = load_scorer(state, tag == 'mixed', 'cpu'), 'transfer'
        for seed in range(3):
            path = os.path.join(args.output_dir, F"retrained-{tag}-{seed}.pt")
            if os.path.exists(path):
                name = F"retrained-{tag}" + (F"-seed{seed}" if seed else '')
                models[name] = load_scorer(torch.load(path, map_location='cpu')['state'], tag == 'mixed', 'cpu'), 'retrained'
    directory = os.path.join(args.output_dir, args.phase)
    os.makedirs(directory, exist_ok=True)
    rows, null_rows = [], []
    for seed in args.seeds:
        start = time.time()
        seed_data = load_seed_data(seed, DATA_CONFIG)
        l, m, truth = seed_data.l, seed_data.m, seed_data.truth
        assert (len(seed_data.h0_set), l, m, int(truth.sum())) == (N0, L, M, POSITIVES)
        h0, h1 = [np.stack([table[key] for key in image_keys(images.data.detach())]) for images in (seed_data.h0_set, seed_data.h1_set)]
        scores, null_scores = {}, {}
        permutation = np.random.default_rng(seed).permutation(len(h1))
        for name, (model, whitening) in models.items():
            z0, z1 = whitenings[whitening](h0), whitenings[whitening](h1)
            scores[name] = score(model, z0, z1, 'cpu')
            permuted = score(model, z0, z1[permutation], 'cpu')
            gap = np.abs(permuted - scores[name][permutation]).max()
            assert gap < 1e-2 and (fast_count(scores[name][:l], scores[name][l:]).sum() == count_knockoffs(scores[name], truth, l, m, ALPHA)['total_discoveries'])
            null_scores[name] = score(model, z0, z1[truth == 0], 'cpu')
            result = summarize(name, seed, count_knockoffs(scores[name], truth, l, m, ALPHA), seed_data.positive_size, ALPHA)
            rows.append(dict(result, permutation_gap=gap, distinct=len(np.unique(scores[name]))))
            null_rows.append(dict(seed=seed, method=name, discoveries=int(fast_count(null_scores[name][:l], null_scores[name][l:]).sum())))
        is_test = np.r_[np.zeros(l), np.ones(m)].astype(int)
        pd.DataFrame({'is_test': is_test, 'truth': truth, **scores}).to_csv(os.path.join(directory, F"{seed}-scores.csv"), index=False, float_format='%.10g')
        pd.DataFrame(rows).to_csv(os.path.join(directory, 'results.csv'), index=False, float_format='%.6g')
        pd.DataFrame(null_rows).to_csv(os.path.join(directory, 'all-null.csv'), index=False)
        print(F"Seed {seed} done [{time.time() - start:.0f}s]", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['features', 'reproduce', 'select', 'train', 'score'])
    parser.add_argument('--project-dir', required=True, help='The attention-adadetect project (only read)')
    parser.add_argument('--features', required=True, help='The Fashion-MNIST feature file (npz)')
    parser.add_argument('--cifar-root', default=None, help='CIFAR-100, to check the features')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', default='results/attention-between-images')
    parser.add_argument('--device', default='mps')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--phase', default='dev', choices=['dev', 'final'])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    {'features': extract_features, 'reproduce': reproduce, 'select': select, 'train': train, 'score': score_seeds}[args.step](args)


if __name__ == '__main__':
    main()
