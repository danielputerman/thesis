'''
Encoder separability diagnostic (offline: it uses the truth labels, and none of its numbers go to knockoff counting).

For each encoder, it measures how well positives (Shirts) and nulls (T-shirts) can be told apart in the encoder's features when the
labels are known, with cross-validated classifiers. That is an upper limit for the unsupervised scores on those features. Next to it,
it runs the real unsupervised scores on the same features (hitting time and kNN, 50 neighbours, H0 as the known nulls) through
knockoff counting, so the encoders can be ranked and the loss split between the encoder and the scoring step.

Evaluation sets, per seed:
    h1:       the seed's H1 (calibration nulls + test samples), as VAE Detect scores it. The trained encoders saw it, unlabelled.
    balanced: 1000 T-shirts and 1000 Shirts from the Fashion-MNIST training split that no trained encoder saw: T-shirts outside the
              seed's 3000 training nulls and outside the 1000 nulls kept for the supervised benchmark, and the first 1000 Shirts.

Pretrained features (DINOv2, CLIP) need timm and open_clip, which are not project dependencies: put them on PYTHONPATH.

Example (sparse setting):
    PYTHONPATH=<dir with timm and open_clip> python encoder_diagnostic.py --seeds 0 1 2 --max-training-size 3000 \\
        --max-test-positives 100 --convae-dir results/convae-sparse --output-dir results/encoder-diagnostic
'''
import argparse
import glob
import hashlib
import os
import random
import time
from typing import Any, Callable, NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from discovery import common
from discovery.data import DISCOVERY_DATASETS, SimpleDataSet, get_datasets_for_discovery, get_image_torch_transform, get_synthetic_h0_h1
from discovery.graph import graph_scores
from discovery.knockoffs import count_knockoffs
from discovery.models import ConvAE
from discovery.training import autoencoder_loss, train_VAE
from run_graph_scores import summarize

Features = dict[str, np.ndarray] # 'h0', 'h1', 'balanced' -> features, one row per sample
LOW_FPRS = (0.01, 0.05)


def image_keys(images: torch.Tensor) -> list[str]:
    '''A key per image (its pixels as bytes), to find the same image in another tensor.'''
    pixels = (images.reshape(len(images), -1) * 255).round().to(torch.uint8).numpy()
    return [hashlib.sha1(row.tobytes()).hexdigest() for row in pixels]


def get_balanced_set(dataset_name: str, null_class: int, positive_class: int, excluded: torch.Tensor, size: int
                     ) -> tuple[torch.Tensor, np.ndarray]:
    '''size nulls not in excluded, and the first size positives, from the training split (in dataset order). Returns images, labels.'''
    full = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=False, transform=get_image_torch_transform(None), train=True)
    excluded_keys = set(image_keys(excluded))
    null_index = (full.targets == null_class).nonzero().reshape(-1)
    nulls = torch.stack([full[int(i)][0] for i in null_index])
    nulls = nulls[[key not in excluded_keys for key in image_keys(nulls)]][:size]
    positive_index = (full.targets == positive_class).nonzero().reshape(-1)[:size]
    positives = torch.stack([full[int(i)][0] for i in positive_index])
    assert len(nulls) == size and len(positives) == size, 'Not enough unused samples for the balanced set'
    return torch.cat((nulls, positives)), np.r_[np.zeros(size), np.ones(size)]


def encode(model: Callable[[torch.Tensor], torch.Tensor], images: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    '''Features of images, in batches, without gradients.'''
    with torch.no_grad():
        return torch.cat([model(batch).cpu() for batch in images.split(batch_size)]).numpy()


def convae_features(model: nn.Module, images: dict[str, torch.Tensor]) -> Features:
    '''ConvAE codes (the encoder output), each set in one forward pass, on the CPU - the same floats as the pipeline's.'''
    model.eval()
    with torch.no_grad():
        return {name: model.encoder(x.view(-1, 1, 28, 28)).numpy() for name, x in images.items()}


def mixture_encoder(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    '''The mixture VAE's encoder (as the ConvAE's, with a mean and a log-variance head), from its checkpoint.'''
    encoder = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 7 * 7, 64))
    encoder.load_state_dict({key[len('encoder.'):]: value for key, value in state_dict.items() if key.startswith('encoder.')})
    return encoder.eval()


DINOV2_MEAN, DINOV2_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def dinov2_vit() -> nn.Module:
    '''The pretrained DINOv2 ViT-S/14 (timm), for 224x224 images, without a classification head, in eval mode, on common.DEVICE.'''
    import timm
    return timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, img_size=224, num_classes=0).eval().to(common.DEVICE)


def pretrained_input(batch: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    '''Grayscale images (n, 1, h, w) in [0, 1] -> a pretrained encoder's input: 224x224 (antialiased), 3 channels, normalised.'''
    batch = nn.functional.interpolate(batch, size=224, mode='bilinear', antialias=True, align_corners=False).repeat(1, 3, 1, 1)
    return (batch - torch.tensor(mean, device=batch.device).view(1, 3, 1, 1)) / torch.tensor(std, device=batch.device).view(1, 3, 1, 1)


def pretrained_model(name: str) -> tuple[Callable[[torch.Tensor], torch.Tensor], tuple[float, ...], tuple[float, ...]]:
    '''A pretrained image encoder (images 224x224x3 in, features out), with its normalisation mean and std.'''
    if name in ('dinov2_cls', 'dinov2_patch_mean'):
        vit = dinov2_vit()
        prefix = vit.num_prefix_tokens
        def dinov2(x: torch.Tensor) -> torch.Tensor:
            tokens = vit.forward_features(x)
            return torch.cat((tokens[:, 0], tokens[:, prefix:].mean(1)), dim=1) # CLS token, then the mean patch token
        return dinov2, DINOV2_MEAN, DINOV2_STD
    if name == 'clip':
        import open_clip
        clip, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        clip = clip.eval().to(common.DEVICE)
        return clip.encode_image, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    raise ValueError(name)


def pretrained_feature_table(name: str, dataset_name: str, classes: tuple[int, int], cache_path: str) -> dict[str, np.ndarray]:
    '''Features of every image of the two classes (both splits), by image key, computed once and cached.'''
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return dict(zip(cached['keys'], cached['features']))
    images = []
    for train in (True, False):
        full = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=False, transform=get_image_torch_transform(None), train=train)
        index = torch.isin(full.targets, torch.tensor(classes)).nonzero().reshape(-1)
        images.append(torch.stack([full[int(i)][0] for i in index]))
    all_images = torch.cat(images)
    model, mean, std = pretrained_model('dinov2_cls' if name.startswith('dinov2') else name)
    features = encode(lambda batch: model(pretrained_input(batch, mean, std).to(common.DEVICE)).float(), all_images)
    keys = np.array(image_keys(all_images))
    np.savez(cache_path, keys=keys, features=features)
    return dict(zip(keys, features))


def lookup(table: dict[str, np.ndarray], images: dict[str, torch.Tensor], columns: slice) -> Features:
    return {name: np.stack([table[key] for key in image_keys(x)])[:, columns] for name, x in images.items()}


def tpr_at(truth: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    '''The highest true positive rate with a false positive rate of at most max_fpr.'''
    fpr, tpr, _ = roc_curve(truth, scores)
    return float(tpr[fpr <= max_fpr].max())


def labelled_metrics(features: np.ndarray, truth: np.ndarray, is_test: np.ndarray | None) -> list[dict[str, Any]]:
    '''Cross-validated (5 folds, the same for every encoder) AUC and TPR at low FPR of three classifiers that know the labels.'''
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    classifiers = {
        'logistic': make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 2, 7), cv=StratifiedKFold(5, shuffle=True, random_state=1),
                                                                         scoring='roc_auc', max_iter=5000)),
        'knn25': make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
        'knn25_cosine': KNeighborsClassifier(25, metric='cosine', algorithm='brute')}
    rows = []
    for name, classifier in classifiers.items():
        scores = cross_val_predict(classifier, features, truth, cv=folds, method='predict_proba', n_jobs=5)[:, 1]
        subsets = {'all': np.ones(len(truth), dtype=bool)} if is_test is None else {'all': np.ones(len(truth), dtype=bool), 'test': is_test == 1}
        for subset, mask in subsets.items():
            rows.append(dict(classifier=name, subset=subset, auc=roc_auc_score(truth[mask], scores[mask]),
                             **{F"tpr_at_{fpr:g}": tpr_at(truth[mask], scores[mask], fpr) for fpr in LOW_FPRS}))
    return rows


def unsupervised_rows(features: Features, truth: np.ndarray, l: int, m: int, positive_size: int, seed: int, alpha: float,
                      n_neighbors: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    '''Hitting time and kNN scores on the features (H0 as known nulls), through knockoff counting. Returns rows and the scores.'''
    h0, h1 = features['h0'], features['h1']
    scores = {'hitting_time': graph_scores(h0, h1, 'hitting_time', n_neighbors),
              'knn': KNeighborsClassifier(n_neighbors).fit(np.vstack((h0, h1)), np.r_[np.zeros(len(h0)), np.ones(len(h1))]).predict_proba(h1)[:, 1]}
    return [summarize(score, seed, count_knockoffs(values, truth, l, m, alpha), positive_size, alpha) for score, values in scores.items()], scores


class SeedData(NamedTuple):
    '''One seed's data, as run_discovery builds it: H0, and H1 (l calibration nulls, then m test samples) with its truth labels.'''
    training_set: SimpleDataSet
    benchmark_set: SimpleDataSet
    h0_set: SimpleDataSet
    h1_set: SimpleDataSet # l calibration nulls, then m test samples, all labelled 1
    truth: np.ndarray # The true labels of h1_set (for evaluation only)
    l: int
    m: int
    positive_size: int


def load_seed_data(seed: int, data_config: dict[str, Any]) -> SeedData:
    '''A seed's data and H0/H1 split, with the same seeding and data calls as run_discovery, so they are the same as in its runs.'''
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    training_set, test_set, benchmark_set, _, _, _, positive_size = get_datasets_for_discovery(2, **data_config)
    h0_set, h1_set, h1_set_with_true_targets, k, _, _ = get_synthetic_h0_h1(training_set, test_set, None, None)
    return SeedData(training_set, benchmark_set, h0_set, h1_set, h1_set_with_true_targets.targets.numpy(), len(training_set) - k,
                    len(test_set), positive_size)


def convae_from_checkpoint(convae_dir: str, seed: int) -> ConvAE:
    '''The seed's trained ConvAE, from its run's checkpoint (2-{seed}-*.pt).'''
    checkpoint_path, = glob.glob(os.path.join(convae_dir, F"2-{seed}-*.pt"))
    state_dict = torch.load(checkpoint_path, weights_only=False)['vae_detect_model_state_dict']
    model = ConvAE(latent_dim=state_dict['encoder.5.weight'].shape[0])
    model.load_state_dict(state_dict)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS))
    parser.add_argument('--null-class', type=int, default=0)
    parser.add_argument('--positive-class', type=int, default=6)
    parser.add_argument('--max-training-size', type=int, default=None)
    parser.add_argument('--max-test-size', type=int, default=None)
    parser.add_argument('--max-test-positives', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n-neighbors', type=int, default=50)
    parser.add_argument('--balanced-size', type=int, default=1000, help='Nulls and positives each, in the balanced evaluation set')
    parser.add_argument('--convae-dir', required=True, help='Results directory of the ConvAE runs (checkpoints 2-{seed}-*.pt)')
    parser.add_argument('--mixture-checkpoints', nargs='*', default=[], metavar='SEED=PATH', help="Mixture VAE checkpoints, e.g. 0=path/0-mixture-vae.pt")
    parser.add_argument('--encoders', nargs='+', default=['pixels', 'convae_h0h1', 'convae_h0', 'mixture_vae', 'dinov2_cls', 'dinov2_patch_mean', 'clip'])
    parser.add_argument('--feature-device', default='mps', choices=['cpu', 'mps', 'cuda'], help='Device for the pretrained encoders')
    parser.add_argument('--cache-dir', required=True, help='Where to cache the pretrained features')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    mixture_paths = dict(item.split('=', 1) for item in args.mixture_checkpoints)
    tables: dict[str, dict[str, np.ndarray]] = {}
    labelled, unsupervised, timing = [], [], []

    for seed in args.seeds:
        seed_data = load_seed_data(seed, data_config)
        training_set, benchmark_set, h0_set, h1_set = seed_data.training_set, seed_data.benchmark_set, seed_data.h0_set, seed_data.h1_set
        truth, l, m, positive_size = seed_data.truth, seed_data.l, seed_data.m, seed_data.positive_size
        is_test = np.r_[np.zeros(l), np.ones(m)]
        benchmark_nulls = benchmark_set.data[benchmark_set.targets == 0]
        balanced_images, balanced_truth = get_balanced_set(args.dataset, args.null_class, args.positive_class,
                                                           torch.cat((training_set.data, benchmark_nulls)), args.balanced_size)
        images = {'h0': h0_set.data.detach(), 'h1': h1_set.data.detach(), 'balanced': balanced_images} # The H0/H1 copies carry a graph
        print(F"Seed {seed}: H0 {len(h0_set)}, H1 {len(h1_set)} ({int(truth.sum())} positives; l={l}, m={m}), balanced {len(balanced_images)}", flush=True)

        for encoder_name in args.encoders:
            start = time.time()
            features: Features
            if encoder_name == 'pixels':
                features = {name: x.reshape(len(x), -1).numpy() for name, x in images.items()}
            elif encoder_name == 'convae_h0h1':
                features = convae_features(convae_from_checkpoint(args.convae_dir, seed), images)
            elif encoder_name == 'convae_h0':
                torch.manual_seed(seed) # As run_convae_members.py --train-on h0 (model seed offset 0)
                model = ConvAE(32)
                model, _, _ = train_VAE(model, DataLoader(h0_set, batch_size=32, shuffle=True), autoencoder_loss)
                features = convae_features(model, images)
            elif encoder_name == 'mixture_vae':
                if str(seed) not in mixture_paths:
                    continue
                encoder = mixture_encoder(torch.load(mixture_paths[str(seed)], weights_only=False, map_location='cpu'))
                with torch.no_grad():
                    features = {name: encoder(x.view(-1, 1, 28, 28))[:, :32].numpy() for name, x in images.items()} # The posterior means
            else: # Pretrained: dinov2_cls, dinov2_patch_mean (one cached table, CLS then mean patch token), clip
                table_name = 'dinov2' if encoder_name.startswith('dinov2') else encoder_name
                if table_name not in tables:
                    common.DEVICE = torch.device(args.feature_device)
                    tables[table_name] = pretrained_feature_table(table_name, args.dataset, (args.null_class, args.positive_class),
                                                                  os.path.join(args.cache_dir, F"{table_name}-features.npz"))
                    common.DEVICE = torch.device('cpu')
                width = next(iter(tables[table_name].values())).shape[0]
                columns = slice(0, width // 2) if encoder_name == 'dinov2_cls' else slice(width // 2, width) if encoder_name == 'dinov2_patch_mean' else slice(None)
                features = lookup(tables[table_name], images, columns)
            features = {name: values.astype(np.float32) for name, values in features.items()}

            rows, scores = unsupervised_rows(features, truth, l, m, positive_size, seed, args.alpha, args.n_neighbors)
            # For pretrained / high-dimensional features, also on L2-normalised features (Euclidean distance then ranks as cosine)
            if encoder_name not in ('convae_h0h1', 'convae_h0', 'mixture_vae'):
                normalised = {name: values / np.linalg.norm(values, axis=1, keepdims=True) for name, values in features.items()}
                cosine_rows, _ = unsupervised_rows(normalised, truth, l, m, positive_size, seed, args.alpha, args.n_neighbors)
                rows += [dict(row, method=F"{row['method']}_cosine") for row in cosine_rows]
            unsupervised += [dict(row, encoder=encoder_name, dim=features['h1'].shape[1]) for row in rows]
            for score, values in scores.items():
                pd.DataFrame({'score': values, 'is_test': is_test.astype(int), 'truth': truth}).to_csv(
                    os.path.join(args.output_dir, F"{seed}-{encoder_name}-{score.replace('_', '-')}-scores.csv"))

            for set_name, set_features, set_truth, set_is_test in (('h1', features['h1'], truth, is_test), ('balanced', features['balanced'], balanced_truth, None)):
                labelled += [dict(row, seed=seed, encoder=encoder_name, eval_set=set_name) for row in labelled_metrics(set_features, set_truth, set_is_test)]
            timing.append(dict(seed=seed, encoder=encoder_name, seconds=time.time() - start))
            hitting = next(row for row in rows if row['method'] == 'hitting_time')
            best = max((row for row in labelled if row['seed'] == seed and row['encoder'] == encoder_name and row['subset'] == 'all'), key=lambda row: row['auc'])
            print(F"  {encoder_name:<18} dim {features['h1'].shape[1]:>4}: labelled AUC {best['auc']:.3f} ({best['classifier']}, {best['eval_set']}), "
                  F"hitting time TD% {hitting['tdr']:.1f}, AUC {hitting['auc']:.3f}, partial AUC {hitting['partial_auc_fdr']:.3f} [{time.time() - start:.0f}s]", flush=True)

            pd.DataFrame(labelled).to_csv(os.path.join(args.output_dir, 'labelled.csv'), index=False)
            pd.DataFrame(unsupervised).to_csv(os.path.join(args.output_dir, 'unsupervised.csv'), index=False)
            pd.DataFrame(timing).to_csv(os.path.join(args.output_dir, 'timing.csv'), index=False)


if __name__ == '__main__':
    main()
