'''
AdaDetect with DINOv2 in place of its CNN: the classifier of H0 (label 0) against H1 (label 1) membership is DINOv2 ViT-S/14 (the CLS
token, as encoder_diagnostic.py computes it) followed by AdaDetect's own fully connected layers (BinaryConvNet.fc, with 384 inputs).
It is trained with AdaDetect's recipe (get_trained_adadetect_model: BCEWithLogitsLoss, Adam with lr 1e-3, 10 epochs, batch size 32,
shuffled H0 + H1, no validation or early stopping), scores H1 with p(1) and runs knockoff counting with perform_knockoffs, as main does.

Variants:
    frozen:   DINOv2 is frozen (eval mode), so only the head trains. Its inputs are the cached CLS features (encoder_diagnostic.py's
              cache), which are exactly what the frozen backbone would compute for each image in every batch.
    finetune: DINOv2 and the head train end to end, all with the same optimizer and learning rate, from the 28x28 images
              (resized to 224x224, 3 channels, normalised, as for the cache). About 30 minutes a seed on a busy M1 Max.
    partial:  The last --trainable-blocks transformer blocks, the final norm and the head train with the recipe (lr 1e-3 for all);
              the earlier blocks are frozen. Their output tokens are computed once per seed, which is exact, as they are frozen
              and have no dropout.
    partial_low_lr: As partial, but the DINOv2 blocks and norm learn at --backbone-lr (default 1e-5, a common fine-tuning rate)
              and the head at the recipe's 1e-3. With the recipe's rate, full fine-tuning collapses to a constant output, which the
              membership training loss alone shows (it stays at the entropy of the H0 / H1 proportions).

Validity: training uses only H0 / H1 membership. There is no validation part, and the one setting outside the recipe (the
backbone learning rate) was chosen from the membership training loss only, so the calibration / test split and the truth labels
go only into knockoff counting (the split) and the evaluation (the labels).

Checks, per seed: the rebuilt H1 has the committed AdaDetect score file's calibration / test split and truth labels, and the
ConvAE hitting time reproduces main's saved scores (so the images are the same). DINOv2 and ConvAE hitting time (50 neighbours) are
scored on the same seed, for the comparison.

Writes, to --output-dir: {seed}-{variant}-scores.csv (main's score file format: score = p(1), is_test, truth; plus the logit),
{seed}-reference-scores.csv (DINOv2 / ConvAE hitting time), results.csv (knockoff counting summary per seed and method),
curves.csv (per epoch: training loss and running training accuracy), fit.csv (accuracy and scores on H0 / H1 after training),
timing.csv and summary.csv (means, and paired wins / losses against canonical AdaDetect and ConvAE hitting time).

Example (sparse setting):
    PYTHONPATH=<dir with timm> python run_dinov2_adadetect.py --seeds 0 1 --max-training-size 3000 --max-test-positives 100 \\
        --convae-dir results/convae-sparse --reference-dir results/fiedler/sparse/k50 \\
        --density-ratio-dir results/density-ratio/sparse --cache-dir <feature cache> --output-dir results/dinov2-adadetect/sparse
'''
import argparse
import copy
import glob
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from density_ratio import check_hitting_time, seed_features
from discovery import common
from discovery.data import DISCOVERY_DATASETS, ConcatDataset, SimpleDataSet
from discovery.graph import graph_scores
from discovery.knockoffs import KnockoffResults, count_knockoffs, perform_knockoffs
from discovery.models import adadetect_head
from discovery.training import get_trained_adadetect_model
from encoder_diagnostic import DINOV2_MEAN, DINOV2_STD, dinov2_vit, load_seed_data, pretrained_feature_table, pretrained_input
from run_graph_scores import summarize

VARIANTS = ('frozen', 'finetune', 'partial', 'partial_low_lr')
DINOV2_CLS_DIM = 384
BATCH_SIZE = 32 # run_experiments.py's default, used by the committed runs
NUM_EPOCHS = 10 # As run_discovery


class FrozenDinoAdaDetect(nn.Module):
    '''AdaDetect's head on frozen DINOv2 CLS features. Called on features, returns (logits, (p(0), p(1))) like BinaryConvNetScoreModel.'''
    def __init__(self) -> None:
        super().__init__()
        self.fc = adadetect_head(DINOV2_CLS_DIM)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc(x)
        p1 = torch.sigmoid(logits)
        return logits, torch.cat((1 - p1, p1), dim=1)


class FineTunedDinoAdaDetect(nn.Module):
    '''DINOv2 (CLS token) and AdaDetect's head, end to end. Called on 28x28 grayscale images in [0, 1].'''
    def __init__(self, vit: nn.Module) -> None:
        super().__init__()
        self.vit = vit
        self.fc = adadetect_head(DINOV2_CLS_DIM)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Resized on the CPU, as for the cache (MPS has no antialiased interpolation)
        tokens = self.vit.forward_features(pretrained_input(x.cpu(), DINOV2_MEAN, DINOV2_STD).to(x.device))
        logits = self.fc(tokens[:, 0])
        p1 = torch.sigmoid(logits)
        return logits, torch.cat((1 - p1, p1), dim=1)


class PartialDinoAdaDetect(nn.Module):
    '''DINOv2's last blocks and final norm, and AdaDetect's head. Called on the tokens the frozen earlier blocks output.'''
    def __init__(self, vit: nn.Module, trainable_blocks: int) -> None:
        super().__init__()
        self.blocks = copy.deepcopy(vit.blocks[-trainable_blocks:])
        self.norm = copy.deepcopy(vit.norm)
        self.fc = adadetect_head(DINOV2_CLS_DIM)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc(self.norm(self.blocks(tokens))[:, 0])
        p1 = torch.sigmoid(logits)
        return logits, torch.cat((1 - p1, p1), dim=1)


def frozen_tokens(vit: nn.Module, images: torch.Tensor, trainable_blocks: int, batch_size: int = 128) -> torch.Tensor:
    '''The tokens DINOv2's frozen blocks (all but the last trainable_blocks) output for 28x28 images, as forward_features computes
    them, on the CPU.'''
    vit = vit.eval().to(common.DEVICE)
    outputs = []
    with torch.no_grad():
        for batch in images.split(batch_size):
            x = vit.patch_embed(pretrained_input(batch, DINOV2_MEAN, DINOV2_STD).to(common.DEVICE))
            x = vit.norm_pre(vit.patch_drop(vit._pos_embed(x)))
            outputs.append(vit.blocks[:-trainable_blocks](x).cpu())
    vit.cpu()
    return torch.cat(outputs)


def check_split(convae_dir: str, seed: int, truth: np.ndarray, l: int, m: int) -> None:
    '''The rebuilt H1 must have the committed AdaDetect score file's calibration / test split and truth labels, sample by sample.'''
    path, = glob.glob(os.path.join(convae_dir, F"2-{seed}-*-adadetect-scores.csv"))
    saved = pd.read_csv(path, index_col=0).sort_index()
    assert len(saved) == l + m and (saved.index.values == np.arange(l + m)).all(), F"{path}: not one row per H1 sample"
    assert (saved['is_test'].values == np.r_[np.zeros(l), np.ones(m)]).all(), F"Seed {seed}: calibration / test split differs from {path}"
    assert (saved['truth'].values == truth).all(), F"Seed {seed}: truth labels differ from {path}"


class AccuracyTracker:
    '''Running training accuracy (logit > 0 against the membership label), per epoch, out of get_trained_adadetect_model's batch_end.'''
    def __init__(self, batches_per_epoch: int) -> None:
        self.batches_per_epoch = batches_per_epoch
        self.batches, self.correct, self.seen = 0, 0, 0
        self.accuracies: list[float] = []
        self.epoch_seconds: list[float] = []
        self.start = time.time()

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.correct += int(((logits > 0).float() == labels).sum())
        self.seen += len(labels)
        self.batches += 1
        if self.batches % self.batches_per_epoch == 0:
            self.accuracies.append(self.correct / self.seen)
            self.epoch_seconds.append(time.time() - self.start)
            self.correct, self.seen, self.start = 0, 0, time.time()


def train_and_score(variant: str, seed: int, model: nn.Module, h0: torch.Tensor, h1: torch.Tensor, h1_truth: SimpleDataSet, l: int, m: int,
                    alpha: float, param_groups: list[dict[str, Any]] | None = None
                    ) -> tuple[KnockoffResults, np.ndarray, AccuracyTracker, list[float], np.ndarray]:
    '''Trains model with AdaDetect's recipe on h0 (0) vs h1 (1), then scores H1 and runs knockoff counting as run_discovery does.
    Returns the knockoff results, the H1 logits, the accuracy tracker, the training losses and the H0 logits.'''
    h1_set = SimpleDataSet(h1, torch.ones(len(h1), dtype=torch.long))
    loader = DataLoader(ConcatDataset(SimpleDataSet(h0, torch.zeros(len(h0), dtype=torch.long)), h1_set), batch_size=BATCH_SIZE, shuffle=True)
    tracker = AccuracyTracker(len(loader))
    model, _, _, (train_losses, _) = get_trained_adadetect_model(loader, num_epochs=NUM_EPOCHS, model=model, batch_end=tracker,
                                                                 param_groups=param_groups)
    results = perform_knockoffs(model, h1_set, h1_truth, l, m, alpha)
    with torch.no_grad():
        model.eval()
        logits = {name: torch.cat([model(batch.to(common.DEVICE))[0].cpu() for batch in x.split(common.get_scoring_batch_size())]).numpy()[:, 0]
                  for name, x in (('h0', h0), ('h1', h1))}
    return results, logits['h1'], tracker, train_losses, logits['h0']


def summary(results: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    '''Per method: mean TD%, seeds with discoveries, mean FDR (realised FDP, 0 without discoveries), mean AUC and partial AUC (test
    samples), and per-seed TD wins / ties / losses and partial AUC wins / losses against canonical AdaDetect and ConvAE hitting time.'''
    baselines = {'adadetect': results[results['method'] == 'AdaDetect'].set_index('seed'),
                 'convae_ht': results[results['method'] == 'ConvAE hitting time'].set_index('seed')}
    rows = []
    for method in order:
        group = results[results['method'] == method].set_index('seed')
        if group.empty:
            continue
        row = dict(method=method, seeds=len(group), mean_td=group['tdr'].mean(), seeds_with_discoveries=int((group['discoveries'] > 0).sum()),
                   mean_fdr=group['fdr'].mean() / 100, auc=group['auc'].mean(), partial_auc_fdr=group['partial_auc_fdr'].mean())
        for name, baseline in baselines.items():
            td = group['tdr'] - baseline.loc[group.index, 'tdr']
            pauc = group['partial_auc_fdr'] - baseline.loc[group.index, 'partial_auc_fdr']
            row[F"td_vs_{name}"] = F"{(td > 0).sum()}/{(td == 0).sum()}/{(td < 0).sum()}"
            row[F"pauc_vs_{name}"] = F"{(pauc > 0).sum()}/{(pauc < 0).sum()}"
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS))
    parser.add_argument('--null-class', type=int, default=0)
    parser.add_argument('--positive-class', type=int, default=6)
    parser.add_argument('--max-training-size', type=int, default=None)
    parser.add_argument('--max-test-size', type=int, default=None)
    parser.add_argument('--max-test-positives', type=int, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of the hitting time graphs (default: 50, as main)')
    parser.add_argument('--convae-dir', required=True, help="Main's runs (checkpoints 2-{seed}-*.pt and AdaDetect score files)")
    parser.add_argument('--reference-dir', required=True, help="Main's graph scores and graph-results.csv of the same runs")
    parser.add_argument('--density-ratio-dir', default=None, help="density_ratio.py's results of the same setting (DINOv2 logistic)")
    parser.add_argument('--trainable-blocks', type=int, default=4, help='DINOv2 blocks that train in the partial variants (default: 4)')
    parser.add_argument('--backbone-lr', type=float, default=1e-5, help="partial_low_lr's learning rate of the DINOv2 blocks (default: 1e-5)")
    parser.add_argument('--cache-dir', required=True, help='Where the DINOv2 features are cached (dinov2-features.npz)')
    parser.add_argument('--device', default='mps', choices=['cpu', 'mps', 'cuda'], help='Where the classifiers train and score')
    parser.add_argument('--threads', type=int, default=3, help='CPU threads for torch')
    parser.add_argument('--data-root', default='./data')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    common.DATA_ROOT = os.path.abspath(args.data_root)
    common.SCORING_PIXELS = 256 * 28 * 28 # Score 256 images at once: 4096 at 224x224 inside the ViT would not fit in memory
    os.makedirs(args.output_dir, exist_ok=True)
    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)
    table = pretrained_feature_table('dinov2', args.dataset, (args.null_class, args.positive_class), os.path.join(args.cache_dir, 'dinov2-features.npz'))
    device = torch.device(args.device)
    pretrained_vit: nn.Module | None = None
    if set(args.variants) - {'frozen'}:
        common.DEVICE = device
        pretrained_vit = dinov2_vit().cpu()

    results: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []
    for seed in args.seeds:
        data = load_seed_data(seed, data_config)
        check_split(args.convae_dir, seed, data.truth, data.l, data.m)
        images = {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()} # The H0/H1 copies carry a graph
        print(F"Seed {seed}: H0 {len(images['h0'])}, H1 {len(images['h1'])} ({int(data.truth.sum())} positives; l={data.l}, m={data.m})", flush=True)
        features = seed_features(['convae', 'dinov2'], args.convae_dir, seed, images, table)
        h1_truth = SimpleDataSet(images['h1'], torch.from_numpy(data.truth))
        is_test = np.r_[np.zeros(data.l), np.ones(data.m)].astype(int)

        def record(method: str, knockoffs: KnockoffResults) -> dict[str, Any]:
            results.append(summarize(method, seed, knockoffs, data.positive_size, args.alpha))
            row = results[-1]
            print(F"  {method:<34} TD% {row['tdr']:5.1f}, discoveries {row['discoveries']:3d}, FDP {row['fdr'] / 100:.3f}, AUC {row['auc']:.3f}, "
                  F"partial AUC {row['partial_auc_fdr']:.3f}", flush=True)
            return row

        reference_scores = {'is_test': is_test, 'truth': data.truth}
        for name, feature in (('ConvAE hitting time', 'convae'), ('DINOv2 hitting time', 'dinov2')):
            scores = graph_scores(features[feature]['h0'], features[feature]['h1'], 'hitting_time', args.n_neighbors)
            if feature == 'convae':
                check_hitting_time(args.reference_dir, seed, scores)
            reference_scores[name] = scores
            record(name, count_knockoffs(scores, data.truth, data.l, data.m, args.alpha))
        pd.DataFrame(reference_scores).to_csv(os.path.join(args.output_dir, F"{seed}-reference-scores.csv"), index=False, float_format='%.7g')

        common.DEVICE = device
        tokens: dict[str, torch.Tensor] | None = None # The partial variants' frozen-block tokens, computed once per seed
        for variant in args.variants:
            start = time.time()
            torch.manual_seed(seed) # The head's initialisation and the batch order
            model: nn.Module
            param_groups: list[dict[str, Any]] | None = None
            if variant == 'frozen':
                model = FrozenDinoAdaDetect().to(device)
                h0, h1 = torch.from_numpy(features['dinov2']['h0']), torch.from_numpy(features['dinov2']['h1'])
            elif variant == 'finetune':
                assert pretrained_vit is not None
                model = FineTunedDinoAdaDetect(copy.deepcopy(pretrained_vit)).to(device)
                h0, h1 = images['h0'], images['h1']
            else:
                assert pretrained_vit is not None
                if tokens is None:
                    tokens = {name: frozen_tokens(pretrained_vit, x, args.trainable_blocks) for name, x in images.items()}
                partial = PartialDinoAdaDetect(pretrained_vit, args.trainable_blocks).to(device)
                with torch.no_grad(): # Before training, the model's CLS token must be the cached DINOv2 feature
                    initial = partial.norm(partial.blocks(tokens['h1'][:64].to(device)))[:, 0].cpu().numpy()
                assert np.allclose(initial, features['dinov2']['h1'][:64], atol=1e-4), 'Frozen tokens do not reproduce the cached features'
                model, h0, h1 = partial, tokens['h0'], tokens['h1']
                if variant == 'partial_low_lr':
                    param_groups = [dict(params=[*partial.blocks.parameters(), *partial.norm.parameters()], lr=args.backbone_lr),
                                    dict(params=list(partial.fc.parameters()))]
            knockoffs, h1_logits, tracker, losses, h0_logits = train_and_score(variant, seed, model, h0, h1, h1_truth, data.l, data.m, args.alpha,
                                                                               param_groups)
            seconds = time.time() - start
            method = F"DINOv2 AdaDetect ({variant})"
            record(method, knockoffs)
            scores_df = knockoffs['scores_df'].assign(logit=h1_logits[knockoffs['scores_df'].index])
            scores_df.to_csv(os.path.join(args.output_dir, F"{seed}-{variant}-scores.csv"), encoding='utf-8')
            # The logits rank H1 like p(1), without the ties of p(1) rounding to 1 (or 0) in float32: a diagnostic only
            record(F"{method} logit", count_knockoffs(h1_logits, data.truth, data.l, data.m, args.alpha))
            curves += [dict(seed=seed, variant=variant, epoch=epoch, train_loss=loss, running_train_accuracy=accuracy, seconds=epoch_seconds)
                       for epoch, (loss, accuracy, epoch_seconds) in enumerate(zip(losses, tracker.accuracies, tracker.epoch_seconds))]
            h1_p1 = scores_df.sort_index()['score'].values
            fits.append(dict(seed=seed, variant=variant, final_train_loss=losses[-1],
                             h0_accuracy=float((h0_logits <= 0).mean()), h1_accuracy=float((h1_logits > 0).mean()),
                             membership_accuracy=float(((h0_logits <= 0).sum() + (h1_logits > 0).sum()) / (len(h0_logits) + len(h1_logits))),
                             h0_mean_p1=float((1 / (1 + np.exp(-h0_logits))).mean()), h1_mean_p1=float(h1_p1.mean()),
                             h1_calibration_mean_p1=float(h1_p1[:data.l].mean()), h1_test_null_mean_p1=float(h1_p1[data.l:][data.truth[data.l:] == 0].mean()),
                             h1_test_positive_mean_p1=float(h1_p1[data.l:][data.truth[data.l:] == 1].mean()),
                             h1_distinct_p1=int(len(np.unique(h1_p1))), h1_p1_equal_1=int((h1_p1 == 1).sum())))
            timing.append(dict(seed=seed, variant=variant, seconds=seconds))
            print(F"    [{seconds:.0f}s; final loss {losses[-1]:.4f}, running train accuracy by epoch "
                  F"{' '.join(F'{a:.3f}' for a in tracker.accuracies)}; membership accuracy {fits[-1]['membership_accuracy']:.3f}]", flush=True)
            del model
            if device.type == 'mps':
                torch.mps.empty_cache()
        common.DEVICE = torch.device('cpu')

        for name, rows in (('results', results), ('curves', curves), ('fit', fits), ('timing', timing)):
            pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, F"{name}.csv"), index=False)

    all_results = pd.DataFrame(results)
    reference = pd.read_csv(os.path.join(args.reference_dir, 'graph-results.csv'))
    all_results = pd.concat((all_results, reference[(reference['method'] == 'AdaDetect') & reference['seed'].isin(args.seeds)]))
    if args.density_ratio_dir is not None:
        density = pd.read_csv(os.path.join(args.density_ratio_dir, 'results.csv'))
        density = density[(density['method'] == 'dinov2-logistic-in_sample') & density['seed'].isin(args.seeds)]
        all_results = pd.concat((all_results, density.assign(method='DINOv2 logistic in-sample')[reference.columns]))
    order = (['AdaDetect'] + [F"DINOv2 AdaDetect ({variant}){suffix}" for variant in VARIANTS for suffix in ('', ' logit')]
             + ['DINOv2 logistic in-sample', 'ConvAE hitting time', 'DINOv2 hitting time'])
    summary_table = summary(all_results, order)
    summary_table.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False, float_format='%.4g')
    print(summary_table.to_string(index=False, float_format=lambda value: F"{value:.3f}"))


if __name__ == '__main__':
    main()
