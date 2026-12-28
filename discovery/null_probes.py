'''
Null probes: extra known nulls placed inside H1, to find null variation that the latent model wrongly scores as novel, and remove it.

The probes (A) are nulls that no other set uses. They join H1 next to the calibration nulls (B) and the test samples, and the
ConvAE is trained on H0 + H1 as usual, so A, B and test are all unlabelled H1 members in training and in the graph. A is split
into A1, which finds the failures (probes with high scores) and fits a correction, and A2, which is held out and only chooses
the correction's settings: the AUC of (B + test) against A2. B and test are never told apart, so they stay exchangeable and knockoff
counting stays valid. The only identities used are H0, A1 and A2.

Corrections:
- projection: the code-space directions where failing A1 probes differ from their nearest H0 codes (top singular vectors of
  probe code - mean of its nearest H0 codes) are projected out of every code, and the codes are rescored. Can be repeated.
- pull-back: the ConvAE is fine-tuned with an extra loss that pulls the failing A1 probes' codes toward their nearest H0 codes.
'''
import copy
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from torch.utils.data import DataLoader

from . import common
from .data import SimpleDataSet, get_datasets_for_discovery, get_synthetic_h0_h1
from .graph import graph_scores
from .models import ConvAE
from .training import autoencoder_loss
from .vae import get_VAE_codes_for_samples

ProbeScore = Literal['hitting_time', 'knn']
PROBE_SCORES: tuple[ProbeScore, ...] = ('hitting_time', 'knn')


@dataclass
class ProbeData:
    '''The sets of one seed. h1_set holds the probes (A1, then A2), then the calibration nulls (B), then the test samples.'''
    h0_set: SimpleDataSet
    h1_set: SimpleDataSet # All labelled 1 (H1), as in training
    probe_images: torch.Tensor # A1 then A2
    n_a1: int
    n_a2: int
    l: int # Calibration nulls (B)
    m: int # Test samples
    truth: np.ndarray # True labels of B + test, in order. Evaluation only
    positive_size: int
    overlap: dict[str, int] # Probe images also found in another set (by exact pixel match), per set

    @property
    def a1(self) -> slice:
        return slice(0, self.n_a1)

    @property
    def a2(self) -> slice:
        return slice(self.n_a1, self.n_a1 + self.n_a2)

    @property
    def pool(self) -> slice:
        '''B + test, as one unlabelled pool (B is never told apart from test before counting).'''
        return slice(self.n_a1 + self.n_a2, None)


def image_hashes(images: torch.Tensor) -> list[str]:
    return [hashlib.sha1(image.detach().numpy().tobytes()).hexdigest() for image in images]


def get_probe_data(seed: int, data_config: dict[str, Any], n_a1: int, n_a2: int) -> ProbeData:
    '''
    Builds H0, B and test exactly as run_discovery does for this seed, and takes the probes from the null training samples that
    the setting leaves unused (the ones after max_training_size, before the supervised benchmark's nulls).

    The loaders draw the same permutations whatever max_training_size is (it only truncates afterwards), so loading without it
    gives the same samples in the same order, plus the unused ones. This is checked by loading both ways.
    '''
    max_training_size = data_config['max_training_size']
    full_config: dict[str, Any] = dict(data_config, max_training_size=None)
    torch.manual_seed(seed)
    np.random.seed(seed)
    full_training_set, full_test_set, benchmark_set, _, _, _, _ = get_datasets_for_discovery(2, **full_config)
    torch.manual_seed(seed)
    np.random.seed(seed)
    training_set, test_set, _, _, _, _, positive_size = get_datasets_for_discovery(2, **data_config)
    assert torch.equal(full_training_set.data[:max_training_size], training_set.data), "Unused nulls are not after the setting's nulls"
    assert torch.equal(full_test_set.data, test_set.data) and torch.equal(full_test_set.targets, test_set.targets)

    probe_images = full_training_set.data[max_training_size:max_training_size + n_a1 + n_a2].clone()
    assert len(probe_images) == n_a1 + n_a2, F"Only {len(probe_images)} unused nulls"
    h0_set, h1_set, h1_set_with_true_targets, k, _, _ = get_synthetic_h0_h1(training_set, test_set, None, None)

    probe_hashes = image_hashes(probe_images)
    other_sets = dict(h0=h0_set.data, calibration=h1_set.data[:len(training_set) - k], test=h1_set.data[len(training_set) - k:],
                      supervised_benchmark=benchmark_set.data)
    overlap = {name: len(set(probe_hashes) & set(image_hashes(images))) for name, images in other_sets.items()}
    overlap['within_probes'] = len(probe_hashes) - len(set(probe_hashes))

    model_h1_data = torch.cat((probe_images, h1_set.data.detach()))
    model_h1_set = SimpleDataSet(model_h1_data, torch.ones(len(model_h1_data), dtype=h1_set.targets.dtype))
    return ProbeData(h0_set=SimpleDataSet(h0_set.data.detach(), h0_set.targets), h1_set=model_h1_set, probe_images=probe_images,
                     n_a1=n_a1, n_a2=n_a2, l=len(training_set) - k, m=len(test_set), truth=h1_set_with_true_targets.targets.numpy(),
                     positive_size=positive_size, overlap=overlap)


def encode(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    '''Codes of the images, in order.'''
    return get_VAE_codes_for_samples(model, DataLoader(SimpleDataSet(images, torch.zeros(len(images))), batch_size=len(images)))['mu'].numpy()


def score_h1(h0_codes: np.ndarray, h1_codes: np.ndarray, score: ProbeScore, n_neighbors: int) -> np.ndarray:
    '''
    Scores of all the H1 codes at once (as in run_discovery): hitting time over one kNN graph of H0 + H1, or P(H1|z) out of a kNN
    classifier fitted on H0 (0) vs H1 (1) codes.
    '''
    if score == 'hitting_time':
        return graph_scores(h0_codes, h1_codes, 'hitting_time', n_neighbors)
    knn = KNeighborsClassifier(n_neighbors=n_neighbors).fit(np.vstack((h0_codes, h1_codes)), np.r_[np.zeros(len(h0_codes)), np.ones(len(h1_codes))])
    return knn.predict_proba(h1_codes)[:, 1]


def proxy_auc(h1_scores: np.ndarray, data: ProbeData) -> float:
    '''
    Label-free setting choice: the AUC of the (B + test) pool against the held-out probes A2. A2 and the pool's nulls are
    exchangeable, so this is 0.5 + (pool positive share) * (positive vs null AUC - 0.5) in expectation.
    '''
    a2, pool = h1_scores[data.a2], h1_scores[data.pool]
    return float(roc_auc_score(np.r_[np.zeros(len(a2)), np.ones(len(pool))], np.r_[a2, pool]))


def failing(scores: np.ndarray, quantile: float) -> np.ndarray:
    '''The failure rule: the probes in the top `quantile` of the scores (all tied scores at the cut are included).'''
    return scores >= np.quantile(scores, 1 - quantile)


def failure_directions(h0_codes: np.ndarray, probe_codes: np.ndarray, n_reference: int, rank: int) -> np.ndarray:
    '''
    The top `rank` directions (orthonormal rows) in which the probes differ from their n_reference nearest H0 codes: the right
    singular vectors of the (uncentered) differences, so a shared shift is a direction too.
    '''
    neighbours = NearestNeighbors(n_neighbors=n_reference).fit(h0_codes).kneighbors(probe_codes, return_distance=False)
    differences = probe_codes - h0_codes[neighbours].mean(axis=1)
    _, _, right_vectors = np.linalg.svd(differences, full_matrices=False)
    return right_vectors[:rank]


def project_out(codes: np.ndarray, directions: np.ndarray) -> np.ndarray:
    return codes - (codes @ directions.T) @ directions


def projection_rounds(h0_codes: np.ndarray, h1_codes: np.ndarray, data: ProbeData, score: ProbeScore, quantile: float, rank: int,
                      rounds: int, n_reference: int, n_neighbors: int, first_scores: np.ndarray) -> list[np.ndarray]:
    '''
    Correction 1. Each round finds the failing A1 probes under the current scores, projects their top `rank` directions out of
    every code (H0 and H1) and rescores. Later rounds work in the already projected space, so they remove new directions.
    Returns: the H1 scores after each round.
    '''
    scores, all_scores = first_scores, []
    for _ in range(rounds):
        failing_codes = h1_codes[data.a1][failing(scores[data.a1], quantile)]
        directions = failure_directions(h0_codes, failing_codes, n_reference, rank)
        h0_codes, h1_codes = project_out(h0_codes, directions), project_out(h1_codes, directions)
        scores = score_h1(h0_codes, h1_codes, score, n_neighbors)
        all_scores.append(scores)
    return all_scores


def pull_back_finetune(model: ConvAE, loader: DataLoader, h0_images: torch.Tensor, probe_images: torch.Tensor, weight: float,
                       epochs: int, n_reference: int, seed: int, after_epoch: Callable[[int, ConvAE, float], None],
                       probes_per_step: int = 32) -> ConvAE:
    '''
    Correction 2. Fine-tunes a copy of the ConvAE on loader (H0 + H1) with the reconstruction loss (per image) plus `weight` times
    the pull-back loss: the mean squared distance of failing probes' codes to the mean code of their n_reference nearest H0
    samples, divided by the code variance of the batch, so that shrinking the whole code space doesn't lower it. The neighbours are
    found again at the start of each epoch; the loss goes through both the probes' and the neighbours' codes.
    after_epoch(epoch, model, mean pull-back loss) is called after each epoch (model in eval mode).
    '''
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) # As train_VAE
    picks = torch.Generator().manual_seed(seed) # Its own RNG, so the batches are the same at any weight
    h0_images, probe_images = h0_images.to(common.DEVICE), probe_images.to(common.DEVICE)
    for epoch in range(epochs):
        neighbours = torch.from_numpy(NearestNeighbors(n_neighbors=n_reference).fit(encode(model, h0_images.cpu()))
                                      .kneighbors(encode(model, probe_images.cpu()), return_distance=False))
        model.train()
        pull_total, steps = 0.0, 0
        for x, _ in loader:
            x = x.to(common.DEVICE)
            x_hat, codes, _ = model(x)
            loss = autoencoder_loss(x_hat, x) / len(x)
            pick = torch.randint(len(probe_images), (probes_per_step,), generator=picks)
            if weight > 0:
                probe_codes = model.encoder(probe_images[pick])
                reference = model.encoder(h0_images[neighbours[pick].reshape(-1)]).view(probes_per_step, n_reference, -1).mean(dim=1)
                pull = ((probe_codes - reference) ** 2).sum(dim=1).mean() / codes.var(dim=0).sum()
                loss = loss + weight * pull
                pull_total, steps = pull_total + pull.item(), steps + 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        after_epoch(epoch + 1, model, pull_total / max(steps, 1))
    return model
