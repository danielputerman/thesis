'''
VAE latent codes and their stats, and the generative (simulated data) path: a "generator" VAE trained on a dataset's null and
positive classes (originally MNIST 4s vs 9s), whose latent normals are sampled and decoded into images.
'''
import math
import random
from functools import partial
from typing import TypedDict, cast

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from . import common
from .data import DISCOVERY_DATASETS, DiscoverySetSizes, Sample, SimpleDataSet, get_image_torch_transform, get_loader_for_vae
from .models import VAEFC
from .training import train_VAE, vae_loss_for_single_element_batch

class VAECodes(TypedDict):
    mu: torch.Tensor
    logvar: torch.Tensor
    label: torch.Tensor


class CodeStats(TypedDict):
    '''Stats of one class's codes (all None when the class's loader wasn't given).'''
    mean: torch.Tensor | None
    vcov: torch.Tensor | None
    centered_mus: torch.Tensor | None


class VAEStats(TypedDict):
    null_mean: torch.Tensor | None
    null_vcov: torch.Tensor | None
    positive_mean: torch.Tensor | None
    positive_vcov: torch.Tensor | None
    common_vcov: torch.Tensor | None
    null_centered_means: torch.Tensor | None
    positive_centered_means: torch.Tensor | None


## Latent codes and stats

def get_VAE_codes_for_samples(vae: torch.nn.Module, loader: DataLoader[Sample]) -> VAECodes:
    means: list[torch.Tensor] = []
    logvars: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    with torch.no_grad():
        vae.eval()
        for x, y in loader:
            for x_batch in x.split(common.get_scoring_batch_size()): # Loaders can hold a whole set in one batch; split it to fit in memory
                _, mu, logvar = vae(x_batch.to(common.DEVICE))
                means.append(mu.detach().cpu()) # Codes always come back to the CPU, where their stats and the kNN are computed
                logvars.append(logvar.detach().cpu())
            labels.append(y.detach().cpu())
    return VAECodes(mu=torch.cat(means), logvar=torch.cat(logvars), label=torch.cat(labels))


def get_mean_and_vcov_for_vae_codes(codes: VAECodes) -> CodeStats:
        mean_tensor = codes['mu'].mean(0)
        centered_mus = codes['mu'] - mean_tensor
        vcov = centered_mus.T.cov()
        return CodeStats(mean=mean_tensor, vcov=vcov, centered_mus=centered_mus)


def plot_codes_hist(codes: torch.Tensor, description: str = "", column_description_prefix: str | None = '', dim: int = 5) -> None:
    '''
    Plots a histogram per latent dimension. If description is set, saves the plot to "{description}-hist.png" and the codes to "{description}-hist-codes.csv".
    '''

    # Convert to DataFrame for quick analysis we'll need for better histogram presentation (same scale/y-axis), and saving to CSV
    df_hist = pd.DataFrame(codes.numpy())

    # Calculate min and max values across all columns for x-axis range
    x_min = df_hist.min().min() # the double call to min/max is NOT a mistake (see comment above :)
    x_max = df_hist.max().max()

    # Calculate max frequency across all columns for y-axis range
    # We'll use a reasonable number of bins to get an estimate of max frequency
    max_freq = 0
    for col in df_hist.columns:
        hist, bins = np.histogram(df_hist[col].dropna(), bins=50) # Use 50 bins as an initial estimate
        max_freq = max(max_freq, hist.max())

    # Create a figure and a set of subplots
    fig, axes = plt.subplots(nrows=1, ncols=len(df_hist.columns), figsize=(15, 5), sharey=True) # Share y-axis
    axes = cast(np.ndarray, axes) # An array of Axes, as there are several columns

    # Iterate through columns and plot histograms
    for i, col in enumerate(df_hist.columns):
        axes[i].hist(df_hist[col].dropna(), bins=50, range=(x_min, x_max)) # Use common x-axis range
        if (column_description_prefix!='') and column_description_prefix is not None:
            axes[i].set_title(f'{column_description_prefix} {i+1}')

    # Set the common y-axis limit
    plt.ylim(0, max_freq * 1.1) # Add a little padding to the max frequency

    plt.tight_layout() # Adjust layout to prevent overlapping titles/labels

    if description!="":
        fig.savefig(F"{description}-hist.png")
        df_hist.to_csv(F"{description}-hist-codes.csv", encoding='utf-8', index=False, header=False)
    plt.close(fig)


def get_vae_stats(vae: torch.nn.Module, null_loader: DataLoader[Sample] | None = None, positive_loader: DataLoader[Sample] | None = None,
                  description: str = "") -> VAEStats:
    '''
    Parameters:
        vae: The trained VAE to get the stats from.
        null_loader, positive_loader: Loaders for the null / positive samples. Stats are only calculated for the loaders given.
        description: If set, the codes histograms are saved with this prefix (see plot_codes_hist).

    Returns:
        a Dictionary of the form: {null_mean, null_vcov, positive_mean, positive_vcov, common_vcov, null_centered_means, positive_centered_means}
    '''

    null_stats = CodeStats(mean=None, vcov=None, centered_mus=None)
    if null_loader:
        null_codes = get_VAE_codes_for_samples(vae, null_loader)
        null_stats = get_mean_and_vcov_for_vae_codes(null_codes)
        if description!="":
            plot_codes_hist(null_codes['mu'], F"{description}-null-class", "Latent Feature")

    positive_stats = CodeStats(mean=None, vcov=None, centered_mus=None)
    if positive_loader:
        positive_codes = get_VAE_codes_for_samples(vae, positive_loader)
        positive_stats = get_mean_and_vcov_for_vae_codes(positive_codes)
        if description!="":
            plot_codes_hist(positive_codes['mu'], F"{description}-positive-class", "Latent Feature")

    # calculate common vcov matrix (we want this so that the likelihood ratio will translate to LDA).
    common_vcov = None
    if null_loader and positive_loader:
        assert null_stats['centered_mus'] is not None and positive_stats['centered_mus'] is not None # Set above, as both loaders were given
        all_centered_means = torch.cat((null_stats['centered_mus'], positive_stats['centered_mus']))
        common_vcov= all_centered_means.T.cov()

    return VAEStats(null_mean=null_stats['mean'], null_vcov=null_stats['vcov'], positive_mean=positive_stats['mean'], positive_vcov=positive_stats['vcov'],
                common_vcov=common_vcov, null_centered_means=null_stats['centered_mus'], positive_centered_means=positive_stats['centered_mus'])


## Generator VAE (generated data only)

GENERATOR_COVARIANCES = ('shared', 'per_class') # The generating normals' covariance: one for both classes (linear LR), or one per class


def get_trained_vae(dataset_name: str = 'mnist', null_class: int = 4, positive_class: int = 9) -> tuple[torch.nn.Module, Optimizer, int]:
    '''
    Trains the generator VAE on the null and positive class samples of the dataset's training split (labels are used here, only to
    place each class around its own latent mean - see vae_loss_for_single_element_batch). The defaults are the original MNIST 4s vs 9s.
    Returns: the VAE, its optimizer and the number of epochs.
    '''
    # Loading relevant data
    train_all_loader = get_loader_for_vae(DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, train=True, download=True, transform=get_image_torch_transform()),
                                          null_class=null_class, positive_class=positive_class)

    # Create and train the VAE
    vae = VAEFC().to(common.DEVICE)
    vae, vae_optimizer, vae_num_epochs = train_VAE(vae, train_all_loader, partial(vae_loss_for_single_element_batch, null_label=null_class))

    return vae, vae_optimizer, vae_num_epochs


def get_trained_vae_and_stats(description: str = "", dataset_name: str = 'mnist', null_class: int = 4, positive_class: int = 9,
                              covariance: str = 'shared') -> tuple[torch.nn.Module, Optimizer, int, MultivariateNormal, MultivariateNormal]:
    '''
    Trains the generator VAE (see get_trained_vae), and fits the generating normals to the codes (means) of its training samples: one per
    class, with a shared covariance (the original; the log likelihood ratio is then linear in the code, like LDA) or one each (covariance
    'per_class'; a quadratic log likelihood ratio).
    Returns: (vae, vae_optimizer, vae_num_epochs, null_mv, positive_mv)
    '''
    assert covariance in GENERATOR_COVARIANCES, F"Unknown generator covariance: {covariance}"
    vae, vae_optimizer, vae_num_epochs = get_trained_vae(dataset_name, null_class, positive_class)

    image_transform = get_image_torch_transform()

    # Loading relevant data
    train_null_only = get_loader_for_vae(DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, train=True, download=True, transform=image_transform),
                                         class_to_load="null", null_class=null_class, positive_class=positive_class)
    train_positive_only = get_loader_for_vae(DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, train=True, download=True, transform=image_transform),
                                             class_to_load="positive", null_class=null_class, positive_class=positive_class)

    stats = get_vae_stats(vae, train_null_only, train_positive_only, description)
    assert stats['null_mean'] is not None and stats['positive_mean'] is not None and stats['common_vcov'] is not None # Both loaders were given
    if covariance == 'shared':
        return vae, vae_optimizer, vae_num_epochs, MultivariateNormal(stats['null_mean'], stats['common_vcov']), MultivariateNormal(stats['positive_mean'], stats['common_vcov'])
    assert stats['null_vcov'] is not None and stats['positive_vcov'] is not None
    return vae, vae_optimizer, vae_num_epochs, MultivariateNormal(stats['null_mean'], stats['null_vcov']), MultivariateNormal(stats['positive_mean'], stats['positive_vcov'])


def get_generated_datasets_from_vae(vae: torch.nn.Module, null_mv: MultivariateNormal, positive_mv: MultivariateNormal,
                                    set_sizes: DiscoverySetSizes | None = None
                                    ) -> tuple[SimpleDataSet, SimpleDataSet, SimpleDataSet, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    '''
    Samples codes from the null / positive normals and decodes them into images, deterministically (the decoder's mean image, no pixel
    noise), so each image is a fixed function of its code.
    set_sizes: The sets' sizes, e.g. a real setting's from data.get_discovery_set_sizes. If None, the original random sizes are used
               (python's `random`): 4000-6000 training nulls, 500-2000 test nulls and positives, and a half/half benchmark set.

    Returns: (training_set, test_set, benchmark_set, training_codes, test_codes, benchmark_codes, test_positive_size)
    '''

    if set_sizes is None:
        TRAINING_SIZE = random.randint(4000,6000)
        TEST_NULL_SIZE = random.randint(500,2000)
        TEST_POSITIVE_SIZE = random.randint(500,2000)
        BENCHMARK_NULL_SIZE = math.floor(TRAINING_SIZE / 2)
        BENCHMARK_POSITIVE_SIZE = math.floor(TRAINING_SIZE / 2)
    else:
        TRAINING_SIZE = set_sizes['training_size']
        TEST_NULL_SIZE = set_sizes['test_null_size']
        TEST_POSITIVE_SIZE = set_sizes['test_positive_size']
        BENCHMARK_NULL_SIZE = set_sizes['benchmark_null_size']
        BENCHMARK_POSITIVE_SIZE = set_sizes['benchmark_positive_size']
    with torch.no_grad():
        vae.eval()

        # Training set (nulls only)
        training_codes = null_mv.sample(torch.Size([TRAINING_SIZE]))
        size = common.IMAGE_SIZE
        training_data = vae.decoder(training_codes).unsqueeze(dim=1).view(-1,1,size,size)
        training_targets = torch.repeat_interleave(torch.tensor([0]), TRAINING_SIZE)
        training_set = SimpleDataSet(training_data, training_targets)

        # Benchmark set (nulls and positives)
        benchmark_null_codes = null_mv.sample(torch.Size([BENCHMARK_NULL_SIZE]))
        benchmark_positive_codes = positive_mv.sample(torch.Size([BENCHMARK_POSITIVE_SIZE]))
        benchmark_codes = torch.cat((benchmark_null_codes, benchmark_positive_codes))
        benchmark_null_targets = torch.repeat_interleave(torch.tensor([0]), BENCHMARK_NULL_SIZE)
        benchmark_positive_targets = torch.repeat_interleave(torch.tensor([1]), BENCHMARK_POSITIVE_SIZE)
        benchmark_targets = torch.cat((benchmark_null_targets, benchmark_positive_targets))
        shuffle = torch.randperm(BENCHMARK_NULL_SIZE + BENCHMARK_POSITIVE_SIZE) # we want mixed, random-ordered samples
        benchmark_codes = benchmark_codes[shuffle]
        benchmark_targets = benchmark_targets[shuffle]
        benchmark_data = vae.decoder(benchmark_codes).unsqueeze(dim=1).view(-1,1,size,size)
        benchmark_set = SimpleDataSet(benchmark_data, benchmark_targets)

        # Test set (nulls and positives)
        test_null_codes = null_mv.sample(torch.Size([TEST_NULL_SIZE]))
        test_positive_codes = positive_mv.sample(torch.Size([TEST_POSITIVE_SIZE]))
        test_codes = torch.cat((test_null_codes, test_positive_codes))
        test_null_targets = torch.repeat_interleave(torch.tensor([0]), TEST_NULL_SIZE)
        test_positive_targets = torch.repeat_interleave(torch.tensor([1]), TEST_POSITIVE_SIZE)
        test_targets = torch.cat((test_null_targets, test_positive_targets))
        shuffle = torch.randperm(TEST_NULL_SIZE + TEST_POSITIVE_SIZE) # we want mixed, random-ordered samples
        test_codes = test_codes[shuffle]
        test_targets = test_targets[shuffle]
        test_data = vae.decoder(test_codes).unsqueeze(dim=1).view(-1,1,size,size)
        test_set = SimpleDataSet(test_data, test_targets)

        return training_set, test_set, benchmark_set, training_codes, test_codes, benchmark_codes, TEST_POSITIVE_SIZE
