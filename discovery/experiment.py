'''
A single discovery run (run_discovery), and the results CSV / model checkpoint it produces.
'''
import random
import sys
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader

from . import common
from .data import ConcatDataset, SimpleDataSet, display_and_save_images, get_datasets_for_discovery, get_discovery_set_sizes, get_synthetic_h0_h1
from .graph import graph_scores
from .knockoffs import KnockoffResults, calc_discovery_rates, count_knockoffs, perform_knockoffs
from .models import ConvAE, LatentKNNScoreModel, LikelihoodRatioModel, VAEFC
from .training import VAELoss, autoencoder_loss, get_trained_adadetect_model, get_trained_model, standard_vae_loss, train_VAE
from .vae import get_generated_datasets_from_vae, get_trained_vae_and_stats, get_VAE_codes_for_samples, get_vae_stats


# run_discovery's results: nested dicts keyed by result name, then (mostly) by method. See format_results_row_end for its use.
DiscoveryResults = dict[str, Any]

# VAE Detect's score over the latent codes: the expected random-walk steps to a known null (default; see discovery/graph.py), or
# the share of H1 samples among the nearest codes (kNN classifier). Both use the same number of neighbours.
VAE_DETECT_SCORES = ('hitting_time', 'knn')

# Generated data's set sizes: those of the real setting the data options give (default), or the original random ones (see run_discovery)
GENERATED_SET_SIZES = ('real', 'legacy')


def run_discovery(seed: int, batch_size: int, experiment_type: int, experiment_id: str, alpha: float = 0.1, use_generative: bool = True,
                  knn_neighbors: int = 50, data_config: dict[str, Any] | None = None, latent_model: str = 'conv_ae',
                  latent_dim: int = 32, supervised_batch_size: int = 32, vae_detect_score: str = 'hitting_time',
                  generated_set_sizes: str = 'real', generator_covariance: str = 'shared') -> DiscoveryResults:
    '''
    Runs a single discovery experiment: trains AdaDetect, the supervised CNN and VAE Detect, and performs knockoff counting with each.
    Score CSVs, sample images and codes are saved to the current directory, prefixed with experiment_id.

    IMPORTANT: The order of the steps below determines which random numbers each step gets. Reordering them changes the results.

    Parameters:
        use_generative: Run on generated (simulated) images instead of real ones: a generator VAE is trained on data_config's dataset
                        and classes, new codes are sampled from its null / positive latent normals and decoded into images, and every
                        method runs on those images. Since each sample's code is known, the exact log likelihood ratio of the generating
                        normals is the oracle score ("Benchmark LR"), the best any method can do.
        data_config: kwargs for get_datasets_for_discovery: the dataset, classes and set sizes. With use_generative, the generator is
                     trained on its dataset and classes (MNIST 4s vs 9s if not given), and generated_set_sizes says how big the sets are.
        generated_set_sizes: Generated data only. 'real' (default): the sizes data_config's options give on real data (see
                             data.get_discovery_set_sizes), so a generated run mirrors a real setting. 'legacy': the original random sizes.
        generator_covariance: Generated data only (see vae.GENERATOR_COVARIANCES): 'shared' (default, the original) or 'per_class'.
        latent_model: VAE Detect's latent space - 'conv_ae' (convolutional autoencoder, latent_dim codes) or 'vae_fc'
                      (the fully connected VAE, LATENT_DIM codes; latent_dim is ignored).
        supervised_batch_size: Batch size of the supervised CNN benchmark. The Fashion-MNIST results in results/convae-* used 1,
                               with which its tanh units can saturate on harder data, so it gives every sample the same score.
        vae_detect_score: VAE Detect's score over the latent codes (see VAE_DETECT_SCORES): 'hitting_time' (default) or 'knn'.
                          knn_neighbors sets the neighbours of both. The kNN scores are always saved, the hitting time scores
                          when chosen; the results' "VAE Detect" columns are the chosen score's.
    '''

    assert not use_generative or common.IMAGE_SIZE == 28, "Generated (simulated) data is 28x28 only"
    assert generated_set_sizes in GENERATED_SET_SIZES, F"Unknown generated set sizes: {generated_set_sizes}"
    assert vae_detect_score in VAE_DETECT_SCORES, F"Unknown VAE Detect score: {vae_detect_score}"

    # Reproducability :-)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Create an image generating VAE trained on the dataset's null and positive classes, and respective multivariate normals for VAE codes.
    config = data_config or {}
    if use_generative:
        generator_data = dict(dataset_name=config.get('dataset_name', 'mnist'), null_class=config.get('null_class', 4),
                              positive_class=config.get('positive_class', 9))
        generator_vae, generator_vae_optimizer, generator_vae_num_epochs, generator_null_mv, generator_positive_mv = get_trained_vae_and_stats(
            F"{experiment_id}-generator-vae", covariance=generator_covariance, **generator_data)
    else:
        generator_vae, generator_vae_optimizer, generator_vae_num_epochs = None, None, -1

    # Get the data (notice this generates/loads in a different random order each time, given the seed)
    training_codes: torch.Tensor | None # The generator VAE codes only exist for generated data
    test_codes: torch.Tensor | None
    supervised_training_codes: torch.Tensor | None
    if use_generative:
        assert generator_vae is not None
        set_sizes = get_discovery_set_sizes(experiment_type, **config) if generated_set_sizes == 'real' else None
        training_set, test_set, supervised_training_set, training_codes, test_codes, supervised_training_codes, test_positive_size = get_generated_datasets_from_vae(generator_vae, generator_null_mv, generator_positive_mv, set_sizes)
        save_class_samples(test_set, F"{experiment_id}-generated-classes-sample")
        # Reproducability :-)
        np.savetxt(F"{experiment_id}-training-codes.csv", training_codes.numpy(), delimiter=',', fmt="%f")
        np.savetxt(F"{experiment_id}-test-codes.csv", test_codes.numpy(), delimiter=',', fmt="%f")
        np.savetxt(F"{experiment_id}-supervised-codes.csv", supervised_training_codes.numpy(), delimiter=',', fmt="%f")
    else:
        # Even though codes are not generated, we keep the variables, as they're tested for "None" later.
        training_set, test_set, supervised_training_set, training_codes, test_codes, supervised_training_codes, test_positive_size = get_datasets_for_discovery(experiment_type, **config)

    # Some images for sample
    filename_prefix = F"{experiment_id}-generated" if use_generative else F"{experiment_id}"
    display_and_save_images(training_set, label=F"{filename_prefix}-training-set-sample")
    display_and_save_images(test_set, label=F"{filename_prefix}-test-set-sample")
    display_and_save_images(supervised_training_set, label=F"{filename_prefix}-supervised-training-set-sample")

    # Re-divide train and test data for AdaDetect
    h0_set, h1_set, h1_set_with_true_targets, k, generator_h0_codes, generator_h1_codes = get_synthetic_h0_h1(training_set, test_set, training_codes, test_codes)
    h0h1_set = ConcatDataset(h0_set,h1_set)

    if use_generative:
        # Reproducability :-)
        assert generator_h1_codes is not None # Generated data has codes
        np.savetxt(F"{experiment_id}-generator-h1-codes.csv", generator_h1_codes.numpy(), delimiter=',', fmt="%f")

    # Wrap datasets in loaders for training/test.
    h0h1_loader = DataLoader(h0h1_set, batch_size=batch_size, shuffle=True)
    supervised_training_loader = DataLoader(supervised_training_set, batch_size=supervised_batch_size, shuffle=True)

    ## Use BoNuS and Knockoff counting for stating discoveries while keeping FDR
    l = len(training_set)-k # This is the length of the "2nd part" of the null samples, which is concatenated to the test sample
    m = len(test_set)

    # Training
    # AdaDetect uses the original AdaDetect CNN and training procedure (see get_trained_adadetect_model)
    adadetect_model, ad_optimizer, ad_num_epochs, (ad_train_losses, ad_validation_losses) = get_trained_adadetect_model(h0h1_loader, num_epochs=10)
    supervised_cnn_model, sc_optimizer, sc_num_epochs, (sc_train_losses, sc_validation_losses) = get_trained_model(supervised_training_loader, None, num_epochs=20)

    # VAE Detect: a score over the codes of an (unsupervised) latent model, trained on H0 + H1 (hitting time or kNN)
    vae_detect_model: ConvAE | VAEFC
    vae_detect_loss: VAELoss
    if latent_model == 'conv_ae':
        vae_detect_model, vae_detect_loss = ConvAE(latent_dim).to(common.DEVICE), autoencoder_loss
    elif latent_model == 'vae_fc':
        vae_detect_model, vae_detect_loss = VAEFC().to(common.DEVICE), standard_vae_loss
    else:
        raise ValueError(F"Unknown latent model: {latent_model}")
    # Create udpated "detached" sets (previous ones' gradients were affected by the previously trained models).
    vae_h0_set, vae_h1_set, vae_h1_set_with_true_targets, k, generator_h0_codes, generator_h1_codes = get_synthetic_h0_h1(training_set, test_set, training_codes, test_codes)
    vae_h0h1_set = ConcatDataset(vae_h0_set,vae_h1_set)
    vae_h0h1_loader = DataLoader(vae_h0h1_set, batch_size=batch_size, shuffle=True)
    h1_loader = DataLoader(h1_set, batch_size=len(h1_set),shuffle=False)
    vae_detect_model, vae_detect_optimizer, vae_detect_num_epochs = train_VAE(vae_detect_model, vae_h0h1_loader, vae_detect_loss)
    # Get VAE stats for the positive class
    vae_detect_h1_stats = get_vae_stats(vae_detect_model, None, h1_loader, description=F"{experiment_id}-vae-adadetect")
    vae_detect_h1_mean = vae_detect_h1_stats['positive_mean']
    assert vae_detect_h1_mean is not None and vae_detect_h1_stats['positive_centered_means'] is not None # positive_loader (h1_loader) was given
    h1_codes = vae_detect_h1_stats['positive_centered_means'] + vae_detect_h1_mean
    h0_codes = get_VAE_codes_for_samples(vae_detect_model, DataLoader(h0_set, batch_size=len(h0_set), shuffle=False))['mu']
    # Classify H0 (label 0) vs H1 (label 1) codes with kNN. Calibration and test samples are both in H1 and are treated exactly the same,
    # so their scores stay exchangeable (same as in AdaDetect). P(H1|z) ranks samples like f1(z)/f0(z), so no clustering is needed, and
    # a high score always means "positive", so we don't need to choose between two orientations of the score.
    vae_detect_knn = KNeighborsClassifier(n_neighbors=knn_neighbors).fit(torch.cat((h0_codes, h1_codes)).numpy(),
                                                                         np.r_[np.zeros(len(h0_codes)), np.ones(len(h1_codes))])
    vae_detect_knn_model = LatentKNNScoreModel(vae_detect_model, vae_detect_knn)

    # Knockoff Process
    adadetect_knockoff_results = perform_knockoffs(adadetect_model, h1_set, h1_set_with_true_targets, l, m, alpha)
    adadetect_knockoff_results['scores_df'].to_csv(F"{experiment_id}-adadetect-scores.csv", encoding='utf-8')

    supervised_cnn_knockoff_results = perform_knockoffs(supervised_cnn_model, h1_set, h1_set_with_true_targets, l, m, alpha)
    supervised_cnn_knockoff_results['scores_df'].to_csv(F"{experiment_id}-supervised-cnn-scores.csv", encoding='utf-8')

    if use_generative:
        benchmark_lr_model = LikelihoodRatioModel(generator_null_mv, generator_positive_mv)
        assert generator_h1_codes is not None # Generated data has codes
        benchmark_lr_knockoff_results = perform_knockoffs(benchmark_lr_model, generator_h1_codes, h1_set_with_true_targets, l, m, alpha)
        benchmark_lr_knockoff_results['scores_df'].to_csv(F"{experiment_id}-benchmark-lr-scores.csv", encoding='utf-8')
    else:
        # Using original data, not generated simulation, so the benchmark likelihood oracle is not available
        benchmark_lr_model = None
        benchmark_lr_knockoff_results = KnockoffResults(total_elements=0, total_discoveries=0,false_discoveries=0,v=0,fdp=99999, scores_df=pd.DataFrame(), lower_bound=99999) # Never saved

    vae_detect_knn_knockoff_results = perform_knockoffs(vae_detect_knn_model, h1_set, h1_set_with_true_targets, l, m, alpha)
    vae_detect_knn_knockoff_results['scores_df'].to_csv(F"{experiment_id}-vae-detect-knn-scores.csv", encoding='utf-8')
    if vae_detect_score == 'hitting_time':
        # One graph over the H0 codes and all the H1 codes together (calibration and test alike, so their scores stay exchangeable).
        # The H1 samples are encoded first, as scoring them in batches would build a separate graph per batch.
        h1_graph_codes = get_VAE_codes_for_samples(vae_detect_model, DataLoader(h1_set, batch_size=len(h1_set), shuffle=False))['mu']
        hitting_times = graph_scores(h0_codes.numpy(), h1_graph_codes.numpy(), 'hitting_time', knn_neighbors)
        vae_detect_knockoff_results = count_knockoffs(hitting_times, h1_set_with_true_targets.targets.numpy(), l, m, alpha)
        vae_detect_knockoff_results['scores_df'].to_csv(F"{experiment_id}-vae-detect-hitting-time-scores.csv", encoding='utf-8')
    else:
        vae_detect_knockoff_results = vae_detect_knn_knockoff_results

    return dict(model=dict(adadetect=adadetect_model, supervised_cnn=supervised_cnn_model, generator_vae=generator_vae, benchmark_lr=benchmark_lr_model, vae_detect=vae_detect_knn_model, vae_detect_vae=vae_detect_model),
                optimizer=dict(adadetect=ad_optimizer,supervised_cnn=sc_optimizer, generator_vae=generator_vae_optimizer,vae_detect=vae_detect_optimizer),
                alpha=alpha,
                vae_detect_score=vae_detect_score,
                knn_neighbors=knn_neighbors,
                training_set_size=len(training_set),
                test_set_size=len(test_set),
                m=m,
                l=l,
                positive_sample_size=test_positive_size,
                num_epochs=dict(adadetect=ad_num_epochs, supervised_cnn=sc_num_epochs, generator_vae=generator_vae_num_epochs, vae_detect=vae_detect_num_epochs),
                final_CELoss=dict(adadetect=ad_train_losses[-1], supervised_cnn=sc_train_losses[-1]),
                total_elements=dict(adadetect=adadetect_knockoff_results["total_elements"], supervised_cnn=supervised_cnn_knockoff_results["total_elements"], benchmark_lr=benchmark_lr_knockoff_results["total_elements"], vae_detect=vae_detect_knockoff_results["total_elements"]),
                total_discoveries=dict(adadetect=adadetect_knockoff_results["total_discoveries"], supervised_cnn=supervised_cnn_knockoff_results["total_discoveries"], benchmark_lr=benchmark_lr_knockoff_results["total_discoveries"], vae_detect=vae_detect_knockoff_results["total_discoveries"]),
                false_discoveries=dict(adadetect=adadetect_knockoff_results["false_discoveries"], supervised_cnn=supervised_cnn_knockoff_results["false_discoveries"], benchmark_lr=benchmark_lr_knockoff_results["false_discoveries"], vae_detect=vae_detect_knockoff_results["false_discoveries"]),
                v=dict(adadetect=adadetect_knockoff_results["v"], supervised_cnn=supervised_cnn_knockoff_results["v"], benchmark_lr=benchmark_lr_knockoff_results["v"], vae_detect=vae_detect_knockoff_results["v"]),
                fdp=dict(adadetect=adadetect_knockoff_results["fdp"], supervised_cnn=supervised_cnn_knockoff_results["fdp"], benchmark_lr=benchmark_lr_knockoff_results["fdp"], vae_detect=vae_detect_knockoff_results["fdp"]),
                scores_lower_bound_index=dict(adadetect=adadetect_knockoff_results["lower_bound"], supervised_cnn=supervised_cnn_knockoff_results["lower_bound"], benchmark_lr=benchmark_lr_knockoff_results["lower_bound"], vae_detect=vae_detect_knockoff_results["lower_bound"]),
                discovery_ratios=dict(adadetect=calc_discovery_rates(adadetect_knockoff_results["total_discoveries"], adadetect_knockoff_results["false_discoveries"], test_positive_size),
                                      supervised_cnn=calc_discovery_rates(supervised_cnn_knockoff_results["total_discoveries"], supervised_cnn_knockoff_results["false_discoveries"], test_positive_size),
                                      benchmark_lr=calc_discovery_rates(benchmark_lr_knockoff_results["total_discoveries"], benchmark_lr_knockoff_results["false_discoveries"], test_positive_size),
                                      vae_detect=calc_discovery_rates(vae_detect_knockoff_results["total_discoveries"], vae_detect_knockoff_results["false_discoveries"], test_positive_size))
               )


def save_class_samples(dataset: SimpleDataSet, path_prefix: str, per_class: int = 8) -> None:
    '''Saves a grid of the set's first per_class null (top row) and positive (bottom row) images to "{path_prefix}.png".'''
    fig, axes_grid = plt.subplots(2, per_class, figsize=(1.6 * per_class, 3.8))
    axes = cast(np.ndarray, axes_grid) # A 2-D array of Axes, as there are several rows and columns
    for row, (label, name) in enumerate(((0, 'null'), (1, 'positive'))):
        images = dataset.data[dataset.targets == label][:per_class]
        for column in range(per_class):
            axes[row, column].axis('off')
            if column < len(images):
                axes[row, column].imshow(images[column].cpu().view(common.IMAGE_SIZE, common.IMAGE_SIZE), cmap='gray')
        axes[row, 0].set_title(name, loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(F"{path_prefix}.png")
    plt.close(fig)


## Results CSV
# The format is ",\t"-separated, with a trailing ",\t" (or ",") on each line. Keep it as is - existing results files use it.
# The last column, "VAE Detect score" (hitting_time or knn), was added later: older files end at "VAE Detect scores lower bound index",
# and their VAE Detect columns are always the kNN score's.

RESULTS_HEADER = ("experiment_id,\texperiment_type,\tseed,\tbatch_size,\talpha,\ttraining set size,\ttest set size,\tm,\tl,\tPositive Sample Size,"
                  "\tAdaDetect num epochs,\tAdaDetect final CELoss,\tAdaDetect total elements,\tAdaDetect total discoveries (ktest),\tAdaDetect v,\tAdaDetect False Discoveries,\tAdaDetect False Discoveries %,\tAdaDetect True Discoveries %,\tAdaDetect fdp,\tAdaDetect scores lower bound index,"
                  "\tGenerator VAE num epochs,\tBenchmark LR total elements,\tBenchmark LR total discoveries (ktest),\tBenchmark LR v,\tBenchmark LR false discoveries,\tBenchmark LR False Discoveries %,\tBenchmark LR True Discoveries %,\tBenchmark LR fdp,\tBenchmark LR scores lower bound index,"
                  "\tSupervised CNN num epochs,\tSupervised CNN final CELoss,\tSupervised CNN total elements,\tSupervised CNN total discoveries (ktest),\tSupervised CNN v,\tSupervised CNN false discoveries,\tSupervised CNN False Discoveries %,\tSupervised CNN True Discoveries %,\tSupervised CNN fdp,\tSupervised CNN scores lower bound index,"
                  "\tVAE Detect num epochs,\tVAE Detect total elements,\tVAE Detect total discoveries (ktest),\tVAE Detect v,\tVAE Detect false discoveries,\tVAE Detect False Discoveries %,\tVAE Detect True Discoveries %,\tVAE Detect fdp,\tVAE Detect scores lower bound index,\tVAE Detect score,\n")


def format_results_row_start(experiment_id: str, experiment_type: int, seed: int, batch_size: int) -> str:
    '''The first columns of a results row. Written before the run starts, so a crashed run leaves a partial row.'''
    return (F"{experiment_id},"
            F"\t{experiment_type},"
            F"\t{seed},"
            F"\t{batch_size},")


def format_results_row_end(discovery_results: DiscoveryResults) -> str:
    '''The rest of the results row, out of run_discovery's results.'''
    columns = [discovery_results['alpha'],
               discovery_results['training_set_size'],
               discovery_results['test_set_size'],
               discovery_results['m'],
               discovery_results['l'],
               discovery_results['positive_sample_size']]
    for method in ('adadetect', 'benchmark_lr', 'supervised_cnn', 'vae_detect'):
        rates = discovery_results['discovery_ratios'][method]
        if method == 'benchmark_lr':
            columns.append(discovery_results['num_epochs']['generator_vae']) # The generator VAE epochs are reported with the LR benchmark
        else:
            columns.append(discovery_results['num_epochs'][method])
        if method in discovery_results['final_CELoss']:
            columns.append(discovery_results['final_CELoss'][method])
        columns += [discovery_results['total_elements'][method],
                    discovery_results['total_discoveries'][method],
                    discovery_results['v'][method],
                    discovery_results['false_discoveries'][method],
                    F"{rates['fdr']:.2f}",
                    F"{rates['tdr']:.2f}",
                    discovery_results['fdp'][method],
                    discovery_results['scores_lower_bound_index'][method]]
    columns.append(discovery_results['vae_detect_score']) # Which score the VAE Detect columns are
    return ''.join(F"\t{column}," for column in columns) + "\n"


class TextStream(Protocol):
    '''Anything with write(text) and flush(), e.g. an open text file.'''
    def write(self, text: str, /) -> Any: ...
    def flush(self) -> Any: ...


class NullStream:
    @staticmethod
    def write(*_: Any) -> None: pass
    @staticmethod
    def flush(*_: Any) -> None: pass


def print_to_stdout_and_stream(text: str, stream: TextStream = NullStream) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()
    stream.write(text)
    stream.flush()


## Model checkpoint

def save_discovery_models(discovery_results: DiscoveryResults, path: str) -> None:
    '''
    Reproduceability - save the models used for a discovery process.
    Load with torch.load(path, weights_only=False), as the checkpoint includes the (pickled) sklearn kNN classifier.
    '''
    models, optimizers = discovery_results["model"], discovery_results["optimizer"]
    torch.save(to_cpu({
        'generator_vae_model_state_dict': models["generator_vae"].state_dict() if models["generator_vae"] is not None else None,
        'generator_vae_optimizer_state_dict': optimizers["generator_vae"].state_dict() if optimizers["generator_vae"] is not None else None,
        'adadetect_model_state_dict': models["adadetect"].state_dict(),
        'adadetect_optimizer_state_dict': optimizers["adadetect"].state_dict(),
        'supervised_cnn_model_state_dict': models["supervised_cnn"].state_dict(),
        'supervised_cnn_optimizer_state_dict': optimizers["supervised_cnn"].state_dict(),
        'benchmark_lr_null_mv': models["benchmark_lr"].null_mv if models["benchmark_lr"] is not None else None,
        'benchmark_lr_positive_mv': models["benchmark_lr"].positive_mv if models["benchmark_lr"] is not None else None,
        'vae_detect_model_state_dict': models["vae_detect_vae"].state_dict(),
        'vae_detect_optimizer_state_dict': optimizers["vae_detect"].state_dict(),
        'vae_detect_knn': models["vae_detect"].knn,
        'vae_detect_score': discovery_results['vae_detect_score'], # The results' VAE Detect score (the kNN classifier is always saved)
        'vae_detect_n_neighbors': discovery_results['knn_neighbors'],
    }), path)


def to_cpu(value: Any) -> Any:
    '''A copy of value with every tensor (also inside dicts, lists and tuples) on the CPU, so checkpoints load on any machine.'''
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(item) for item in value)
    return value
