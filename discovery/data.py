'''
Datasets, data loading, and the H0/H1 split used by AdaDetect.

NOTE: several functions here draw from the global torch RNG (SubsetRandomSampler and DataLoader iterators).
Changing the order of calls changes the samples, and breaks reproducibility of earlier results.
'''
import math
from typing import Any, Callable, TypedDict

import torch
import torch.utils.data as Data
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torchvision import datasets, transforms

from . import common


# A dataset sample: (image tensor, target label)
Sample = tuple[torch.Tensor, int | float | bool]


class SimpleDataSet(Dataset[Sample]):
    def __init__(self, data: torch.Tensor, targets: torch.Tensor) -> None:
        super(SimpleDataSet, self).__init__()
        assert data.shape[0] == targets.shape[0] # assuming shape[0] = dataset size
        self.data = data
        self.targets = targets

    def __len__(self) -> int:
        return self.targets.shape[0]

    def __getitem__(self, index: int) -> Sample:
        return self.data[index], self.targets[index].item()


class ConcatDataset(Dataset[Sample]):
    def __init__(self, datasetA: SimpleDataSet, datasetB: SimpleDataSet) -> None:
        super(ConcatDataset, self).__init__()
        self.datasetA = datasetA
        self.datasetB = datasetB

    def __getitem__(self, i: int) -> Sample:
        if i<len(self.datasetA):
            return self.datasetA[i]
        else:
            return self.datasetB[i-len(self.datasetA)]

    def __len__(self) -> int:
        return (len(self.datasetA) + len(self.datasetB))


def get_image_torch_transform(resize_to: int | None = None) -> Callable[[Any], torch.Tensor]:
    '''Image -> (1, height, width) float tensor in [0, 1], optionally resized (antialiased) to resize_to x resize_to.'''
    if resize_to is None:
        return transforms.ToTensor()
    return transforms.Compose([transforms.ToTensor(), transforms.Resize((resize_to, resize_to), antialias=True)])


def display_and_save_images(images_set: Dataset[Sample], n: int = 4, label: str = "", count: bool = False) -> None:
    '''Saves the first n images of the set to "{label}.png".'''
    fig = plt.figure(figsize=(18, 4))
    plt.suptitle(label, color='black', fontsize=16)
    for i in range(n):
        pic = images_set[i][0].data.cpu().view(-1, common.IMAGE_SIZE, common.IMAGE_SIZE)
        plt.subplot(1,n,i+1)
        plt.imshow(pic[0]) # This line of code is a problem if the last batch has less than 4 images
        plt.axis('off')
    plt.savefig(F"{label}.png")
    plt.close(fig)


## Generator VAE data (generated data only; originally MNIST 4s vs 9s)

class_map: dict[str, int] = {"null": 4, "positive": 9} # The original generator's classes (MNIST 4s vs 9s), the defaults below

def get_loader_for_vae(dataset: Any, class_to_load: str | None = None, batch_size: int = 1, num_samples: int | None = None,
                       null_class: int = class_map["null"], positive_class: int = class_map["positive"]) -> DataLoader[Sample]:
    '''
    A loader over the null and positive class samples of dataset (class_to_load None), or of one of them ('null' / 'positive'),
    in random order. The targets keep the dataset's original labels.
    '''
    classes = {"null": null_class, "positive": positive_class}
    if class_to_load is None:
        samples_index = torch.logical_or(dataset.targets == null_class, dataset.targets == positive_class).nonzero().reshape(-1)
    else:
        samples_index = (dataset.targets == classes[class_to_load]).nonzero().reshape(-1)
    if num_samples is not None:
        samples_index = samples_index[:num_samples]
    return DataLoader(dataset,batch_size=batch_size, shuffle=False, sampler=SubsetRandomSampler(samples_index), drop_last=True) # type: ignore[arg-type] # a tensor of indices works too


## Real data (MNIST / Fashion-MNIST)

# Each entry is called as (root=, download=, transform=, train=) and returns a dataset with a targets tensor and (image, label) samples
DISCOVERY_DATASETS: dict[str, Callable[..., Any]] = dict(mnist=datasets.MNIST, fashion_mnist=datasets.FashionMNIST)
NATIVE_28_DATASETS = ('mnist', 'fashion_mnist') # 28x28 images, resized when common.IMAGE_SIZE is different

# (training set, test set, benchmark set, training codes, test codes, benchmark codes, test positive size).
# The codes only exist for generated data (see vae.get_generated_datasets_from_vae).
DiscoveryDatasets = tuple[SimpleDataSet, SimpleDataSet, SimpleDataSet, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]

def get_datasets_for_discovery(experiment_type: int, add_noise: bool = False, dataset_name: str = 'mnist', null_class: int = 4,
                               positive_class: int = 9, max_training_size: int | None = None, max_test_size: int | None = None,
                               max_test_positives: int | None = None) -> DiscoveryDatasets:
    '''
    Parameters:
        experiment_type:
            1 - test data is only H1, no noise
            2 - test data is a mix of H0 and H1, no noise
        dataset_name: 'mnist' or 'fashion_mnist' (see DISCOVERY_DATASETS). Both have 28x28 grayscale images, resized to common.IMAGE_SIZE.
        null_class, positive_class: The original class labels used as the null (H0) and positive classes, e.g. 4 and 9 for MNIST digits,
                                    or 0 (T-shirt/top) and 6 (Shirt) for Fashion-MNIST.
        max_training_size, max_test_size: If set, only use (a random subset of) up to this many training (null) / test samples.
        max_test_positives: If set, keep all test nulls but only (a random subset of) up to this many test positives. Used for sparse-signal experiments.

    Returns:
        A Tuple of (training_set, test_set, benchmark_set, None, None, None, positive_size), the benchmark most likely used for training a
        "supervised" classifier (not to confuse with the likelihood-ratio benchmark). The Nones stand for the VAE codes, which only exist for
        generated data (see get_generated_datasets_from_vae).
            Dataset.data: 4-D tensor (batch size, channels, width, height). This is because nn.Conv2d expects input of this shape.
            Dataset.targets: 1-D tensor (target class)
    '''

    BENCHMARK_TRAINING_SIZE = 1000 # data used for training a *supervised* classifier for benchmark purposes

    needs_resize = dataset_name in NATIVE_28_DATASETS and common.IMAGE_SIZE != 28
    image_transform = get_image_torch_transform(common.IMAGE_SIZE if needs_resize else None)

    if add_noise:
        raise NotImplementedError("Adding noise was not yet implemented")

    ## Training data
    training_set_full = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=True, transform=image_transform, train=True) # Returns a torch.Tensor
    training_subset_index = (training_set_full.targets == null_class).nonzero().reshape(-1) # Get the indices of the null class, to ge pased to the random sampler (loader)
    training_subset_loader = torch.utils.data.DataLoader(dataset=training_set_full, batch_size=len(training_subset_index), shuffle=False, sampler=Data.SubsetRandomSampler(training_subset_index))
    training_subset_data, training_subset_targets = next(iter(training_subset_loader)) # We only need one iteration, as the loader has the size of the entire relevant sample

    assert len(training_subset_targets[(training_subset_targets!=null_class).nonzero().reshape(-1)])==0 # Avoid bugs in data loading. You're welcome hahaha

    training_subset_targets[(training_subset_targets==null_class).nonzero().reshape(-1)] = 0  # Set the targets' value to 0 (as this is our "null" class).

    # Separating training for Adadetect and benchmark
    benchmark_null_subset_data = training_subset_data[-BENCHMARK_TRAINING_SIZE:]
    benchmark_null_subset_targets = training_subset_targets[-BENCHMARK_TRAINING_SIZE:]

    # Notice that since we update training_subset_data itself, this MUST happen AFTER we already got the benchmark data.
    training_subset_data = training_subset_data[:-BENCHMARK_TRAINING_SIZE]
    training_subset_targets = training_subset_targets[:-BENCHMARK_TRAINING_SIZE]
    if max_training_size is not None: # The samples are already in random order, so we just take the first ones
        training_subset_data = training_subset_data[:max_training_size]
        training_subset_targets = training_subset_targets[:max_training_size]

    benchmark_positive_subset_index = (training_set_full.targets == positive_class).nonzero().reshape(-1)
    benchmark_positive_subset_loader = torch.utils.data.DataLoader(dataset=training_set_full, batch_size=len(benchmark_positive_subset_index), shuffle=False, sampler=Data.SubsetRandomSampler(benchmark_positive_subset_index))
    benchmark_positive_subset_data, benchmark_positive_subset_targets = next(iter(benchmark_positive_subset_loader))

    assert len(benchmark_positive_subset_targets[(benchmark_positive_subset_targets!=positive_class).nonzero().reshape(-1)])==0 # Avoid bugs in data loading. You're welcome hahaha

    benchmark_positive_subset_targets[(benchmark_positive_subset_targets==positive_class).nonzero().reshape(-1)] = 1  # Set the targets' value to 1 (as this is our "positive" class).

    benchmark_data = torch.cat([benchmark_null_subset_data, benchmark_positive_subset_data], dim=0)
    benchmark_targets = torch.cat([benchmark_null_subset_targets,benchmark_positive_subset_targets], dim=0)
    benchmark_set = SimpleDataSet(benchmark_data, benchmark_targets)

    training_set = SimpleDataSet(training_subset_data, training_subset_targets)

    ## Test data
    test_set_full = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=True, transform=image_transform, train=False)
    if experiment_type==1:
        test_subset_index = (test_set_full.targets == positive_class).nonzero().reshape(-1)
    elif experiment_type==2:
        test_subset_index = torch.logical_or(test_set_full.targets == null_class, test_set_full.targets == positive_class).nonzero().reshape(-1)
    else:
        raise NotImplementedError("Only 1,2 experiment types are supported")

    test_subset_loader = torch.utils.data.DataLoader(dataset=test_set_full, batch_size=len(test_subset_index), shuffle=False, sampler=Data.SubsetRandomSampler(test_subset_index))
    test_subset_data, test_subset_targets = next(iter(test_subset_loader))
    if max_test_size is not None: # The samples are already in random order, so we just take the first ones
        test_subset_data = test_subset_data[:max_test_size]
        test_subset_targets = test_subset_targets[:max_test_size]
    if max_test_positives is not None: # Keep all nulls, and only the first (random order) positives
        is_positive = test_subset_targets == positive_class
        keep = torch.logical_or(~is_positive, torch.cumsum(is_positive, dim=0) <= max_test_positives)
        test_subset_data = test_subset_data[keep]
        test_subset_targets = test_subset_targets[keep]
    positive_size = len((test_subset_targets==positive_class).nonzero().reshape(-1))
    test_subset_targets[(test_subset_targets==null_class).nonzero().reshape(-1)] = 0
    test_subset_targets[(test_subset_targets==positive_class).nonzero().reshape(-1)] = 1
    test_set = SimpleDataSet(test_subset_data, test_subset_targets)

    return training_set, test_set, benchmark_set, None, None, None, positive_size


class DiscoverySetSizes(TypedDict):
    '''How many nulls / positives each set has (see get_discovery_set_sizes).'''
    training_size: int # nulls only
    benchmark_null_size: int
    benchmark_positive_size: int
    test_null_size: int
    test_positive_size: int


def get_discovery_set_sizes(experiment_type: int, dataset_name: str = 'mnist', null_class: int = 4, positive_class: int = 9,
                            max_training_size: int | None = None, max_test_size: int | None = None,
                            max_test_positives: int | None = None) -> DiscoverySetSizes:
    '''
    The set sizes get_datasets_for_discovery builds for these options, out of the dataset's class counts, so generated data can mirror
    a real setting. Every size is fixed by the options, except the test set's mix of nulls and positives under max_test_size, which on
    real data is a random subset of the test samples. It is drawn the same way here (a random permutation of the candidates' labels,
    with the global torch RNG), so it varies between seeds like the real one.
    '''
    BENCHMARK_TRAINING_SIZE = 1000 # As in get_datasets_for_discovery

    training_targets = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=True, train=True).targets
    test_targets = DISCOVERY_DATASETS[dataset_name](root=common.DATA_ROOT, download=True, train=False).targets
    training_nulls = int((training_targets == null_class).sum())
    training_size = training_nulls - BENCHMARK_TRAINING_SIZE
    if max_training_size is not None:
        training_size = min(training_size, max_training_size)

    test_nulls = int((test_targets == null_class).sum()) if experiment_type == 2 else 0
    if experiment_type not in (1, 2):
        raise NotImplementedError("Only 1,2 experiment types are supported")
    test_positives = int((test_targets == positive_class).sum())
    if max_test_size is not None and max_test_size < test_nulls + test_positives:
        is_positive = torch.cat((torch.zeros(test_nulls, dtype=torch.bool), torch.ones(test_positives, dtype=torch.bool)))
        kept = is_positive[torch.randperm(len(is_positive))[:max_test_size]]
        test_positives, test_nulls = int(kept.sum()), int((~kept).sum())
    if max_test_positives is not None:
        test_positives = min(test_positives, max_test_positives)

    return DiscoverySetSizes(training_size=training_size, benchmark_null_size=min(BENCHMARK_TRAINING_SIZE, training_nulls),
                             benchmark_positive_size=int((training_targets == positive_class).sum()),
                             test_null_size=test_nulls, test_positive_size=test_positives)


## AdaDetect H0/H1 split

def clone_and_new_computation_graph(t: torch.Tensor, requires_grad: bool = True) -> torch.Tensor:
    '''
        Returns:
            A Tensor with the same data (copied) as `t`, on a new computation graph
    '''
    t2 = torch.detach(t).clone()
    if requires_grad:
        t2.requires_grad_()
    return t2


def get_synthetic_h0_h1(training_set: SimpleDataSet, test_set: SimpleDataSet, training_codes: torch.Tensor | None, test_codes: torch.Tensor | None
                        ) -> tuple[SimpleDataSet, SimpleDataSet, SimpleDataSet, int, torch.Tensor | None, torch.Tensor | None]:
    '''
    Splits the null training samples into H0 (first k samples, label 0) and a calibration part, which is mixed with the test samples
    into H1 (label 1). This is the AdaDetect setup: a classifier trained on H0 vs H1 scores the H1 samples.

    Parameters:
        Training and Test datasets. Each of the following form:
            Dataset.data: 4-D tensor (batch size, channels, width, height). This is because nn.Conv2d expects input of this shape.
            Dataset.targets: 1-D tensor (target class)
        training_codes, test_codes: The generator VAE codes of the samples (generated data only), or None.
    Returns:
        H0, H1, H1 with true target values (used for validation), K, H0 codes, H1 codes
    '''

    k = len(training_set)- len(test_set) # We'll try to make the knockoff part size the same as the test size
    k = k if (k > 500) else math.floor(len(training_set) / 3) # The original value of K might be very small
    original_training_data = training_set.data
    original_training_targets = training_set.targets

    # Create H0 set by *copying* the training set, and have it use a separate computation graph.
    h0_data = clone_and_new_computation_graph(original_training_data[:k])
    h0_codes = training_codes[:k] if training_codes is not None else None
    h0_targets = clone_and_new_computation_graph(original_training_targets[:k], requires_grad=False)
    h0_targets[:] = 0 # setting to "0" since this is the "null" class.

    h0_set = SimpleDataSet(h0_data, h0_targets)

    # Create H1 (mixed knockoffs and true test samples) and H1_true_targets sets by *copying* the data and have it use a separate computation graph
    h1_0_data = clone_and_new_computation_graph(original_training_data[k:])
    h1_0_codes = training_codes[k:] if training_codes is not None else None
    h1_0_targets = clone_and_new_computation_graph(original_training_targets[k:], requires_grad=False)
    h1_0_targets[:] = 1 # This is considered the "positive" class (even though this are knockoffs)

    # We want to keep the original targets of the knockoff part of H1, so we'll know what's knockoff and what's
    # real test data after shuffling the samples.
    h1_0_data_for_true_targets = clone_and_new_computation_graph(original_training_data[k:])
    h1_0_true_targets = clone_and_new_computation_graph(original_training_targets[k:], requires_grad=False)

    original_test_data = test_set.data
    original_test_targets = test_set.targets
    h1_1_data = clone_and_new_computation_graph(original_test_data)
    h1_1_codes = test_codes if test_codes is not None else None
    h1_1_targets = clone_and_new_computation_graph(original_test_targets, requires_grad=False)
    h1_1_targets[:] = 1 # This is also the "positive" class

    # We want to keep the original targets for the test data as well to estimate correctness (false
    # positives, true positives).
    h1_1_data_for_true_targets = clone_and_new_computation_graph(original_test_data)
    h1_1_true_targets = clone_and_new_computation_graph(original_test_targets, requires_grad=False)

    h1_data = torch.cat((h1_0_data, h1_1_data), 0)
    h1_codes = torch.cat((h1_0_codes, h1_1_codes)) if test_codes is not None else None # type: ignore[arg-type] # generated data has both codes
    h1_targets = torch.cat((h1_0_targets, h1_1_targets), 0)

    h1_set = SimpleDataSet(h1_data, h1_targets)

    h1_data_true = torch.cat((h1_0_data_for_true_targets, h1_1_data_for_true_targets), 0)
    h1_targets_true = torch.cat((h1_0_true_targets, h1_1_true_targets), 0)

    h1_set_with_true_targets = SimpleDataSet(h1_data_true, h1_targets_true)

    return h0_set, h1_set, h1_set_with_true_targets, k, h0_codes, h1_codes
