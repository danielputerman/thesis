'''
Checks that get_discovery_set_sizes gives the set sizes get_datasets_for_discovery builds (real data), per setting.
In medium the number of test positives is random (a random test subset), so there only its distribution should match.
Usage: python composition_check.py [--data-root ./data]
'''
import argparse
import math
import os
import random
from typing import Any

import numpy as np
import torch

from discovery import common
from discovery.data import get_datasets_for_discovery, get_discovery_set_sizes

SETTINGS: dict[str, dict[str, Any]] = {
    'sparse': dict(max_training_size=3000, max_test_positives=100),
    'medium': dict(max_training_size=1000, max_test_size=500),
    'full': dict(max_training_size=5000),
}


def split(training: int, test_nulls: int, test_positives: int) -> dict[str, int]:
    test = test_nulls + test_positives
    k = training - test if training - test > 500 else math.floor(training / 3)
    return dict(h0=k, calibration=training - k, test_nulls=test_nulls, test_positives=test_positives)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', default='./data', help='Where the datasets are (or will be downloaded to)')
    common.DATA_ROOT = os.path.abspath(parser.parse_args().data_root)

    for name, options in SETTINGS.items():
        config: dict[str, Any] = dict(dataset_name='fashion_mnist', null_class=0, positive_class=6, **options)
        real_positives, generated_positives = [], []
        for seed in range(10 if name == 'medium' else 2):
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            training, test, benchmark, *_, positives = get_datasets_for_discovery(2, **config)
            real = split(len(training), int((test.targets == 0).sum()), positives)
            real.update(benchmark_nulls=int((benchmark.targets == 0).sum()), benchmark_positives=int((benchmark.targets == 1).sum()))
            torch.manual_seed(seed + 1000)
            sizes = get_discovery_set_sizes(2, **config)
            generated = split(sizes['training_size'], sizes['test_null_size'], sizes['test_positive_size'])
            generated.update(benchmark_nulls=sizes['benchmark_null_size'], benchmark_positives=sizes['benchmark_positive_size'])
            real_positives.append(real['test_positives']); generated_positives.append(generated['test_positives'])
            same = {key: real[key] == generated[key] for key in real}
            print(name, seed, 'real', real, '| generated', generated, '| differs in', [key for key, ok in same.items() if not ok])
        print(name, 'test positives real', real_positives, 'generated', generated_positives)


if __name__ == '__main__':
    main()
