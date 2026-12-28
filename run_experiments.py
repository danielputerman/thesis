'''
Runs discovery experiments (AdaDetect, supervised CNN, VAE Detect) and appends the results to a CSV file.
For each experiment type and seed, a model checkpoint ({experiment_id}.pt), score CSVs and sample images are saved to the output directory.

VAE Detect scores each sample over the ConvAE's latent codes, by default with its hitting time: the expected number of random-walk
steps from the sample to a known null, over a graph linking each code to its 50 nearest codes. --vae-detect-score knn uses the
share of H1 samples among the 50 nearest codes instead, as in the results in results/convae-*.

The defaults are the thesis setup: Fashion-MNIST, T-shirts (class 0) as nulls and shirts (class 6) as positives.

Example (sparse signal):
    python run_experiments.py --max-training-size 3000 --max-test-positives 100 --seeds 0 1 \\
        --results-file experiments-results-fashion-mnist-sparse.csv

With --use-generative, the same command runs on generated images with the same set sizes, and adds the likelihood-ratio oracle.
Generated runs report the generator's epochs in the "Generator VAE num epochs" column (-1 for real data) and the oracle in the
"Benchmark LR" columns. The original simulation (MNIST 4s vs 9s, random set sizes) is:
    python run_experiments.py --use-generative --dataset mnist --null-class 4 --positive-class 9 --generated-set-sizes legacy
'''
import argparse
import os
from datetime import datetime, timezone

import matplotlib
import torch
matplotlib.use('Agg') # Only save figures, never show them

from discovery import common
from discovery.data import DISCOVERY_DATASETS
from discovery.vae import GENERATOR_COVARIANCES
from discovery.experiment import (GENERATED_SET_SIZES, RESULTS_HEADER, VAE_DETECT_SCORES, format_results_row_end, format_results_row_start,
                                  print_to_stdout_and_stream, run_discovery, save_discovery_models)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='fashion_mnist', choices=sorted(DISCOVERY_DATASETS),
                        help='Dataset to use (default: fashion_mnist). With --use-generative, the dataset the generator is trained on')
    parser.add_argument('--null-class', type=int, default=0, help='Original label of the null (H0) class (default: 0, T-shirt)')
    parser.add_argument('--positive-class', type=int, default=6, help='Original label of the positive (H1) class (default: 6, shirt)')
    parser.add_argument('--max-training-size', type=int, default=None, help='Use at most this many (random) null training samples')
    parser.add_argument('--max-test-size', type=int, default=None, help='Use at most this many (random) test samples')
    parser.add_argument('--max-test-positives', type=int, default=None, help='Keep all test nulls, but at most this many (random) test positives')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(30)), help='Seeds to run, per experiment type (default: 0..29)')
    parser.add_argument('--experiment-types', type=int, nargs='+', default=[2], choices=[1, 2],
                        help='1 - test data is only H1, 2 - test data is a mix of H0 and H1 (default: 2)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=0.1, help='Target FDR level')
    parser.add_argument('--results-file', default='experiments-results.csv', help='CSV file to append the results to (relative to --output-dir)')
    parser.add_argument('--use-generative', action='store_true',
                        help='Use generated images instead of real ones: a VAE is trained on the null and positive classes of --dataset, and new '
                             'images are decoded from codes sampled from its two latent normals. Adds the likelihood-ratio oracle ("Benchmark LR"): '
                             "the exact log likelihood ratio of those normals at each sample's code, the best score any method can reach")
    parser.add_argument('--generated-set-sizes', default='real', choices=GENERATED_SET_SIZES,
                        help="With --use-generative: 'real' (default) gives the generated sets the sizes the real data would have with the same "
                             "--max-* options, so a generated run mirrors a real setting; 'legacy' uses the original random sizes")
    parser.add_argument('--generator-covariance', default='shared', choices=GENERATOR_COVARIANCES,
                        help="With --use-generative: the generating normals share one covariance ('shared', default, the original), or each "
                             "class has its own ('per_class')")
    parser.add_argument('--latent-model', default='conv_ae', choices=['conv_ae', 'vae_fc'],
                        help="VAE Detect's latent space: convolutional autoencoder (default) or the fully connected VAE")
    parser.add_argument('--vae-detect-score', default='hitting_time', choices=VAE_DETECT_SCORES,
                        help="VAE Detect's score over the latent codes: 'hitting_time' (default), the expected random-walk steps to a "
                             "known null, or 'knn', the share of H1 samples among the nearest codes. The kNN scores are always saved")
    parser.add_argument('--n-neighbors', type=int, default=50, help='Neighbours of each code, for both VAE Detect scores (default: 50)')
    parser.add_argument('--latent-dim', type=int, default=32, help='ConvAE code size (vae_fc uses LATENT_DIM)')
    parser.add_argument('--image-size', type=int, default=28,
                        help='Image width and height (default: 28). MNIST / Fashion-MNIST are resized to it; ConvAE needs a multiple of 4')
    parser.add_argument('--supervised-batch-size', type=int, default=32,
                        help='Batch size of the supervised CNN benchmark (default: 32; the committed Fashion-MNIST results used 1)')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'],
                        help="Where models train: 'cpu' (default; the committed results were made on it), 'mps' (Apple GPU) or 'cuda'. "
                             'GPU results are close to, but not bit-identical with, CPU results')
    parser.add_argument('--data-root', default='./data', help='Where the datasets are (or will be downloaded to)')
    parser.add_argument('--output-dir', default='.', help='Where to write the results file, checkpoints, scores and images')
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve the data root before moving to the output directory, since all outputs are written to the current directory.
    common.DATA_ROOT = os.path.abspath(args.data_root)
    common.IMAGE_SIZE = args.image_size
    common.DEVICE = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    os.chdir(args.output_dir)

    data_config = dict(dataset_name=args.dataset, null_class=args.null_class, positive_class=args.positive_class,
                       max_training_size=args.max_training_size, max_test_size=args.max_test_size, max_test_positives=args.max_test_positives)

    with open(args.results_file, mode='at', encoding="utf-8") as results_stream:
        print_to_stdout_and_stream(RESULTS_HEADER, results_stream)

        for exp_type in args.experiment_types:
            for seed in args.seeds:
                exp_id = F"{exp_type}-{seed}-{datetime.now(timezone.utc).strftime('%Y-%m-%d-%H-%M-%S')}"
                # Print to know we started another discovery process
                print_to_stdout_and_stream(format_results_row_start(exp_id, exp_type, seed, args.batch_size), results_stream)

                discovery_results = run_discovery(seed, args.batch_size, exp_type, exp_id, alpha=args.alpha,
                                                  use_generative=args.use_generative, data_config=data_config,
                                                  latent_model=args.latent_model, latent_dim=args.latent_dim,
                                                  supervised_batch_size=args.supervised_batch_size,
                                                  vae_detect_score=args.vae_detect_score, knn_neighbors=args.n_neighbors,
                                                  generated_set_sizes=args.generated_set_sizes, generator_covariance=args.generator_covariance)

                print_to_stdout_and_stream(format_results_row_end(discovery_results), results_stream)
                save_discovery_models(discovery_results, F"{exp_id}.pt")

    print("*** All done! ***")


if __name__ == '__main__':
    main()
