'''
Do ConvAE hitting time and the DINOv2 bags find the same positives on sparse? Descriptive only: it uses the truth labels, and sets nothing.

Per seed, each method's found positives = its 40 top-scored test positives (the same number for every method, so the overlap doesn't
depend on how many discoveries each makes), and also its actual true discoveries. Overlap = the shared share of the 40, and the
Jaccard index of the discoveries. References on the same data: the bag scorer trained twice (another random seed), the bags against
the held-out-loss bags, and ConvAE hitting time against ConvAE kNN. Chance is 40 / 100.

Example:
    PYTHONPATH=<dir with timm> python positive_overlap.py --baselines-dir <dir> --cache-dir <dir> --data-root ../../../data
'''
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from density_ratio import seed_features
from discovery import common
from discovery.knockoffs import count_knockoffs
from encoder_diagnostic import load_seed_data, pretrained_feature_table
from mil_bags import DEFAULT, fit_mil, fit_seed

TOP = 40
PAIRS = [('ConvAE HT', 'Bags (held-out loss)'), ('ConvAE HT', 'Bags (pre-registered)'), ('ConvAE HT', 'DINOv2 HT'), ('ConvAE HT', 'ConvAE kNN'),
         ('Bags (pre-registered)', 'Bags (retrained)'), ('Bags (pre-registered)', 'Bags (held-out loss)'), ('Bags (pre-registered)', 'DINOv2 HT')]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 40)))
    parser.add_argument('--mrf-dir', default='results/graph-mrf')
    parser.add_argument('--baselines-dir', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--data-root', default='./data')
    return parser.parse_args()


def discovered(scores: np.ndarray, truth: np.ndarray, l: int) -> set[int]:
    '''The true discoveries (indices in H1).'''
    results = count_knockoffs(scores, truth, l, len(truth) - l, 0.1)
    window = results['scores_df'][results['lower_bound']:]
    return set(window.index[(window['is_test'] == 1) & (window['truth'] == 1)]) if results['total_discoveries'] else set()


def main() -> None:
    args = parse_args()
    common.DATA_ROOT = os.path.abspath(args.data_root)
    table = pretrained_feature_table('dinov2', 'fashion_mnist', (0, 6), os.path.join(args.cache_dir, 'dinov2-features.npz'))
    rows = []
    for seed in args.seeds:
        data = load_seed_data(seed, dict(dataset_name='fashion_mnist', null_class=0, positive_class=6, max_training_size=3000, max_test_size=None, max_test_positives=100))
        features = seed_features(['dinov2'], '', seed, {'h0': data.h0_set.data.detach(), 'h1': data.h1_set.data.detach()}, table)['dinov2']
        read = lambda name: pd.read_csv(os.path.join(args.baselines_dir, F"sparse-{seed}-{name}.csv"))['score'].values
        knn_path, = glob.glob(os.path.join(args.mrf_dir, 'baselines', 'convae', 'sparse', F"2-{seed}-*-vae-detect-knn-scores.csv"))
        rng_seed = fit_seed(seed, DEFAULT, -1)
        first, again = (fit_mil(DEFAULT, s, features['h0'], features['h1'], [features['h1']], None)[0][0] for s in (rng_seed, rng_seed ^ 1))
        scores = {'ConvAE HT': read('convae-ht'), 'DINOv2 HT': read('dinov2-ht'), 'Bags (held-out loss)': read('bags-loss'),
                  'Bags (pre-registered)': first, 'Bags (retrained)': again, 'ConvAE kNN': pd.read_csv(knn_path, index_col=0).sort_index()['score'].values}
        positives = np.flatnonzero(data.truth == 1)
        top = {name: set(positives[np.argsort(-values[positives], kind='stable')[:TOP]]) for name, values in scores.items()}
        found = {name: discovered(values, data.truth, data.l) for name, values in scores.items()}
        for a, b in PAIRS:
            union = found[a] | found[b]
            rows.append(dict(seed=seed, a=a, b=b, top_overlap=len(top[a] & top[b]) / TOP, spearman_positives=spearmanr(scores[a][positives], scores[b][positives])[0],
                             found_a=len(found[a]), found_b=len(found[b]), jaccard=len(found[a] & found[b]) / len(union) if union else np.nan))
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.mrf_dir, 'overlap.csv'), index=False, float_format='%.4g')
    print(frame.groupby(['a', 'b'], sort=False).mean().drop(columns='seed').round(3).to_string())


if __name__ == '__main__':
    main()
