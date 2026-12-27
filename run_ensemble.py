'''
Deep-ensemble scores out of saved member scores (no training): each member is a model with different starting weights (see
run_convae_members.py and run_mixture_vae.py --model-seed-offset), whose scores of the H1 samples were saved by knockoff counting.

For each score and seed:
- rank mean: each member's scores are turned into normalized ranks within H1 (rank / number of H1 samples; scales differ between
  members), and averaged over the members. The ranks are over all the H1 samples together, so calibration and test samples are
  treated the same, and the ensemble score stays exchangeable, as knockoff counting needs.
- raw mean (scores given with --raw-mean only, e.g. log-odds, which share a scale between members): the members' scores averaged.
- disagreement: the standard deviation of the members' normalized ranks of each sample, as a score of its own.
Each is counted with knockoff counting, and summarized next to the members. Writes ensemble-results.csv to --output-dir.

Example (ConvAE kNN and hitting time, 5 members):
    python run_ensemble.py --seeds 0 1 --members results/ensemble-sparse/convae-init{0,100,200,300,400} \\
        --scores "ConvAE kNN={seed}-convae-knn-scores.csv" "ConvAE hitting time={seed}-convae-hitting-time-scores.csv" \\
        --output-dir results/ensemble-sparse
'''
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from discovery.knockoffs import count_knockoffs
from run_graph_scores import summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--members', nargs='+', required=True, help="The members' output directories")
    parser.add_argument('--scores', nargs='+', required=True,
                        help='NAME=FILE pairs: a score name, and its score file in each member directory ({seed} is replaced by the seed)')
    parser.add_argument('--raw-mean', nargs='*', default=[], help='Score names whose raw scores are also averaged (one scale for all members)')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--output-file', default='ensemble-results.csv')
    return parser.parse_args()


def load_scores(path: str) -> pd.DataFrame:
    '''A saved scores file, back in the H1 order (l calibration nulls followed by m test samples).'''
    scores = pd.read_csv(path, index_col=0).sort_index()
    is_test = scores['is_test'].values
    assert (np.diff(is_test) >= 0).all(), F"{path}: calibration samples don't all come before the test samples"
    return scores


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for name_and_file in args.scores:
        name, file_pattern = name_and_file.split('=', 1)
        for seed in args.seeds:
            members = [load_scores(os.path.join(member, file_pattern.format(seed=seed))) for member in args.members]
            truth, is_test = members[0]['truth'].values, members[0]['is_test'].values
            assert all((member['truth'].values == truth).all() and (member['is_test'].values == is_test).all() for member in members), \
                F"{name}, seed {seed}: the members' samples differ"
            l, m = int((is_test == 0).sum()), int((is_test == 1).sum())
            positives = int(truth[is_test == 1].sum())

            def add_row(method: str, scores: np.ndarray, member: str) -> None:
                row = summarize(method, seed, count_knockoffs(scores, truth, l, m, args.alpha), positives, args.alpha)
                rows.append(row | dict(score=name, kind=method, member=member))

            for member_dir, member in zip(args.members, members):
                add_row('member', member['score'].values, os.path.basename(member_dir))
            ranks = np.stack([rankdata(member['score'].values) / len(truth) for member in members])
            add_row('rank mean', ranks.mean(0), 'ensemble')
            if name in args.raw_mean:
                add_row('raw mean', np.stack([member['score'].values for member in members]).mean(0), 'ensemble')
            add_row('disagreement', ranks.std(0), 'ensemble')

    results = pd.DataFrame(rows)
    results['method'] = results['score'] + ' ' + results['kind']
    results.to_csv(os.path.join(args.output_dir, args.output_file), index=False)
    pd.set_option('display.width', 200)
    print(results[['seed', 'score', 'kind', 'member', 'discoveries', 'false_discoveries', 'tdr', 'auc', 'partial_auc_fdr']]
          .round(3).to_string(index=False))


if __name__ == '__main__':
    main()
