'''
Post-hoc analysis of finished runs, out of their saved score CSVs (no rerunning needed).

AUC uses the true labels, so it is a diagnostic only - it is never part of a discovery method.
'''
import glob
import os
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# Score CSV suffix -> method name (as in the results CSV)
# 'VAE Detect' is the kNN score (the only VAE Detect score of the runs in results/convae-*), kept under that name for them
SCORE_FILES: dict[str, str] = {'adadetect': 'AdaDetect', 'supervised-cnn': 'Supervised CNN', 'vae-detect-knn': 'VAE Detect',
                               'vae-detect-hitting-time': 'VAE Detect (hitting time)',
                               # Generated data only: the exact log likelihood ratio of the generating latent normals
                               'benchmark-lr': 'Likelihood-ratio oracle',
                               # Graph scores over VAE Detect's latent space (see run_graph_scores.py)
                               'graph-hitting-time': 'Graph hitting_time', 'graph-fiedler': 'Graph fiedler',
                               'graph-label-spreading': 'Graph label_spreading'}


def get_fdr_max_fpr(test_positives: float, test_nulls: float, alpha: float) -> tuple[float, float]:
    '''
    The widest FPR range knockoff counting can reach at FDR level alpha. With false / (false + true) <= alpha, even when every
    test positive is discovered at most alpha / (1 - alpha) * test_positives test nulls may be among the discoveries.
    Returns: (max_fpr, max_test_nulls)
    '''
    max_test_nulls = alpha / (1 - alpha) * test_positives
    return min(max_test_nulls / test_nulls, 1.0), max_test_nulls


def get_test_roc(scores_df: pd.DataFrame, max_fpr: float = 0.05) -> tuple[float, float, np.ndarray, np.ndarray]:
    '''
    ROC of one run's scores, on the test samples only (calibration nulls are excluded): positives (truth 1) vs nulls (truth 0).
    The partial AUC only covers FPR <= max_fpr - the top of the ranking, which is what knockoff counting uses at small alpha.
    It is standardized (McClish), so 0.5 is chance and 1 is perfect, like the full AUC.
    Returns: (auc, partial auc, fpr, tpr)
    '''
    test_df = scores_df[scores_df['is_test'] == 1]
    truth, score = test_df['truth'].values == 1, test_df['score'].values
    fpr, tpr, _ = roc_curve(truth, score)
    return roc_auc_score(truth, score), roc_auc_score(truth, score, max_fpr=max_fpr), fpr, tpr


def get_runs_auc(results_dir: str, max_fpr: float = 0.05, alpha: float = 0.1) -> pd.DataFrame:
    '''
    AUC (and ROC) for every run and method in results_dir, out of the {experiment_id}-{method}-scores.csv files.
    partial_auc covers the fixed FPR <= max_fpr. partial_auc_fdr covers the setting's own range from get_fdr_max_fpr, with the
    test positive and null counts averaged over the setting's runs, so all runs of a setting share one range.
    Returns: DataFrame with columns experiment_id, seed, method, auc, partial_auc, test_positives, test_nulls, fdr_max_fpr,
             fdr_max_test_nulls, partial_auc_fdr, fpr, tpr (fpr/tpr are arrays)
    '''
    rows: list[dict] = []
    labels: list[tuple[np.ndarray, np.ndarray]] = [] # (truth, score) of each run's test samples
    for suffix, method in SCORE_FILES.items():
        for path in sorted(glob.glob(os.path.join(results_dir, F"*-{suffix}-scores.csv"))):
            experiment_id = os.path.basename(path)[:-len(F"-{suffix}-scores.csv")]
            seed_match = re.match(r'\d+-(\d+)-', experiment_id) # experiment_id is {type}-{seed}-{timestamp}
            assert seed_match is not None, F"Unexpected experiment id: {experiment_id}"
            seed = int(seed_match.group(1))
            scores_df = pd.read_csv(path, index_col=0)
            auc, partial_auc, fpr, tpr = get_test_roc(scores_df, max_fpr)
            test_df = scores_df[scores_df['is_test'] == 1]
            labels.append((test_df['truth'].values == 1, test_df['score'].values))
            rows.append(dict(experiment_id=experiment_id, seed=seed, method=method, auc=auc, partial_auc=partial_auc,
                             test_positives=int(labels[-1][0].sum()), test_nulls=int((~labels[-1][0]).sum()), fpr=fpr, tpr=tpr))
    runs = pd.DataFrame(rows)
    fdr_max_fpr, fdr_max_test_nulls = get_fdr_max_fpr(runs['test_positives'].mean(), runs['test_nulls'].mean(), alpha)
    runs['fdr_max_fpr'], runs['fdr_max_test_nulls'] = fdr_max_fpr, fdr_max_test_nulls
    runs['partial_auc_fdr'] = [roc_auc_score(truth, score, max_fpr=fdr_max_fpr) for truth, score in labels]
    return runs.sort_values(['method', 'seed']).reset_index(drop=True)


def get_mean_roc(fprs: Iterable[np.ndarray], tprs: Iterable[np.ndarray], grid: np.ndarray = np.linspace(0, 1, 201)
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''Mean ROC over runs, with the TPR of each run interpolated on a common FPR grid. Returns: (grid, mean tpr, min tpr, max tpr)'''
    interpolated = np.array([np.interp(grid, fpr, tpr) for fpr, tpr in zip(fprs, tprs)])
    interpolated[:, 0] = 0
    return grid, interpolated.mean(axis=0), interpolated.min(axis=0), interpolated.max(axis=0)
