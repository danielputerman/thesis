'''
Post-hoc analysis of finished runs, out of their saved score CSVs (no rerunning needed).

AUC uses the true labels, so it is a diagnostic only - it is never part of a discovery method.
'''
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# Score CSV suffix -> method name (as in the results CSV)
SCORE_FILES = {'adadetect': 'AdaDetect', 'supervised-cnn': 'Supervised CNN', 'vae-detect-knn': 'VAE Detect'}


def get_test_roc(scores_df, max_fpr=0.05):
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


def get_runs_auc(results_dir, max_fpr=0.05):
    '''
    AUC (and ROC) for every run and method in results_dir, out of the {experiment_id}-{method}-scores.csv files.
    Returns: DataFrame with columns experiment_id, seed, method, auc, partial_auc, fpr, tpr (fpr/tpr are arrays)
    '''
    rows = []
    for suffix, method in SCORE_FILES.items():
        for path in sorted(glob.glob(os.path.join(results_dir, F"*-{suffix}-scores.csv"))):
            experiment_id = os.path.basename(path)[:-len(F"-{suffix}-scores.csv")]
            seed = int(re.match(r'\d+-(\d+)-', experiment_id).group(1)) # experiment_id is {type}-{seed}-{timestamp}
            auc, partial_auc, fpr, tpr = get_test_roc(pd.read_csv(path, index_col=0), max_fpr)
            rows.append(dict(experiment_id=experiment_id, seed=seed, method=method, auc=auc, partial_auc=partial_auc, fpr=fpr, tpr=tpr))
    return pd.DataFrame(rows).sort_values(['method', 'seed']).reset_index(drop=True)


def get_mean_roc(fprs, tprs, grid=np.linspace(0, 1, 201)):
    '''Mean ROC over runs, with the TPR of each run interpolated on a common FPR grid. Returns: (grid, mean tpr, min tpr, max tpr)'''
    interpolated = np.array([np.interp(grid, fpr, tpr) for fpr, tpr in zip(fprs, tprs)])
    interpolated[:, 0] = 0
    return grid, interpolated.mean(axis=0), interpolated.min(axis=0), interpolated.max(axis=0)
