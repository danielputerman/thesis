'''
Knockoff counting: choosing the score threshold which keeps the estimated FDP below alpha, and the resulting discovery rates.
'''
from typing import TypedDict

import numpy as np
import pandas as pd
import torch

from . import common
from .data import SimpleDataSet
from .models import ScoreModel


class KnockoffResults(TypedDict):
    total_elements: int
    total_discoveries: int
    false_discoveries: int
    v: int
    fdp: float
    scores_df: pd.DataFrame
    lower_bound: int


class DiscoveryRates(TypedDict):
    fdr: float # percent
    tdr: float # percent


def perform_knockoffs(score_model: ScoreModel, h1_set: SimpleDataSet | torch.Tensor, h1_set_with_true_targets: SimpleDataSet,
                      l: int, m: int, alpha: float) -> KnockoffResults:
    '''
    h1_set can also be a tensor of codes (the likelihood-ratio benchmark): tensor.data is the tensor itself.

    Scores the H1 samples (l calibration nulls followed by m test samples), and finds the lowest score threshold for which
    the estimated FDP, ((v+1) / (l+1)) * (m / ktest), is at most alpha.

    Returns: dict(total_elements, total_discoveries, false_discoveries, v, fdp, scores_df, lower_bound)
    '''
    with torch.no_grad():
        score_model.eval()
        # probability scores is a tensor of pairs (p(0), p(1)). Scored in batches, to fit large images in memory.
        probability_scores = torch.cat([score_model(batch.to(common.DEVICE))[1].cpu() for batch in h1_set.data.split(common.get_scoring_batch_size())])
    probability_of_discovery = probability_scores[:,1].numpy() # We only care about the probability of a discovery (p(1))
    return count_knockoffs(probability_of_discovery, h1_set_with_true_targets.targets.numpy(), l, m, alpha)


def count_knockoffs(scores: np.ndarray, truth: np.ndarray, l: int, m: int, alpha: float) -> KnockoffResults:
    '''
    Knockoff counting on given scores of the H1 samples (l calibration nulls followed by m test samples, in that order), e.g.
    scores saved by an earlier run. See perform_knockoffs.
    '''
    scores_df = pd.DataFrame({'score': scores, 'is_test': np.concatenate((np.repeat(0, l),np.repeat(1,m))),'truth':truth})
    scores_df.sort_values(by=['score'], inplace=True, ascending=True)

    fdp: float = 10 # a value which is definitely bigger than alpha

    # We only use the first position of each distinct score as a lower bound, so samples with tied scores are always either all in or all out
    # of the window. Otherwise the (arbitrary) sort order of tied calibration and test samples would decide which of them count as discoveries.
    sorted_scores = scores_df['score'].values
    distinct_score_lower_bounds = np.unique(np.searchsorted(sorted_scores, sorted_scores, side='left'))

    for lower_bound in distinct_score_lower_bounds:
        scores_window_df = scores_df[lower_bound:] # get the subset of the samples we want to test with.
        ktest = len(scores_window_df[scores_window_df['is_test']==1]) # This is the "moving" k, which changes as we move the lower score bound.
        v = len(scores_window_df[scores_window_df['is_test']==0]) # The count of false discoveries that we know of (i.e., training samples)
        try:
            fdp = ((v+1) / (l+1)) * (m / ktest)
        except ZeroDivisionError:
            fdp = 99999
            break

        if fdp<=alpha:
            break

    if fdp > alpha:
        # No threshold reached fdp <= alpha, so there are no discoveries. Without this, the last (highest-score) window tried
        # would be reported as discoveries. fdp and v are kept as diagnostics of that last window.
        lower_bound = len(scores_df)
        scores_window_df = scores_df[lower_bound:]
        ktest = 0

    total_elements = len(scores_window_df)
    total_discoveries = ktest
    false_discoveries = len(scores_window_df[(scores_window_df['is_test']==1) & (scores_window_df['truth']==0)])

    return KnockoffResults(total_elements=total_elements, total_discoveries=total_discoveries,false_discoveries=false_discoveries,v=v,fdp=fdp, scores_df=scores_df, lower_bound=lower_bound)


def calc_discovery_rates(total_discoveries: int, false_discoveries: int, positive_size: int | None) -> DiscoveryRates:
    '''Returns: dict(fdr, tdr) in percent.'''
    if total_discoveries==0 or positive_size is None:
        return DiscoveryRates(fdr=0,tdr=0)

    fdr = 100 * false_discoveries / total_discoveries
    tdr = 100 * (total_discoveries-false_discoveries) / positive_size
    return DiscoveryRates(fdr=fdr, tdr=tdr)
