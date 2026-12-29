'''
A Markov random field over the kNN graph of H0 and H1: every node has a hidden label (0 null, 1 positive), linked nodes favour equal
labels, and each sample can bring its own evidence. H0 nodes are clamped to null.

    P(x) ~ exp( sum_i theta_i x_i  +  J sum_(i,j) s_ij 1[x_i = x_j] ),   s_ij = w_ij / sqrt(d_i d_j)

theta_i is the prior log-odds plus the sample's log-likelihood ratio. A node's score is its posterior log-odds of being positive.
Log-odds and not probabilities, so scores near 0 or 1 don't tie. The graph and the inference treat all H1 samples alike.
'''
from itertools import product
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq


class MrfResult(NamedTuple):
    log_odds: np.ndarray # Of every free node, in their order
    sweeps: int
    change: float # Largest change of a message (or log-odds) in the last sweep
    converged: bool


def normalized_couplings(weights: sp.csr_matrix) -> sp.csr_matrix:
    '''s_ij = w_ij / sqrt(d_i d_j).'''
    inv_sqrt_degree = sp.diags(1 / np.sqrt(np.asarray(weights.sum(axis=1)).ravel()))
    return (inv_sqrt_degree @ weights @ inv_sqrt_degree).tocsr()


def free_problem(couplings: sp.csr_matrix, theta: np.ndarray, clamped: np.ndarray, strength: float) -> tuple[sp.csr_matrix, np.ndarray]:
    '''The model over the free nodes only: their pairwise couplings J s_ij, and their log-odds given the clamped (null) neighbours.'''
    free = ~clamped
    pull = strength * np.asarray(couplings[free][:, clamped].sum(axis=1)).ravel()
    return (strength * couplings[free][:, free]).tocsr(), theta[free] - pull


def belief_propagation(couplings: sp.csr_matrix, theta: np.ndarray, start: float = 0.0, damping: float = 0.5, tolerance: float = 1e-8,
                       max_sweeps: int = 2000) -> MrfResult:
    '''
    Loopy belief propagation on free nodes, in log-odds. The message i -> j is
        m_ij = log( (e^c e^b + 1) / (e^b + e^c) ),   c = J s_ij,   b = theta_i + sum of the messages into i, except j's
    which is 2 atanh( tanh(c / 2) tanh(b / 2) ). Exact on trees. start is the initial value of all messages, as a share of their
    largest value c (-1 = all null, 1 = all positive).
    '''
    edges = couplings.tocoo()
    source, target, strength = edges.row, edges.col, edges.data
    n = len(theta)
    # The position of every edge's reverse (j -> i): the edges sorted by (target, source)
    order = np.lexsort((target, source))
    source, target, strength = source[order], target[order], strength[order]
    reverse = np.lexsort((source, target))
    assert (source[reverse] == target).all() and (target[reverse] == source).all(), "The couplings aren't symmetric"
    half_tanh = np.tanh(strength / 2)
    messages = start * strength
    change, sweep = np.inf, 0
    while change > tolerance and sweep < max_sweeps:
        beliefs = theta + np.bincount(target, messages, n)
        cavity = beliefs[source] - messages[reverse]
        updated = 2 * np.arctanh(half_tanh * np.tanh(cavity / 2))
        change = float(np.abs(updated - messages).max()) if len(messages) else 0.0
        messages = damping * messages + (1 - damping) * updated
        sweep += 1
    return MrfResult(theta + np.bincount(target, messages, n), sweep, change, change <= tolerance)


def mean_field(couplings: sp.csr_matrix, theta: np.ndarray, damping: float = 0.5, tolerance: float = 1e-8, max_sweeps: int = 5000) -> MrfResult:
    '''Naive mean field: log-odds_i = theta_i + sum_j c_ij (2 q_j - 1). Used to check belief propagation.'''
    log_odds = theta.copy()
    change, sweep = np.inf, 0
    while change > tolerance and sweep < max_sweeps:
        updated = theta + couplings @ np.tanh(log_odds / 2) # 2 q - 1 = tanh(log-odds / 2)
        change = float(np.abs(updated - log_odds).max())
        log_odds = damping * log_odds + (1 - damping) * updated
        sweep += 1
    return MrfResult(log_odds, sweep, change, change <= tolerance)


def exact_log_odds(couplings: sp.csr_matrix, theta: np.ndarray) -> np.ndarray:
    '''Marginal log-odds by enumerating every labelling (small graphs only).'''
    dense = np.triu(couplings.toarray(), 1)
    states = np.array(list(product((0, 1), repeat=len(theta))))
    equal = states[:, :, None] == states[:, None, :]
    energy = states @ theta + (dense[None] * equal).sum((1, 2))
    p = np.exp(energy - energy.max())
    return np.array([np.log(p[states[:, i] == 1].sum()) - np.log(p[states[:, i] == 0].sum()) for i in range(len(theta))])


def mrf_log_odds(couplings: sp.csr_matrix, theta: np.ndarray, clamped: np.ndarray, strength: float) -> MrfResult:
    '''Posterior log-odds of the free nodes, by belief propagation. couplings are normalized_couplings of the whole graph.'''
    return belief_propagation(*free_problem(couplings, theta, clamped, strength))


def matched_field(couplings: sp.csr_matrix, llr: np.ndarray, clamped: np.ndarray, strength: float, positives: float) -> float:
    '''
    The common field h (theta_i = h + LLR_i) for which the free nodes' posterior probabilities sum to the given number of positives.
    With a coupling, h isn't the prior log-odds of a label: the null neighbours lower it further. The sum increases with h.
    '''
    def excess(field: float) -> float:
        problem = free_problem(couplings, field + llr, clamped, strength)
        return float((1 / (1 + np.exp(-belief_propagation(*problem, tolerance=1e-4).log_odds))).sum()) - positives
    return float(brentq(excess, -40, 40, xtol=0.01))
