'''
Graph (Laplacian) scores over a latent space.

A kNN graph is built over the latent codes of H0 and H1. The H0 nodes are the known nulls, and each H1 sample is scored by how
weakly the graph ties it to them:
- fiedler: the Fiedler vector, i.e. the graph's best two-way (normalized) cut. Unsupervised: the labels are only used to choose its
  sign, so that H1 ranks above H0 on average. A baseline, as the cut is balanced and need not separate nulls from rare
  positives.
- hitting_time: the expected number of random-walk steps from the sample until it first reaches an H0 node. Only the nulls are
  anchored (h = 0 on H0), and the "+1" per step keeps the solution from being all zeros.
- label_spreading: H0 starts at "null" and H1 at "H1", and the labels diffuse over the graph (Zhou et al., 2004). Score = the
  "H1" share at the node. This is a graph-smoothed version of the kNN score.

All the scores are a symmetric function of the H1 set, so calibration and test samples are treated exactly the same, and knockoff
counting stays valid.
'''
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh
import torch
import torch.nn as nn
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.stats import rankdata
from sklearn.neighbors import kneighbors_graph

from .models import ScoreOutput

GraphMethod = Literal['fiedler', 'hitting_time', 'label_spreading']
GRAPH_METHODS: tuple[GraphMethod, ...] = ('fiedler', 'hitting_time', 'label_spreading')


def build_knn_graph(codes: np.ndarray, n_neighbors: int) -> sp.csr_matrix:
    '''
    Symmetric kNN graph: i and j are linked if either is among the other's n_neighbors nearest codes.
    Edge weight = exp(-d^2 / sigma^2), with sigma = the median distance to the linked neighbours.
    '''
    distances = kneighbors_graph(codes, n_neighbors, mode='distance', include_self=False)
    distances = distances.maximum(distances.T).tocsr() # Symmetric (union of the neighbour lists)
    sigma = np.median(distances.data)
    weights = distances.copy()
    weights.data = np.exp(-(distances.data / sigma) ** 2)
    return weights


def fiedler_vector(weights: sp.csr_matrix, regularization: float = 1e-3) -> tuple[np.ndarray, float]:
    '''
    The Fiedler vector of the normalized cut (Shi and Malik, 2000): the second-smallest solution of L v = lambda D v, with
    L = D - W. Computed as D^-1/2 u, with u the second-largest eigenvector of D^-1/2 W D^-1/2.

    To keep it defined when the graph has several components (where it would just mark one of them), every pair of nodes also
    gets a weak link of regularization * mean degree / n (Amini et al., 2013). It is never formed as a dense matrix.
    Returns: (the Fiedler vector, its eigenvalue lambda).
    '''
    n = weights.shape[0]
    link = regularization * weights.sum() / n / n
    degree = np.asarray(weights.sum(axis=1)).ravel() + link * n
    inv_sqrt_degree = 1 / np.sqrt(degree)

    def matvec(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x).ravel() * inv_sqrt_degree
        return inv_sqrt_degree * (weights @ x + link * x.sum())

    operator = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(0).standard_normal(n) # Fixed, so the result doesn't depend on (or draw from) a global RNG
    eigenvalues, eigenvectors = eigsh(operator, k=2, which='LA', v0=v0)
    second = np.argsort(eigenvalues)[0] # The largest eigenvector is the trivial sqrt(degree), with eigenvalue 1
    return inv_sqrt_degree * eigenvectors[:, second], 1 - eigenvalues[second]


def fiedler_score(weights: sp.csr_matrix, is_null: np.ndarray, regularization: float = 1e-3) -> np.ndarray:
    '''
    The Fiedler vector, with its sign chosen so that H1's mean rank is above H0's (Mann-Whitney): H1 differs from H0 only by its
    positives, so this points to the side the positives are on. Ranks, as the values' means are noisy: the vector's
    degree-weighted sum is 0, so every group's mean is close to 0, and a few large values decide its sign. The rule is symmetric
    in the H1 samples, so knockoff counting stays valid. With few (or no) positives the sign is close to a coin flip.
    '''
    vector, _ = fiedler_vector(weights, regularization)
    ranks = rankdata(vector)
    return vector if ranks[~is_null].mean() >= ranks[is_null].mean() else -vector


def hitting_time_to_nulls(weights: sp.csr_matrix, is_null: np.ndarray) -> np.ndarray:
    '''
    Expected random-walk steps until first reaching a null node: h = 0 on nulls, and h(i) = 1 + sum_j P(i,j) h(j) elsewhere,
    with P(i,j) = w_ij / d_i. Multiplying by d_i gives the linear system (D - W)_UU h_U = d_U over the free nodes U.
    Nodes in components without any null never reach one; they get the highest score (max finite hitting time + 1).
    '''
    degree = np.asarray(weights.sum(axis=1)).ravel()
    _, component = connected_components(weights, directed=False)
    reaches_null = np.isin(component, np.unique(component[is_null]))
    free = ~is_null & reaches_null

    laplacian_free = sp.diags(degree[free]) - weights[free][:, free]
    hitting_time = np.zeros(len(is_null))
    hitting_time[free] = spsolve(laplacian_free.tocsc(), degree[free])
    hitting_time[~reaches_null] = hitting_time[free].max() + 1 if free.any() else 1
    return hitting_time


def label_spreading_score(weights: sp.csr_matrix, is_null: np.ndarray, beta: float = 0.99) -> np.ndarray:
    '''
    Label spreading (Zhou et al., 2004): F = (I - beta S)^-1 Y, with S = D^-1/2 W D^-1/2 and Y the one-hot (null, H1) labels.
    beta sets how far labels spread (closer to 1 = further). Returns the H1 share F_H1 / (F_null + F_H1) at each node.
    '''
    degree = np.asarray(weights.sum(axis=1)).ravel()
    inv_sqrt_degree = sp.diags(1 / np.sqrt(degree))
    system = (sp.identity(len(degree)) - beta * inv_sqrt_degree @ weights @ inv_sqrt_degree).tocsc()
    labels = np.c_[is_null, ~is_null].astype(float)
    spread = spsolve(system, labels)
    return spread[:, 1] / spread.sum(axis=1)


def graph_scores(h0_codes: np.ndarray, h1_codes: np.ndarray, method: GraphMethod = 'hitting_time', n_neighbors: int = 50,
                 beta: float = 0.99) -> np.ndarray:
    '''
    Graph scores (see GRAPH_METHODS) of the H1 codes, in their given order, over one kNN graph of the H0 and H1 codes together.
    All the H1 codes must be given at once, since every score depends on the whole graph.
    '''
    all_codes = np.vstack((h0_codes, h1_codes))
    is_null = np.r_[np.ones(len(h0_codes), dtype=bool), np.zeros(len(h1_codes), dtype=bool)]
    weights = build_knn_graph(all_codes, n_neighbors)
    if method == 'fiedler':
        scores = fiedler_score(weights, is_null)
    elif method == 'hitting_time':
        scores = hitting_time_to_nulls(weights, is_null)
    elif method == 'label_spreading':
        scores = label_spreading_score(weights, is_null, beta)
    else:
        raise ValueError(F"Unknown graph method: {method}")
    return scores[~is_null]


class LatentGraphScoreModel():
    '''
    Scores samples with a graph score (see GRAPH_METHODS) over an encoder's latent space, anchored on the H0 codes.
    Called on all the H1 samples at once, since the graph is built over H0 + the samples given. perform_knockoffs scores in batches
    of common.get_scoring_batch_size() samples (4096 at 28x28), so with it this model is only right while H1 fits in one batch;
    otherwise, encode the H1 samples first and use graph_scores (as run_discovery does).
    '''
    def __init__(self, encoder: nn.Module, h0_codes: torch.Tensor, method: GraphMethod = 'hitting_time', n_neighbors: int = 10,
                 beta: float = 0.99) -> None:
        self.encoder = encoder
        self.h0_codes = h0_codes.detach().cpu().numpy()
        self.method = method
        self.n_neighbors = n_neighbors
        self.beta = beta

    def __call__(self, value: torch.Tensor) -> ScoreOutput:
        _, codes, _ = self.encoder(value) # The code (mean) - same as LatentKNNScoreModel
        h1_scores = torch.from_numpy(graph_scores(self.h0_codes, codes.detach().cpu().numpy(), self.method, self.n_neighbors, self.beta))
        # A 0s column first, to stand for the probability of the "null" class (same as the other score models)
        return None, torch.stack((torch.zeros_like(h1_scores), h1_scores), dim=1)

    def eval(self) -> Any:
        return self.encoder.eval()
