'''Checks of discovery/mrf.py on tiny graphs. Run: python test_mrf.py'''
import numpy as np
import scipy.sparse as sp

from discovery.graph import build_knn_graph
from discovery.mrf import belief_propagation, exact_log_odds, free_problem, mean_field, normalized_couplings


def main() -> None:
    rng = np.random.default_rng(0)
    # Trees: belief propagation is exact
    for _ in range(20):
        n = 10
        dense = np.zeros((n, n))
        for i in range(1, n):
            j = rng.integers(i)
            dense[i, j] = dense[j, i] = rng.uniform(0.1, 3)
        theta = rng.normal(0, 2, n)
        result = belief_propagation(sp.csr_matrix(dense), theta)
        assert result.converged and np.allclose(result.log_odds, exact_log_odds(sp.csr_matrix(dense), theta), atol=1e-6)
    print('trees: belief propagation equals enumeration')
    # Loopy kNN graphs with clamped nodes: an approximation
    for strength in (1.0, 2.0, 4.0, 8.0):
        bp, mf, ranks = [], [], []
        for _ in range(20):
            codes = rng.normal(size=(24, 3))
            clamped = np.arange(24) < 11
            couplings, theta = free_problem(normalized_couplings(build_knn_graph(codes, 8)), rng.normal(-1, 2, 24), clamped, strength)
            exact, approximate = exact_log_odds(couplings, theta), belief_propagation(couplings, theta)
            assert approximate.converged
            bp.append(np.abs(approximate.log_odds - exact).max())
            mf.append(np.abs(mean_field(couplings, theta).log_odds - exact).max())
            ranks.append(np.corrcoef(np.argsort(np.argsort(exact)), np.argsort(np.argsort(approximate.log_odds)))[0, 1])
        print(F"loopy, J={strength:g}: largest log-odds error BP {max(bp):.4f}, mean field {max(mf):.4f}; lowest rank correlation of BP {min(ranks):.4f}")
    # Order of the nodes doesn't matter
    codes, theta = rng.normal(size=(60, 3)), rng.normal(size=60)
    order = rng.permutation(60)
    a = belief_propagation(4 * normalized_couplings(build_knn_graph(codes, 8)), theta).log_odds
    b = belief_propagation(4 * normalized_couplings(build_knn_graph(codes[order], 8)), theta[order]).log_odds
    assert np.allclose(a[order], b, atol=1e-6)
    print('symmetric in the samples')


if __name__ == '__main__':
    main()
