import numpy as np
from pce import heat_1d_midpoint, legendre_pce_1d


def test_pce_matches_monte_carlo_for_uncertain_conductivity():
    # k(xi) = 2.0 + 0.6 * xi, xi ~ Uniform[-1, 1]
    model = lambda xi: heat_1d_midpoint(2.0 + 0.6 * xi, q_source=8.0, L=1.0)
    _, pce_mean, pce_var = legendre_pce_1d(model, p_order=6, n_quad=12)

    rng = np.random.default_rng(17)
    samples = np.array([model(xi) for xi in rng.uniform(-1.0, 1.0, size=50000)])
    mc_mean = float(np.mean(samples))
    mc_var = float(np.var(samples))

    assert abs(pce_mean - mc_mean) < 2e-3
    assert abs(pce_var - mc_var) < 2e-3
