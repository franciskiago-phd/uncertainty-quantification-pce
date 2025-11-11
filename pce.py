import numpy as np
from numpy.polynomial.legendre import legval, leggauss


def heat_1d_midpoint(k_val: float, q_source: float = 10.0, L: float = 1.0) -> float:
    """Exact analytical midpoint temperature for -(k T_x)_x = q with T(0)=T(L)=0."""
    # T(x) = (q / (2 k)) * x * (L - x) -> T(L/2) = q L^2 / (8 k)
    return float(q_source * (L ** 2) / (8.0 * k_val))


def legendre_pce_1d(model_fn, p_order: int = 5, n_quad: int = 12):
    xi_q, w_q = leggauss(n_quad)
    # Probability density on [-1, 1] is 1/2 -> scale weights by 0.5
    w_prob = 0.5 * w_q
    y_q = np.array([model_fn(xi) for xi in xi_q])

    coeffs = np.zeros(p_order + 1)
    for n in range(p_order + 1):
        c_arr = np.zeros(n + 1)
        c_arr[n] = 1.0
        Pn_vals = legval(xi_q, c_arr)
        norm_sq = 1.0 / (2.0 * n + 1.0)
        coeffs[n] = np.sum(w_prob * y_q * Pn_vals) / norm_sq

    mean = float(coeffs[0])
    var = float(sum((coeffs[n] ** 2) / (2.0 * n + 1.0) for n in range(1, p_order + 1)))
    return coeffs, mean, var
