"""
Noiseless BBOB-2013 benchmark functions (f1-f24) and problem-instance generation.

Every public ``bbob2013_*`` function shares the signature
``(x, x_opt, f_opt, seed) -> float``. The numerical kernels (``_*_core_jit``) are
compiled with Numba; when Numba is not installed the same kernels run as plain
Python, which is considerably slower but numerically equivalent.
"""

import math
from typing import Any, Callable, Dict, Tuple

import numpy as np
from numpy.linalg import qr

from benchmarking.optimization_problem import OptimizationProblem

try:
    from numba import jit
except ImportError:

    def jit(*args: Any, **kwargs: Any) -> Callable[[Callable], Callable]:
        """Return a no-op decorator that stands in for ``numba.jit``."""

        def decorator(func: Callable) -> Callable:
            return func

        return decorator


# Search domain shared by all BBOB functions.
DEFAULT_BOUNDS: Tuple[float, float] = (-5.0, 5.0)
DEFAULT_DIMENSION = 10


def generate_bbob_instance(dim: int, seed: int) -> Dict[str, Any]:
    """
    Generate a BBOB instance containing an optimal solution and its function value.

    Args:
        dim (int): The dimensionality of the problem.
        seed (int): Seed for the random number generator.

    Returns:
        dict: A dictionary with keys:
            - "x_opt" (np.ndarray): The optimal vector sampled uniformly from [-4, 4]^dim.
            - "f_opt" (float): The optimal function value, drawn from a Cauchy distribution
              (rounded to two decimals and clipped to ±1000).
    """
    rng = np.random.RandomState(seed)
    x_opt = rng.uniform(low=-4.0, high=4.0, size=(dim,))
    raw_cauchy = rng.standard_cauchy()
    f_opt = float(np.round(raw_cauchy, 2))
    if abs(f_opt) > 1000.0:
        f_opt = np.sign(f_opt) * 1000.0
    return {"x_opt": x_opt, "f_opt": f_opt}


def override_x_opt_if_required(
    problem_name: str,
    x_opt: np.ndarray,
    dim: int,
    seed: int,
) -> np.ndarray:
    """
    Override x_opt only for BBOB functions that explicitly define it.
    generate_bbob_instance must remain unchanged.

    Args:
        problem_name (str): Name of the BBOB function.
        x_opt (np.ndarray): Default optimum location of length D.
        dim (int): Problem dimension.
        seed (int): Seed of the problem instance.

    Returns:
        np.ndarray: Optimum location to use for the instance.
    """
    if problem_name == "bbob_2013_schwefel":
        rng = np.random.RandomState(seed)
        one_pm = rng.choice(np.array([-1.0, 1.0]), size=dim)
        return (4.2096874633 / 2.0) * one_pm

    if problem_name == "bbob_2013_lunacek_birastrigin":
        rng = np.random.RandomState(seed)
        one_pm = rng.choice(np.array([-1.0, 1.0]), size=dim)
        mu0 = 2.5
        return (mu0 / 2.0) * one_pm

    if problem_name == "bbob_2013_gallagher_21":
        rng = np.random.RandomState(seed)
        return rng.uniform(low=-3.92, high=3.92, size=dim)

    return x_opt


# ========================================================================
# JIT-Compiled Performance-Critical Functions
# ========================================================================


@jit(nopython=True, cache=True, fastmath=True)
def f_penalty_jit(x: np.ndarray) -> float:
    """
    JIT-compiled penalty function

    Compute a quadratic penalty for components of x outside the range [-5, 5].

    Args:
        x (np.ndarray): Input vector.

    Returns:
        float: Sum of squared violations max(0, |x_i| - 5)^2 for all components.
    """
    penalty = 0.0
    for i in range(len(x)):
        violation = max(0.0, abs(x[i]) - 5.0)
        penalty += violation * violation
    return penalty


# ========================================================================
# JIT-Compiled BBOB Function Cores (All Families)
# ========================================================================

# --- Family 1: Separable Functions (f1-f5) ---


@jit(nopython=True, cache=True, fastmath=True)
def _rastrigin_core_jit(x: np.ndarray, x_opt: np.ndarray, lam: np.ndarray) -> float:
    """
    JIT-optimized rastrigin (f3).

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        lam (np.ndarray): Diagonal of the scaling matrix Λ.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(x)
    y = x - x_opt

    # Inline T_osz
    z_temp = np.empty(D, dtype=np.float64)
    for i in range(D):
        xi = y[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0
        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0
        z_temp[i] = sgn * np.exp(
            x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat))
        )

    # Inline T_asy
    y2 = np.empty(D, dtype=np.float64)
    for i in range(D):
        if z_temp[i] > 0.0:
            exponent = 1.0 + 0.2 * (i / (D - 1)) * np.sqrt(z_temp[i])
            y2[i] = z_temp[i] ** exponent
        else:
            y2[i] = z_temp[i]

    z = lam * y2
    obj = 10.0 * (D - np.cos(2.0 * np.pi * z).sum()) + (z**2).sum()
    return obj


@jit(nopython=True, cache=True, fastmath=True)
def _buche_rastrigin_core_jit(x: np.ndarray, x_opt: np.ndarray, s: np.ndarray) -> float:
    """
    JIT-optimized buche_rastrigin (f4).

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        s (np.ndarray): Per-coordinate scaling factors.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(x)
    x_shifted = x - x_opt

    # Inline T_osz
    y = np.empty(D, dtype=np.float64)
    for i in range(D):
        xi = x_shifted[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0
        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0
        y[i] = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))

    z = s * y
    obj = 10.0 * (D - np.cos(2.0 * np.pi * z).sum()) + (z**2).sum()
    return obj


# --- Family 2: Low / moderate conditioning (f6-f9) ---


@jit(nopython=True, cache=True, fastmath=True)
def _attractive_sector_core_jit(z: np.ndarray, x_opt: np.ndarray) -> float:
    """
    JIT-optimized attractive_sector (f6).

    Args:
        z (np.ndarray): Transformed input vector.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    s = np.where(z * x_opt > 0.0, 100.0, 1.0)
    inner = ((s * z) ** 2).sum()
    u = inner**0.9
    # Inline T_osz for single value
    if u != 0.0:
        x_hat = np.log(np.abs(u))
    else:
        x_hat = 0.0
    if u > 0.0:
        c1, c2, sgn = 10.0, 7.9, 1.0
    elif u < 0.0:
        c1, c2, sgn = 5.5, 3.1, -1.0
    else:
        c1 = c2 = sgn = 0.0
    t_val = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))
    return t_val


@jit(nopython=True, cache=True, fastmath=True)
def _step_ellipsoidal_core_jit(
    zhat: np.ndarray, Q: np.ndarray, weights: np.ndarray
) -> float:
    """
    JIT-optimized step_ellipsoidal (f7).

    Args:
        zhat (np.ndarray): Scaled and rotated input vector.
        Q (np.ndarray): Second orthonormal rotation matrix (D x D).
        weights (np.ndarray): Per-coordinate weights.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(zhat)
    abs_zhat = np.abs(zhat)
    ztilde = np.empty(D, dtype=np.float64)

    for i in range(D):
        if abs_zhat[i] > 0.5:
            ztilde[i] = np.floor(0.5 + zhat[i])
        else:
            ztilde[i] = np.floor(0.5 + 10.0 * zhat[i]) / 10.0

    z = Q.dot(ztilde)
    core = (weights * (z**2)).sum()
    first_term = abs(zhat[0]) / 1e4 if D >= 1 else 0.0
    return 0.1 * max(first_term, core)


@jit(nopython=True, cache=True, fastmath=True)
def _rosenbrock_core_jit(z: np.ndarray) -> float:
    """
    JIT-optimized rosenbrock (f8, f9).

    Args:
        z (np.ndarray): Transformed input vector.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    diff = (z[:-1] ** 2) - z[1:]
    obj = (100.0 * (diff**2) + (z[:-1] - 1.0) ** 2).sum()
    return obj


# --- Family 3: High conditioning, unimodal (f10-f14) ---


@jit(nopython=True, cache=True, fastmath=True)
def _ellipsoidal_rotated_core_jit(y: np.ndarray, weights: np.ndarray) -> float:
    """
    JIT-optimized ellipsoidal_rotated (f10).

    Args:
        y (np.ndarray): Rotated and shifted input vector.
        weights (np.ndarray): Per-coordinate weights.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(y)
    # Inline T_osz
    z = np.empty(D, dtype=np.float64)
    for i in range(D):
        xi = y[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0
        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0
        z[i] = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))

    return (weights * (z**2)).sum()


@jit(nopython=True, cache=True, fastmath=True)
def _discus_core_jit(y: np.ndarray) -> float:
    """
    JIT-optimized discus (f11).

    Args:
        y (np.ndarray): Rotated and shifted input vector.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(y)
    # Inline T_osz
    z = np.empty(D, dtype=np.float64)
    for i in range(D):
        xi = y[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0
        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0
        z[i] = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))

    obj = 1e6 * (z[0] ** 2) + (z[1:] ** 2).sum()
    return obj


@jit(nopython=True, cache=True, fastmath=True)
def _bent_cigar_core_jit(y: np.ndarray, R: np.ndarray) -> float:
    """
    JIT-optimized bent_cigar (f12).

    Args:
        y (np.ndarray): Rotated and shifted input vector.
        R (np.ndarray): First orthonormal rotation matrix (D x D).

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(y)
    # Inline T_asy
    y2 = np.empty(D, dtype=np.float64)
    for i in range(D):
        if y[i] > 0.0:
            exponent = 1.0 + 0.5 * (i / (D - 1)) * np.sqrt(y[i])
            y2[i] = y[i] ** exponent
        else:
            y2[i] = y[i]

    z = R.dot(y2)
    obj = (z[0] ** 2) + 1e6 * (z[1:] ** 2).sum()
    return obj


@jit(nopython=True, cache=True, fastmath=True)
def _sharp_ridge_core_jit(z: np.ndarray) -> float:
    """
    JIT-optimized sharp_ridge (f13).

    Args:
        z (np.ndarray): Transformed input vector.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    tail_norm = np.sqrt((z[1:] ** 2).sum())
    obj = (z[0] ** 2) + 100.0 * tail_norm
    return obj


@jit(nopython=True, cache=True, fastmath=True)
def _different_powers_core_jit(z: np.ndarray, exponents: np.ndarray) -> float:
    """
    JIT-optimized different_powers (f14).

    Args:
        z (np.ndarray): Transformed input vector.
        exponents (np.ndarray): Per-coordinate exponents.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    powered = np.abs(z) ** exponents
    sum_val = powered.sum()
    obj = np.sqrt(sum_val)
    return obj


# --- Family 4: Multimodal, adequate global structure (f15-f19) ---


@jit(nopython=True, cache=True, fastmath=True)
def _rastrigin_rotated_core_jit(
    x: np.ndarray, x_opt: np.ndarray, R: np.ndarray, Q: np.ndarray, lam: np.ndarray
) -> float:
    """
    JIT-optimized rastrigin_rotated (f15).

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        R (np.ndarray): First orthonormal rotation matrix (D x D).
        Q (np.ndarray): Second orthonormal rotation matrix (D x D).
        lam (np.ndarray): Diagonal of the scaling matrix Λ.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(x)
    y = R.dot(x - x_opt)

    # Inline T_osz
    z = np.empty(D, dtype=np.float64)
    for i in range(D):
        xi = y[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0
        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0
        z[i] = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))

    # Inline T_asy
    y2 = np.empty(D, dtype=np.float64)
    for i in range(D):
        if z[i] > 0.0:
            exponent = 1.0 + 0.2 * (i / (D - 1)) * np.sqrt(z[i])
            y2[i] = z[i] ** exponent
        else:
            y2[i] = z[i]

    y3 = Q.dot(y2)
    y4 = lam * y3
    z_final = R.dot(y4)

    obj = 10.0 * (D - np.cos(2.0 * np.pi * z_final).sum()) + (z_final**2).sum()
    return obj


@jit(nopython=True, cache=True, fastmath=True)
def _weierstrass_core_jit(z: np.ndarray, f0: float, pen: float) -> float:
    """
    JIT-optimized weierstrass (f16).

    Args:
        z (np.ndarray): Transformed input vector.
        f0 (float): Constant that normalizes the inner sum at the optimum.
        pen (float): Boundary penalty at the original point.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(z)
    inner = 0.0
    for i in range(D):
        for k in range(12):
            a_k = 0.5**k
            b_k = 3.0**k
            inner += a_k * np.cos(2.0 * np.pi * b_k * (z[i] + 0.5))
    inner_mean = inner / float(D)
    core = inner_mean - f0
    return 10.0 * (core**3) + (10.0 / float(D)) * pen


@jit(nopython=True, cache=True, fastmath=True)
def _schaffers_f7_core_jit(z: np.ndarray, pen: float) -> float:
    """
    JIT-optimized schaffers_f7 (f17, f18).

    Args:
        z (np.ndarray): Transformed input vector.
        pen (float): Boundary penalty at the original point.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(z)
    s = np.sqrt(z[:-1] ** 2 + z[1:] ** 2)
    sqrt_s = np.sqrt(s)
    term = sqrt_s + sqrt_s * (np.sin(50.0 * (s**0.2)) ** 2)
    mean_term = term.sum() / float(D - 1)
    return (mean_term**2) + 10.0 * pen


@jit(nopython=True, cache=True, fastmath=True)
def _griewank_rosenbrock_core_jit(z: np.ndarray) -> float:
    """
    JIT-optimized griewank_rosenbrock (f19).

    Args:
        z (np.ndarray): Transformed input vector.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(z)
    s = 100.0 * ((z[:-1] ** 2 - z[1:]) ** 2) + (z[:-1] - 1.0) ** 2
    core = (s / 4000.0 - np.cos(s)).sum()
    return (10.0 / float(D - 1)) * core + 10.0


# --- Family 5: Multimodal, weak global structure (f20-f24) ---


@jit(nopython=True, cache=True, fastmath=True)
def _schwefel_core_jit(
    x_hat: np.ndarray, two_abs_xopt: np.ndarray, lam: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized z_hat build for schwefel (f20).

    Args:
        x_hat (np.ndarray): Sign-adjusted input vector, 2 * sign(x_opt) * x.
        two_abs_xopt (np.ndarray): Vector 2 * |x_opt|.
        lam (np.ndarray): Diagonal of the scaling matrix Λ.

    Returns:
        np.ndarray: Transformed vector z.
    """
    D = len(x_hat)
    z_hat = np.empty(D, dtype=np.float64)
    z_hat[0] = x_hat[0]
    for i in range(D - 1):
        z_hat[i + 1] = x_hat[i + 1] + 0.25 * (x_hat[i] - two_abs_xopt[i])
    z = 100.0 * (lam * (z_hat - two_abs_xopt) + two_abs_xopt)
    return z


@jit(nopython=True, cache=True, fastmath=True)
def _gallagher_peaks_jit(
    x: np.ndarray,
    y: np.ndarray,
    R: np.ndarray,
    w: np.ndarray,
    cdiags: np.ndarray,
    D: int,
    n_peaks: int,
) -> float:
    """
    JIT-optimized peak finding for gallagher (f21, f22).

    Args:
        x (np.ndarray): Input vector of length D.
        y (np.ndarray): Peak locations, one row per peak.
        R (np.ndarray): First orthonormal rotation matrix (D x D).
        w (np.ndarray): Peak weights.
        cdiags (np.ndarray): Diagonals of the peak matrices C_i, one row per peak.
        D (int): Problem dimension.
        n_peaks (int): Number of peaks.

    Returns:
        float: Largest weighted peak value at x.
    """
    best = -np.inf
    for i in range(n_peaks):
        diff = x - y[i, :]
        u = R.dot(diff)
        quad = (cdiags[i, :] * (u**2)).sum()
        val = w[i] * np.exp(-quad / (2.0 * float(D)))
        if val > best:
            best = val
    return best


@jit(nopython=True, cache=True, fastmath=True)
def _katsuura_core_jit(z: np.ndarray) -> float:
    """
    JIT-optimized katsuura (f23).

    Args:
        z (np.ndarray): Transformed input vector.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    D = len(z)
    prod_val = 1.0
    for i in range(D):
        inner = 0.0
        for j in range(1, 33):
            pow2 = 2.0**j
            v = pow2 * z[i]
            frac = np.abs(v - np.round(v)) / pow2
            inner += frac
        prod_val *= 1.0 + (i + 1.0) * inner
    exponent = 10.0 / (float(D) ** 1.2)
    return (10.0 / (float(D) ** 2)) * (prod_val**exponent) - (10.0 / (float(D) ** 2))


@jit(nopython=True, cache=True, fastmath=True)
def _lunacek_birastrigin_core_jit(
    x_hat: np.ndarray, z: np.ndarray, mu0: float, mu1: float, d: float, s: float, D: int
) -> float:
    """
    JIT-optimized lunacek_birastrigin (f24).

    Args:
        x_hat (np.ndarray): Sign-adjusted input vector, 2 * sign(x_opt) * x.
        z (np.ndarray): Transformed input vector.
        mu0 (float): Center of the first funnel.
        mu1 (float): Center of the second funnel.
        d (float): Depth offset of the second funnel.
        s (float): Curvature of the second funnel.
        D (int): Problem dimension.

    Returns:
        float: Function value, excluding f_opt and any term added by the caller.
    """
    term1 = ((x_hat - mu0) ** 2).sum()
    term2 = d * float(D) + s * ((x_hat - mu1) ** 2).sum()
    funnel = min(term1, term2)
    ras = 10.0 * (float(D) - np.cos(2.0 * np.pi * z).sum())
    return funnel + ras


@jit(nopython=True, cache=True, fastmath=True)
def T_osz_jit(x: np.ndarray) -> np.ndarray:
    """
    JIT-compiled oscillatory transformation

    Apply the oscillatory transformation T_osz to each component of x.
    The transform introduces nonlinearity via sine perturbations on the log scale.

    Args:
        x (np.ndarray): Input vector.

    Returns:
        np.ndarray: Transformed vector of the same shape as x.
    """
    z = np.empty_like(x)
    for i in range(len(x)):
        xi = x[i]
        if xi != 0.0:
            x_hat = np.log(np.abs(xi))
        else:
            x_hat = 0.0

        if xi > 0.0:
            c1, c2, sgn = 10.0, 7.9, 1.0
        elif xi < 0.0:
            c1, c2, sgn = 5.5, 3.1, -1.0
        else:
            c1 = c2 = sgn = 0.0

        z[i] = sgn * np.exp(x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat)))

    return z


@jit(nopython=True, cache=True, fastmath=True)
def T_asy_jit(x: np.ndarray, beta: float = 0.2) -> np.ndarray:
    """
    JIT-compiled asymmetric transformation

    Apply the asymmetric transformation T_asy to the input vector.
    Positive components are raised to a power that increases linearly with their index.

    Args:
        x (np.ndarray): Input vector.
        beta (float, optional): Asymmetry parameter. Defaults to 0.2.

    Returns:
        np.ndarray: Transformed vector with the same shape as x.
    """
    dim = len(x)
    z = np.empty_like(x)
    for i in range(dim):
        if x[i] > 0.0:
            exponent = 1.0 + beta * (i / (dim - 1)) * np.sqrt(x[i])
            z[i] = x[i] ** exponent
        else:
            z[i] = x[i]
    return z


# ========================================================================
# Public API Functions
# ========================================================================


def f_penalty(x: np.ndarray) -> float:
    """
    Compute a quadratic penalty for components of x outside the range [-5, 5].

    Args:
        x (np.ndarray): Input vector.

    Returns:
        float: Sum of squared violations max(0, |x_i| - 5)^2 for all components.
    """
    return f_penalty_jit(x)


def generate_rotation_matrix(dim: int, seed: int = None) -> np.ndarray:
    """
    Create a random orthonormal rotation matrix of size (dim x dim).

    Args:
        dim (int): Dimension of the square matrix.
        seed (int, optional): Seed for the random number generator. Defaults to None.

    Returns:
        np.ndarray: A dim-by-dim orthonormal rotation matrix.
    """
    rng = np.random.RandomState(seed)
    A = rng.normal(size=(dim, dim))
    Q, _ = qr(A)
    return Q


def T_osz(x: np.ndarray) -> np.ndarray:
    """
    Apply the oscillatory transformation T_osz to each component of x.

    The transform introduces nonlinearity via sine perturbations on the log scale.

    Args:
        x (np.ndarray): Input vector.

    Returns:
        np.ndarray: Transformed vector of the same shape as x.
    """
    return T_osz_jit(x)


def T_asy(x: np.ndarray, beta: float = 0.2) -> np.ndarray:
    """
    Apply the asymmetric transformation T_asy to the input vector.

    Positive components are raised to a power that increases linearly with their index.

    Args:
        x (np.ndarray): Input vector.
        beta (float, optional): Asymmetry parameter. Defaults to 0.2.

    Returns:
        np.ndarray: Transformed vector with the same shape as x.
    """
    return T_asy_jit(x, beta)


def _lambda_diag(alpha: float, dim: int) -> np.ndarray:
    """
    Build the diagonal entries of the BBOB scaling matrix Λ_alpha.

    For dim >= 2, the i-th diagonal entry is:
        λ_i = alpha^(0.5 * (i)/(dim-1))   for i=0..dim-1
    which corresponds to α^{1/2 * (i-1)/(D-1)} with 1-based indexing.

    For dim == 1, Λ_alpha degenerates to [1.0].

    Args:
        alpha (float): Conditioning base α (e.g., 10).
        dim (int): Dimension D.

    Returns:
        np.ndarray: Vector of length dim with diagonal entries.
    """
    if dim <= 1:
        return np.ones(1, dtype=float)
    exponents = 0.5 * (np.arange(dim, dtype=float) / (dim - 1))
    return (float(alpha) ** exponents).astype(float)


def bbob2013_rastrigin(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Rastrigin Function (f3), separable with symmetry-breaking transforms.

        f3(x) = 10 * (D - Σ cos(2π z_i)) + ||z||^2 + f_opt
        z = Λ_10 * T_asy^{0.2}( T_osz(x - x_opt) )

    where Λ_10 is diagonal with entries 10^{0.5*(i-1)/(D-1)} (1-based indexing).

    The T_osz and T_asy transforms reduce symmetry and regularity compared to the
    classical Rastrigin function.

    Args:
        x (np.ndarray): Input vector (length D).
        x_opt (np.ndarray): Optimum location (length D).
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for a uniform signature across BBOB functions).

    Returns:
        float: Function value at x.
    """
    D = len(x)
    lam = _lambda_diag(alpha=10.0, dim=D)

    obj = _rastrigin_core_jit(x, x_opt, lam)

    return float(obj + f_opt)


def bbob2013_linear_slope(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Linear Slope Function (f5), separable.

        f5(x) = Σ_{i=1}^D ( 5*|s_i| - s_i*z_i ) + f_opt
        s_i = sign(x_opt_i) * 10^{(i-1)/(D-1)}

        z_i = x_i       if x_opt_i * x_i < 5^2
              x_opt_i   otherwise

    The optimum is on the domain boundary (x_opt_i ∈ {+5, -5}). This implementation
    assumes that the provided x_opt already satisfies this property.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Boundary optimum vector of length D with entries in {±5}.
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for signature consistency across BBOB functions).

    Returns:
        float: Function value at x.
    """
    D = len(x)

    # s_i = sign(x_opt_i) * 10^{(i-1)/(D-1)}
    if D <= 1:
        scales = np.ones(1, dtype=float)
    else:
        scales = 10.0 ** (np.arange(D, dtype=float) / (D - 1))
    s = np.sign(x_opt) * scales

    # z_i = x_i if x_opt_i * x_i < 25, else z_i = x_opt_i
    z = np.where((x_opt * x) < 25.0, x, x_opt)

    obj = np.sum(5.0 * np.abs(s) - s * z)
    return float(obj + f_opt)


def bbob2013_sphere(x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int) -> float:
    """
    BBOB Sphere Function (f1), separable.

        f1(x) = ||z||^2 + f_opt
        z = x - x_opt

    This is the simplest continuous benchmark: unimodal, symmetric, and
    rotationally invariant (the underlying quadratic form is isotropic).

    Args:
        x (np.ndarray): Input vector (length D).
        x_opt (np.ndarray): Optimum location (length D).
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for a uniform signature across BBOB functions).

    Returns:
        float: Function value at x.
    """
    z = x - x_opt
    return float(np.sum(z**2) + f_opt)


def bbob2013_ellipsoidal(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Ellipsoidal Function (f2), separable.

        f2(x) = Σ_{i=1}^D 10^{6 * (i-1)/(D-1)} * z_i^2 + f_opt
        z = T_osz(x - x_opt)

    This function is unimodal and ill-conditioned with exponentially increasing
    axis scaling. The oscillatory transform T_osz breaks symmetry.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Optimum location of length D.
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for signature consistency across BBOB functions).

    Returns:
        float: Function value at x.
    """
    D = len(x)
    z = T_osz(x - x_opt)

    if D <= 1:
        weights = np.ones(1, dtype=float)
    else:
        weights = 10.0 ** (6.0 * (np.arange(D, dtype=float) / (D - 1)))

    return float(np.sum(weights * (z**2)) + f_opt)


def bbob2013_step_ellipsoidal(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Step Ellipsoidal Function (f7), non-separable.

        f7(x) = 0.1 * max( |zhat_1| / 1e4 ,  Σ_{i=1}^D 10^{2*(i-1)/(D-1)} * z_i^2 )
                + f_penalty(x) + f_opt

    with
        zhat = Λ_10 * R * (x - x_opt)
        ztilde_i = round-procedure(zhat_i) producing plateaus:
            ztilde_i = floor(0.5 + zhat_i)                 if |zhat_i| > 0.5
                       floor(0.5 + 10*zhat_i) / 10         otherwise
        z = Q * ztilde

    where R and Q are orthonormal rotation matrices (independent), and Λ_10 is
    diagonal with entries 10^{(i-1)/(D-1)}.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Optimum location of length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the random rotations (R uses seed, Q uses seed+1).

    Returns:
        float: Function value at x.
    """
    D = len(x)
    y = x - x_opt

    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)

    if D <= 1:
        lam10 = np.ones(1, dtype=float)
        weights = np.ones(1, dtype=float)
    else:
        idx = np.arange(D, dtype=float)
        lam10 = 10.0 ** (idx / (D - 1))
        weights = 10.0 ** (2.0 * (idx / (D - 1)))

    zhat = lam10 * (R.dot(y))

    core_val = _step_ellipsoidal_core_jit(zhat, Q, weights)

    obj = core_val + float(f_penalty(x)) + f_opt
    return float(obj)


def bbob2013_rosenbrock_original(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Rosenbrock Function, original (f8).

        f8(x) = Σ_{i=1}^{D-1} [ 100 * (z_i^2 - z_{i+1})^2 + (z_i - 1)^2 ] + f_opt

        z = a * (x - x_opt) + 1
        a = max(1, sqrt(D)/8)

    so that z_opt = 1 at x = x_opt.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Optimum location of length D.
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for signature consistency across BBOB functions).

    Returns:
        float: Function value at x.
    """
    D = len(x)
    a = max(1.0, math.sqrt(D) / 8.0)
    z = a * (x - x_opt) + 1.0

    obj = _rosenbrock_core_jit(z)

    return float(obj + f_opt)


def bbob2013_rosenbrock_rotated(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Rosenbrock Function, rotated (f9).

        f9(x) = Σ_{i=1}^{D-1} [ 100 * (z_i^2 - z_{i+1})^2 + (z_i - 1)^2 ] + f_opt

        z = a * (R * (x - x_opt)) + 0.5
        a = max(1, sqrt(D)/8)

    where R is an orthonormal rotation matrix (seeded by `seed`).
    The minimum f_opt is reached at z = 1, i.e. at x_opt + R^T * (0.5 / a) * 1, so x_opt is
    the instance shift and not the minimizer of this function.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift of length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the rotation matrix R.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    a = max(1.0, math.sqrt(D) / 8.0)

    R = generate_rotation_matrix(D, seed=seed)
    y = R.dot(x - x_opt)
    z = a * y + 0.5

    obj = _rosenbrock_core_jit(z)

    return float(obj + f_opt)


def bbob2013_buche_rastrigin(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Büche-Rastrigin (BBOB f4).

    z_i = s_i * T_osz(x_i - x_opt_i)
    f(x) = 10 * (D − Σ cos(2π z_i)) + Σ z_i² + 100 * f_penalty(x) + f_opt

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for a uniform signature across BBOB functions).

    Returns:
        float: Function value at x.
    """
    D = len(x)

    exponents = 0.5 * np.arange(D) / (D - 1)
    s = 10**exponents

    # Precompute s scaling
    x_shifted = x - x_opt
    y = T_osz(x_shifted)
    odd_idx = np.arange(D) % 2 == 0
    pos_idx = y > 0
    s[odd_idx & pos_idx] *= 10
    obj = _buche_rastrigin_core_jit(x, x_opt, s)

    obj += 100.0 * f_penalty(x)
    return obj + f_opt


def bbob2013_attractive_sector(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Attractive Sector (F6).

      f6(x) = T_osz( [ Σ_{i=1}^D ( s_i * z_i )^2 ]^0.9 )  +  f_opt

    where
      • z = Q · Λ^{10} · R · (x – x_opt)
           – R, Q are two independent orthonormal matrices
             (seeded by `seed` and `seed+1`, respectively).
           – Λ^{10} is diagonal with entries α = 10:
                Λ^{10}_{ii} = 10^{\, (i-1)/(D–1) }, for i = 1…D.
      • s_i = 100 if (z_i * x_opt_i) > 0, else 1.
      • T_osz is applied to the single‐value u = [ Σ (s_i · z_i)^2 ]^0.9
        by wrapping u into a length‐1 array, then unwrapping.

    No boundary‐penalty term is added (the official definition does not include f_penalty
    for the Attractive Sector function).

    Args:
      x (np.ndarray): Input vector of length D.
      x_opt (np.ndarray): Shift (optimum location), also length D.
      f_opt (float): Known optimal function value.
      seed (int): Seed used to generate R (with `seed`) and Q (with `seed + 1`).

    Returns:
      float: Value of the BBOB Attractive Sector function at x.
    """
    D = len(x)
    x_shifted = x - x_opt

    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)

    exponents = np.linspace(0.0, 1.0, D)
    lam10_diag = 10.0**exponents
    Lambda10 = np.diag(lam10_diag)

    y1 = R.dot(x_shifted)
    y2 = Lambda10.dot(y1)
    z = Q.dot(y2)

    t_val = _attractive_sector_core_jit(z, x_opt)

    return t_val + f_opt


def bbob2013_discus(x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int) -> float:
    """
    BBOB 2013 Discus Function (F11):

      f(x) = 10^6 * z_1^2 + ∑_{i=2}^D z_i^2 + f_opt,

    where:
      - z = T_osz( R @ (x - x_opt) )
      - R is a random orthonormal matrix (seeded by `seed`)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Shift (optimum location), length D.
        f_opt (float): Known optimum function value.
        seed (int): Seed for generating the orthonormal matrix R.

    Returns:
        float: Function value of the Discus function at x.
    """
    D = len(x)
    x_shifted = x - x_opt
    R = generate_rotation_matrix(D, seed=seed)
    y = R.dot(x_shifted)

    obj = _discus_core_jit(y)

    return obj + f_opt


def bbob2013_bent_cigar(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Bent Cigar Function (F12):

      f(x) = z_1^2 + 10^6 * ∑_{i=2}^D z_i^2 + f_opt,

    where:
      - z = R @ T_asy^{(β=0.5)}( R @ (x - x_opt) )
      - R is a random orthonormal matrix (seeded by `seed`), applied twice
      - T_asy uses β = 0.5

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Shift (optimum location), length D.
        f_opt (float): Known optimum function value.
        seed (int): Seed for generating R.

    Returns:
        float: Function value of the Bent Cigar function at x.
    """
    D = len(x)

    x_shifted = x - x_opt
    R = generate_rotation_matrix(D, seed=seed)
    y = R.dot(x_shifted)

    obj = _bent_cigar_core_jit(y, R)

    return obj + f_opt


def bbob2013_ellipsoidal_rotated(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB Ellipsoidal Function, rotated / non-separable (f10).

        f10(x) = Σ_{i=1}^D 10^{6 * (i-1)/(D-1)} * z_i^2 + f_opt
        z = T_osz( R * (x - x_opt) )

    where R is an orthonormal rotation matrix (seeded by `seed`). This function is the
    non-separable counterpart of the separable ellipsoidal function (f2).

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Optimum location of length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the rotation matrix R.

    Returns:
        float: Function value at x.
    """
    D = len(x)

    R = generate_rotation_matrix(D, seed=seed)
    y = R.dot(x - x_opt)

    if D <= 1:
        weights = np.ones(1, dtype=float)
    else:
        weights = 10.0 ** (6.0 * (np.arange(D, dtype=float) / (D - 1)))

    obj = _ellipsoidal_rotated_core_jit(y, weights)

    return float(obj + f_opt)


def bbob2013_sharp_ridge(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Sharp Ridge Function (F13).

      f13(x) = z₁² + 100 * sqrt( ∑_{i=2}^D zᵢ² ) + f_opt

    where
      • z = Q · Λ^{10} · R · (x – x_opt)
        – R, Q are two independent orthonormal matrices
          (seeded by `seed` and `seed + 1`, respectively)
        – Λ^{10} is diagonal with entries
            Λ^{10}_{ii} = 10^((i–1)/(D–1)), for i = 1…D

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Shift (optimum location), also length D.
        f_opt (float): Known optimum function value.
        seed (int): Seed used to generate R (with `seed`) and Q (with `seed + 1`).

    Returns:
        float: The Sharp Ridge function value at x.
    """
    D = len(x)

    x_shifted = x - x_opt

    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)

    exponents = np.linspace(0.0, 1.0, D)
    lam10_diag = 10.0**exponents
    Lambda10 = np.diag(lam10_diag)

    y1 = R.dot(x_shifted)
    y2 = Lambda10.dot(y1)
    z = Q.dot(y2)

    obj = _sharp_ridge_core_jit(z)

    return obj + f_opt


def bbob2013_different_powers(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Different Powers Function (F14).

      f14(x) = sqrt( Σ_{i=1}^D | z_i |^{ 2 + 4 * (i-1)/(D-1) } )  +  f_opt

    where
      • z = R · (x – x_opt),
        and R is a random orthonormal matrix (seeded by `seed`).
      • The exponent for component i is 2 + 4·(i–1)/(D–1), for i=1…D.

    No boundary‐penalty term is included (per official BBOB definition).

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Shift (optimum location), length D.
        f_opt (float): Known optimum function value.
        seed (int): Seed for generating the rotation matrix R.

    Returns:
        float: Value of the Different Powers function at x.
    """
    D = len(x)

    x_shifted = x - x_opt

    R = generate_rotation_matrix(D, seed=seed)

    z = R.dot(x_shifted)

    exponents = 2.0 + 4.0 * np.linspace(0.0, 1.0, D)

    obj = _different_powers_core_jit(z, exponents)

    return obj + f_opt


def bbob2013_rastrigin_rotated(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Rastrigin Function, non-separable (f15):

        f15(x) = 10 * ( D - Σ cos(2π z_i) ) + ||z||^2 + f_opt
        z = R · Λ^{10} · Q · T_asy^{0.2}( T_osz( R · (x - x_opt) ) )

    Here R and Q are orthonormal rotation matrices, and the same R is used
    both before and after scaling.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)
    lam = _lambda_diag(alpha=10.0, dim=D)

    obj = _rastrigin_rotated_core_jit(x, x_opt, R, Q, lam)

    return float(obj + f_opt)


def bbob2013_weierstrass(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Weierstrass Function (f16):

        f16(x) = 10 * ( ( 1/D * Σ_i Σ_{k=0}^{11} (1/2^k) cos(2π 3^k (z_i + 1/2)) ) - f0 )^3
                 + (10/D) f_pen(x) + f_opt

        z = R · Λ^{1/100} · Q · T_osz( R · (x - x_opt) )
        f0 = Σ_{k=0}^{11} (1/2^k) cos(2π 3^k * 1/2)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)
    lam = _lambda_diag(alpha=1.0 / 100.0, dim=D)

    # Compute z
    y = x - x_opt
    y = R.dot(y)
    y = T_osz(y)
    y = Q.dot(y)
    y = lam * y
    z = R.dot(y)

    # Compute f0 constant
    ks = np.arange(0, 12, dtype=float)
    a_k = 0.5**ks
    b_k = 3.0**ks
    f0 = float(np.sum(a_k * np.cos(2.0 * math.pi * b_k * 0.5)))

    pen = float(f_penalty(x))

    obj = _weierstrass_core_jit(z, f0, pen)

    return float(obj + f_opt)


def bbob2013_schaffers_f7(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Schaffers F7 Function (f17):

        f17(x) = ( 1/(D-1) Σ_{i=1}^{D-1} [ sqrt(s_i) + sqrt(s_i) sin^2(50 s_i^{1/5}) ] )^2
                 + 10 f_pen(x) + f_opt

        z = Λ^{10} · Q · T_asy^{0.5}( R · (x - x_opt) )
        s_i = sqrt(z_i^2 + z_{i+1}^2)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)
    lam = _lambda_diag(alpha=10.0, dim=D)

    y = x - x_opt
    y = R.dot(y)
    y = T_asy(y, beta=0.5)
    y = Q.dot(y)
    z = lam * y

    pen = float(f_penalty(x))

    obj = _schaffers_f7_core_jit(z, pen)

    return float(obj + f_opt)


def bbob2013_schaffers_f7_illcond(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Schaffers F7 Function, moderately ill-conditioned (f18):

        Same as f17 but with:
        z = Λ^{1000} · Q · T_asy^{0.5}( R · (x - x_opt) )

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)
    lam = _lambda_diag(alpha=1000.0, dim=D)

    y = x - x_opt
    y = R.dot(y)
    y = T_asy(y, beta=0.5)
    y = Q.dot(y)
    z = lam * y

    pen = float(f_penalty(x))

    obj = _schaffers_f7_core_jit(z, pen)

    return float(obj + f_opt)


def bbob2013_griewank_rosenbrock(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    BBOB 2013 Composite Griewank-Rosenbrock Function F8F2 (f19):

        f19(x) = 10/(D-1) Σ_{i=1}^{D-1} ( s_i/4000 - cos(s_i) ) + 10 + f_opt
        z = a · R · (x - x_opt) + 0.5,  where a = max(1, sqrt(D)/8)
        s_i = 100 (z_i^2 - z_{i+1})^2 + (z_i - 1)^2

    The minimum is reached at z = 1, so x_opt is the instance shift and not the minimizer.

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    D = len(x)
    a = max(1.0, math.sqrt(D) / 8.0)
    R = generate_rotation_matrix(D, seed=seed)
    y = R.dot(x - x_opt)
    z = a * y + 0.5

    obj = _griewank_rosenbrock_core_jit(z)

    return float(obj + f_opt)


def bbob2013_schwefel(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Schwefel Function (f20), using the definition with 2*|x_opt|.

      f20(x) = - 1/(100D) * Σ z_i sin(sqrt(|z_i|)) + 4.189828872724339
               + 100 f_pen(z/100) + f_opt

      x_hat = 2 * 1^{±} ⊗ x

      z_hat_1 = x_hat_1
      z_hat_{i+1} = x_hat_{i+1} + 0.25 * (x_hat_i - 2*|x_opt_i|),  i=1..D-1

      z = 100 * ( Λ^{10} ⊗ (z_hat - 2*|x_opt|) + 2*|x_opt| )

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Unused (kept for a uniform signature across BBOB functions).

    Returns:
        float: Function value at x.
    """
    x = np.asarray(x, dtype=float)
    x_opt = np.asarray(x_opt, dtype=float)
    D = len(x)

    one_pm = np.sign(x_opt)
    x_hat = 2.0 * one_pm * x
    two_abs_xopt = 2.0 * np.abs(x_opt)
    lam = _lambda_diag(alpha=10.0, dim=D)

    z = _schwefel_core_jit(x_hat, two_abs_xopt, lam)

    core = float(np.sum(z * np.sin(np.sqrt(np.abs(z)))))
    pen = float(f_penalty(z / 100.0))

    obj = -(1.0 / (100.0 * float(D))) * core + 4.189828872724339 + 100.0 * pen
    return float(obj + f_opt)


def _gallagher_weights(n_peaks: int) -> np.ndarray:
    """
    w_1 = 10
    w_i = 1.1 + 8 * (i-2)/(n_peaks-2)   for i = 2..n_peaks

    Args:
        n_peaks (int): Number of peaks.

    Returns:
        np.ndarray: Peak weights, length n_peaks.
    """
    w = np.empty(n_peaks, dtype=float)
    w[0] = 10.0
    denom = float(n_peaks - 2)
    for i in range(2, n_peaks + 1):  # 1-based i
        w[i - 1] = 1.1 + 8.0 * float(i - 2) / denom
    return w


def _gallagher_alphas(seed: int, n_peaks: int) -> np.ndarray:
    """
    α_1 = 1000
    α_i for i=2..n_peaks drawn uniformly without replacement from:
      { 1000^{2j/(n_peaks-2)} | j = 0..(n_peaks-2) }

    Args:
        seed (int): Seed used to shuffle the pool of α values.
        n_peaks (int): Number of peaks.

    Returns:
        np.ndarray: Conditioning of every peak, length n_peaks.
    """
    rng = np.random.RandomState(seed)
    k = n_peaks - 2
    alpha_pool = np.array(
        [1000.0 ** (2.0 * j / float(k)) for j in range(k + 1)], dtype=float
    )
    rng.shuffle(alpha_pool)

    alphas = np.empty(n_peaks, dtype=float)
    alphas[0] = 1000.0 if n_peaks != 21 else 1000.0**2
    alphas[1:] = alpha_pool[: n_peaks - 1]
    return alphas


def _gallagher_Cdiag(alpha: float, dim: int, perm: np.ndarray) -> np.ndarray:
    """
    C_i = Λ^{α_i} / α_i^{1/4} with randomly permuted diagonal elements.
    Implemented as a diagonal vector (element-wise multiplication in the quadratic form).

    Args:
        alpha (float): Conditioning base α.
        dim (int): Problem dimension.
        perm (np.ndarray): Permutation applied to the diagonal.

    Returns:
        np.ndarray: Diagonal of C_i, length D.
    """
    lam = _lambda_diag(alpha=float(alpha), dim=dim)
    lam = lam[perm] / (float(alpha) ** 0.25)
    return lam


def bbob2013_gallagher_101(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Gallagher's Gaussian 101-me Peaks Function (f21):

      f21(x) = T_osz( 10 - max_i w_i * exp( -1/(2D) * (x-y_i)^T R^T C_i R (x-y_i) ) )^2
               + f_pen(x) + f_opt

      y_1 = x_opt
      y_2..y_101 ~ U([-4.9, 4.9]^D)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    x = np.asarray(x, dtype=float)
    x_opt = np.asarray(x_opt, dtype=float)
    D = len(x)
    n_peaks = 101

    rng = np.random.RandomState(seed)
    R = generate_rotation_matrix(D, seed=seed)

    w = _gallagher_weights(n_peaks)
    alphas = _gallagher_alphas(seed=seed + 1, n_peaks=n_peaks)
    perms = [rng.permutation(D) for _ in range(n_peaks)]

    y = np.empty((n_peaks, D), dtype=float)
    y[0] = x_opt
    y[1:] = rng.uniform(low=-4.9, high=4.9, size=(n_peaks - 1, D))

    # Precompute all cdiags
    cdiags = np.empty((n_peaks, D), dtype=float)
    for i in range(n_peaks):
        cdiags[i, :] = _gallagher_Cdiag(alphas[i], D, perms[i])

    best = _gallagher_peaks_jit(x, y, R, w, cdiags, D, n_peaks)

    t = 10.0 - best
    t_osz = float(T_osz(np.array([t], dtype=float))[0])

    obj = (t_osz**2) + float(f_penalty(x))
    return float(obj + f_opt)


def bbob2013_gallagher_21(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Gallagher's Gaussian 21-hi Peaks Function (f22):

      f22(x) = T_osz( 10 - max_i w_i * exp( -1/(2D) * (x-y_i)^T R^T C_i R (x-y_i) ) )^2
               + f_pen(x) + f_opt

      y_1 = x_opt
      y_2..y_21 ~ U([-4.9, 4.9]^D)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    x = np.asarray(x, dtype=float)
    x_opt = np.asarray(x_opt, dtype=float)
    D = len(x)
    n_peaks = 21

    rng = np.random.RandomState(seed)
    R = generate_rotation_matrix(D, seed=seed)

    w = _gallagher_weights(n_peaks)
    alphas = _gallagher_alphas(seed=seed + 1, n_peaks=n_peaks)
    perms = [rng.permutation(D) for _ in range(n_peaks)]

    y = np.empty((n_peaks, D), dtype=float)
    y[0] = x_opt
    y[1:] = rng.uniform(low=-4.9, high=4.9, size=(n_peaks - 1, D))

    # Precompute all cdiags
    cdiags = np.empty((n_peaks, D), dtype=float)
    for i in range(n_peaks):
        cdiags[i, :] = _gallagher_Cdiag(alphas[i], D, perms[i])

    best = _gallagher_peaks_jit(x, y, R, w, cdiags, D, n_peaks)

    t = 10.0 - best
    t_osz = float(T_osz(np.array([t], dtype=float))[0])

    obj = (t_osz**2) + float(f_penalty(x))
    return float(obj + f_opt)


def bbob2013_katsuura(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Katsuura Function (f23):

      f23(x) = (10/D^2) * Π_{i=1}^D ( 1 + i * Σ_{j=1}^{32} |2^j z_i - round(2^j z_i)| / 2^j )^{10/D^{1.2}}
               - 10/D^2 + f_pen(x) + f_opt

      z = Q Λ^{100} R (x - x_opt)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    x = np.asarray(x, dtype=float)
    x_opt = np.asarray(x_opt, dtype=float)
    D = len(x)

    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)

    y = R.dot(x - x_opt)
    lam = _lambda_diag(alpha=100.0, dim=D)
    y = lam * y
    z = Q.dot(y)

    obj = _katsuura_core_jit(z)

    obj += float(f_penalty(x))
    return float(obj + f_opt)


def bbob2013_lunacek_birastrigin(
    x: np.ndarray, x_opt: np.ndarray, f_opt: float, seed: int
) -> float:
    """
    Lunacek bi-Rastrigin Function (f24) with ⊗ as element-wise multiplication:

      f24(x) = min( Σ (x_hat_i - μ0)^2 , dD + s Σ (x_hat_i - μ1)^2 )
               + 10( D - Σ cos(2π z_i) ) + 10^4 f_pen(x) + f_opt

      x_hat_i = 2 * sign(x_opt_i) * x_i
      z = Q Λ^{100} R (x_hat - μ0 * 1)

      μ0 = 2.5, d = 1
      s = 1 - 1/(2 sqrt(D+20) - 8.2)
      μ1 = - sqrt((μ0^2 - d)/s)

    Args:
        x (np.ndarray): Input vector of length D.
        x_opt (np.ndarray): Instance shift (optimum location for most functions), length D.
        f_opt (float): Optimal function value shift.
        seed (int): Seed controlling the instance-specific random components.

    Returns:
        float: Function value at x.
    """
    x = np.asarray(x, dtype=float)
    x_opt = np.asarray(x_opt, dtype=float)
    D = len(x)

    mu0 = 2.5
    d = 1.0
    s = 1.0 - 1.0 / (2.0 * math.sqrt(float(D) + 20.0) - 8.2)
    mu1 = -math.sqrt((mu0 * mu0 - d) / s)

    one_pm = np.sign(x_opt)
    one_pm[one_pm == 0.0] = 1.0
    x_hat = 2.0 * one_pm * x

    R = generate_rotation_matrix(D, seed=seed)
    Q = generate_rotation_matrix(D, seed=seed + 1)

    y = x_hat - mu0
    y = R.dot(y)
    lam = _lambda_diag(alpha=100.0, dim=D)
    y = lam * y
    z = Q.dot(y)

    funnel_ras = _lunacek_birastrigin_core_jit(x_hat, z, mu0, mu1, d, s, D)

    obj = funnel_ras + 1e4 * float(f_penalty(x))
    return float(obj + f_opt)


BBOB_FUNCTIONS: Dict[str, Callable[..., float]] = {
    # --- Family 1: Separable ---
    "bbob_2013_sphere": bbob2013_sphere,  # f1
    "bbob_2013_ellipsoidal": bbob2013_ellipsoidal,  # f2
    "bbob_2013_rastrigin": bbob2013_rastrigin,  # f3
    "bbob_2013_buche_rastrigin": bbob2013_buche_rastrigin,  # f4
    "bbob_2013_linear_slope": bbob2013_linear_slope,  # f5
    # --- Family 2: Low / moderate conditioning ---
    "bbob_2013_attractive_sector": bbob2013_attractive_sector,  # f6
    "bbob_2013_step_ellipsoidal": bbob2013_step_ellipsoidal,  # f7
    "bbob_2013_rosenbrock_original": bbob2013_rosenbrock_original,  # f8
    "bbob_2013_rosenbrock_rotated": bbob2013_rosenbrock_rotated,  # f9
    # --- Family 3: High conditioning, unimodal ---
    "bbob_2013_ellipsoidal_rotated": bbob2013_ellipsoidal_rotated,  # f10
    "bbob_2013_discus": bbob2013_discus,  # f11
    "bbob_2013_bent_cigar": bbob2013_bent_cigar,  # f12
    "bbob_2013_sharp_ridge": bbob2013_sharp_ridge,  # f13
    "bbob_2013_different_powers": bbob2013_different_powers,  # f14
    # --- Family 4: Multimodal, adequate global structure ---
    "bbob_2013_rastrigin_rotated": bbob2013_rastrigin_rotated,  # f15
    "bbob_2013_weierstrass": bbob2013_weierstrass,  # f16
    "bbob_2013_schaffers_f7": bbob2013_schaffers_f7,  # f17
    "bbob_2013_schaffers_f7_illcond": bbob2013_schaffers_f7_illcond,  # f18
    "bbob_2013_griewank_rosenbrock": bbob2013_griewank_rosenbrock,  # f19
    # --- Family 5: Multimodal, weak global structure ---
    "bbob_2013_schwefel": bbob2013_schwefel,  # f20
    "bbob_2013_gallagher_101": bbob2013_gallagher_101,  # f21
    "bbob_2013_gallagher_21": bbob2013_gallagher_21,  # f22
    "bbob_2013_katsuura": bbob2013_katsuura,  # f23
    "bbob_2013_lunacek_birastrigin": bbob2013_lunacek_birastrigin,  # f24
}


def generate_specific_instance_bbob(
    problem_name: str,
    epsilon: float = 1e-4,
    problem_dim: int = DEFAULT_DIMENSION,
    bounds: Tuple[float, float] = DEFAULT_BOUNDS,
    problem_seed: int = 42,
    additional_identifier: str = "",
) -> OptimizationProblem:
    """
    Build a single BBOB OptimizationProblem instance with fixed dimension and seed.

    The returned problem wraps the selected BBOB function as an objective callable and
    includes the corresponding instance-specific optimum (x_opt) and optimum value (f_opt).

    Args:
        problem_name (str): Key of the BBOB function to instantiate (must exist in `BBOB_FUNCTIONS`).
        epsilon (float): Success tolerance used by `OptimizationProblem.is_success(...)`.
        problem_dim (int): Dimensionality of the decision vector.
        bounds (Tuple[float, float]): Lower/upper bound shared by all dimensions.
        problem_seed (int): Seed controlling the BBOB instance generation (x_opt, f_opt, etc.).
        additional_identifier (str): Extra string appended to the problem identifier for uniqueness.

    Returns:
        OptimizationProblem: Configured optimization problem instance.

    Raises:
        ValueError: If `problem_name` is not a known BBOB function.
    """
    if problem_name not in BBOB_FUNCTIONS:
        raise ValueError(f"Unknown BBOB function: {problem_name!r}")
    base_fn = BBOB_FUNCTIONS[problem_name]

    inst = generate_bbob_instance(problem_dim, problem_seed)
    x_opt = np.asarray(inst["x_opt"], dtype=float)
    f_opt = float(inst["f_opt"])

    x_opt = override_x_opt_if_required(
        problem_name=problem_name,
        x_opt=x_opt,
        dim=problem_dim,
        seed=problem_seed,
    )
    if problem_name == "bbob_2013_linear_slope":
        x_opt = 5.0 * np.where(x_opt >= 0.0, 1.0, -1.0)

    seed = int(problem_seed)
    x_opt_vec = x_opt.copy()

    def objective(x: np.ndarray) -> float:
        """
        Evaluate the instance.

        Args:
            x (np.ndarray): Candidate solution.

        Returns:
            float: Function value, including `f_opt`.
        """
        x = np.asarray(x, dtype=float)
        return float(base_fn(x, x_opt=x_opt_vec, f_opt=f_opt, seed=seed))

    lb, ub = float(bounds[0]), float(bounds[1])
    bounds_array = np.tile(np.array([lb, ub], dtype=float), (int(problem_dim), 1))

    return OptimizationProblem(
        objective_function=objective,
        bounds=bounds_array,
        maximize=False,
        target_value=f_opt,
        epsilon=float(epsilon),
        x_opt=x_opt.copy(),
        problem_identifier=f"{problem_name}_{additional_identifier}",
        seed=int(problem_seed),
    )
