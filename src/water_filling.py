"""
water_filling.py - KKT Water-Filling Algorithm via Bisection
=============================================================
Computes exact optimal power allocation for a fixed path routing configuration.

Subproblem (strictly convex when alpha_m > 0, w_m > 0):
    min  -sum_m w_m * ln(1 + alpha_m * p_m)
    s.t. sum_m p_m <= P_max,   p_m >= 0

KKT Water-Filling closed-form solution:
    p_m(lambda) = max(0, w_m / lambda - 1 / alpha_m)

Optimal multiplier lambda* is determined via bisection such that sum_m p_m(lambda*) = P_max.
"""

import numpy as np
from typing import Dict, Any, Tuple


def water_filling_closed_form(
    alpha: np.ndarray,
    w: np.ndarray,
    lam: float
) -> np.ndarray:
    """
    Compute closed-form power allocation: p_m(lambda) = max(0, w_m/lambda - 1/alpha_m).
    
    Parameters
    ----------
    alpha : np.ndarray, shape (M,)
        Effective channel gains (strictly positive).
    w : np.ndarray, shape (M,)
        Priority weights (strictly positive).
    lam : float
        Lagrange multiplier lambda > 0.
    
    Returns
    -------
    p : np.ndarray, shape (M,)
        Allocated transmit powers.
    """
    p = np.maximum(0.0, w / lam - 1.0 / alpha)
    return p


def solve_water_filling(
    alpha: np.ndarray,
    w: np.ndarray,
    P_max: float,
    tolerance: float = 1e-8,
    max_iter: int = 100
) -> Dict[str, Any]:
    """
    Solve power allocation via KKT Water-Filling using bisection search.
    
    Parameters
    ----------
    alpha : np.ndarray, shape (M,)
        Effective channel gains (must be strictly positive).
    w : np.ndarray, shape (M,)
        Priority weights (must be strictly positive).
    P_max : float
        Total power budget (strictly positive).
    tolerance : float
        Convergence tolerance for |sum_m p_m - P_max|.
    max_iter : int
        Maximum number of bisection iterations.
    
    Returns
    -------
    result : dict
        'p' : np.ndarray - Optimal power allocation
        'lambda_star' : float - Optimal Lagrange multiplier
        'residual' : float - Power budget violation |sum p_m - P_max|
        'iterations' : int - Number of iterations elapsed
        'converged' : bool - Convergence status flag
        'objective' : float - Subproblem objective value -sum w_m ln(1 + alpha_m p_m)
    """
    M = len(alpha)
    
    assert np.all(alpha > 0), "All alpha_m must be strictly positive"
    assert np.all(w > 0), "All w_m must be strictly positive"
    assert P_max > 0, "P_max must be strictly positive"
    
    lambda_low = 1e-12
    lambda_high = float(np.max(w * alpha)) * 10.0
    
    p_test = water_filling_closed_form(alpha, w, lambda_high)
    while np.sum(p_test) > P_max:
        lambda_high *= 10.0
        p_test = water_filling_closed_form(alpha, w, lambda_high)
    
    converged = False
    iterations = 0
    lambda_mid = (lambda_low + lambda_high) / 2.0
    
    for it in range(max_iter):
        iterations = it + 1
        lambda_mid = (lambda_low + lambda_high) / 2.0
        
        p = water_filling_closed_form(alpha, w, lambda_mid)
        P_sum = np.sum(p)
        residual = abs(P_sum - P_max)
        
        if residual <= tolerance:
            converged = True
            break
        
        if P_sum > P_max:
            lambda_low = lambda_mid
        else:
            lambda_high = lambda_mid
    
    p = water_filling_closed_form(alpha, w, lambda_mid)
    p = np.maximum(p, 0.0)
    
    objective = -float(np.sum(w * np.log(1.0 + alpha * p)))
    
    return {
        'p': p,
        'lambda_star': lambda_mid,
        'residual': abs(np.sum(p) - P_max),
        'iterations': iterations,
        'converged': converged,
        'objective': objective,
    }


def solve_equal_allocation(
    alpha: np.ndarray,
    w: np.ndarray,
    P_max: float
) -> Dict[str, Any]:
    """
    Equal power allocation baseline: p_m = P_max / M.
    """
    M = len(alpha)
    p = np.full(M, P_max / M)
    objective = -float(np.sum(w * np.log(1.0 + alpha * p)))
    return {
        'p': p,
        'lambda_star': None,
        'residual': 0.0,
        'iterations': 0,
        'converged': True,
        'objective': objective,
    }


if __name__ == '__main__':
    print("=== Water-Filling Verification ===")
    
    alpha = np.array([0.1, 0.2, 0.05, 0.15])
    w = np.array([1.0, 1.5, 0.8, 1.2])
    P_max = 10.0
    
    result = solve_water_filling(alpha, w, P_max)
    
    print(f"p* = {result['p']}")
    print(f"lambda* = {result['lambda_star']:.10f}")
    print(f"Sum(p) = {np.sum(result['p']):.10f} (P_max = {P_max})")
    print(f"Residual = {result['residual']:.2e}")
    print(f"Converged: {result['converged']} in {result['iterations']} iterations")
    print(f"Objective = {result['objective']:.6f}")
    
    assert np.all(result['p'] >= -1e-10), "Power non-negativity violation"
    print("[PASS] Power non-negativity verified")
    
    assert abs(np.sum(result['p']) - P_max) < 1e-6, "Total power budget violation"
    print("[PASS] Total power budget verified")
