"""
cvx_validation.py - Numerical Validation of Water-Filling against CVXPY
========================================================================
Validates the analytical Bisection Water-Filling implementation against
the Clarabel interior-point cone solver in CVXPY.
"""

import numpy as np
import cvxpy as cp
from typing import Dict, Any

from water_filling import solve_water_filling


def solve_cvxpy(
    alpha: np.ndarray,
    w: np.ndarray,
    P_max: float,
    solver: str = None
) -> Dict[str, Any]:
    """
    Solve the continuous power allocation subproblem using CVXPY.
    
    min  -sum_m w_m * log(1 + alpha_m * p_m)
    s.t.  sum_m p_m <= P_max,   p_m >= 0
    
    Parameters
    ----------
    alpha : np.ndarray, shape (M,)
    w : np.ndarray, shape (M,)
    P_max : float
    solver : str, optional
        CVXPY solver name (defaults to Clarabel with tight tolerances).
    
    Returns
    -------
    result : dict
        'p' : np.ndarray - Optimal allocation
        'objective' : float - Objective value
        'status' : str - Solver status string
    """
    M = len(alpha)
    p = cp.Variable(M, nonneg=True)
    obj = -cp.sum(cp.multiply(w, cp.log(1.0 + cp.multiply(alpha, p))))
    constraints = [cp.sum(p) <= P_max]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    
    try:
        if solver:
            prob.solve(solver=solver)
        else:
            prob.solve(solver='CLARABEL', tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8)
    except Exception:
        prob.solve(solver='SCS', eps_abs=1e-6, eps_rel=1e-6)
    
    p_val = p.value
    if p_val is None:
        raise RuntimeError(f"CVXPY failed to solve problem. Status: {prob.status}")
    
    return {
        'p': np.array(p_val),
        'objective': float(prob.value),
        'status': prob.status,
    }


def validate_water_filling(
    alpha: np.ndarray,
    w: np.ndarray,
    P_max: float,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Compare analytical Bisection Water-Filling against CVXPY solution.
    
    Returns
    -------
    result : dict
        Comparison metrics including max and mean absolute errors.
    """
    bis_result = solve_water_filling(alpha, w, P_max)
    cvx_result = solve_cvxpy(alpha, w, P_max)
    
    p_bis = bis_result['p']
    p_cvx = cvx_result['p']
    
    p_diff = np.abs(p_bis - p_cvx)
    p_error_max = float(np.max(p_diff))
    p_error_mean = float(np.mean(p_diff))
    obj_error = abs(bis_result['objective'] - cvx_result['objective'])
    
    passed = p_error_max < 1e-3 and obj_error < 1e-5
    
    if verbose:
        print("=" * 60)
        print("WATER-FILLING vs CVXPY VALIDATION")
        print("=" * 60)
        print(f"M = {len(alpha)}, P_max = {P_max}")
        print(f"\nalpha = {alpha}")
        print(f"w     = {w}")
        print(f"\np (Bisection) = {p_bis}")
        print(f"p (CVXPY)     = {p_cvx}")
        print(f"\nMax p error:         {p_error_max:.2e}")
        print(f"Mean p error:        {p_error_mean:.2e}")
        print(f"Objective error:     {obj_error:.2e}")
        print(f"Bisection iterations:{bis_result['iterations']}")
        print(f"Bisection residual:  {bis_result['residual']:.2e}")
        print(f"CVXPY status:        {cvx_result['status']}")
        print(f"\n{'[PASS]' if passed else '[FAIL]'} (threshold: p_err < 1e-3, obj_err < 1e-5)")
        print("=" * 60)
    
    return {
        'bisection': bis_result,
        'cvxpy': cvx_result,
        'p_error_max': p_error_max,
        'p_error_mean': p_error_mean,
        'obj_error': obj_error,
        'passed': passed,
    }


def run_validation_suite(num_tests: int = 20, seed: int = 42):
    """
    Run full validation suite across random synthetic instances.
    """
    rng = np.random.default_rng(seed)
    
    print(f"\n{'='*60}")
    print(f"VALIDATION SUITE: {num_tests} test instances")
    print(f"{'='*60}\n")
    
    passed_count = 0
    max_errors = []
    
    for i in range(num_tests):
        M = rng.integers(2, 10)
        alpha = rng.uniform(0.01, 0.5, size=M)
        w = rng.uniform(0.5, 2.0, size=M)
        P_max = rng.uniform(5.0, 50.0)
        
        try:
            result = validate_water_filling(alpha, w, P_max, verbose=False)
            max_errors.append(result['p_error_max'])
            if result['passed']:
                passed_count += 1
                status = "[PASS]"
            else:
                status = "[FAIL]"
            print(f"  Test {i+1:2d}: M={M}, P_max={P_max:.1f}, "
                  f"max error={result['p_error_max']:.2e}, "
                  f"obj error={result['obj_error']:.2e} {status}")
        except Exception as e:
            print(f"  Test {i+1:2d}: M={M}, P_max={P_max:.1f}, ERROR: {e}")
    
    print(f"\nRESULT: {passed_count}/{num_tests} passed")
    if max_errors:
        print(f"Overall maximum error: {max(max_errors):.2e}")
        print(f"Overall mean error:    {np.mean(max_errors):.2e}")


if __name__ == '__main__':
    alpha = np.array([0.1, 0.2, 0.05, 0.15])
    w = np.array([1.0, 1.5, 0.8, 1.2])
    P_max = 10.0
    
    validate_water_filling(alpha, w, P_max)
    run_validation_suite(num_tests=20)
