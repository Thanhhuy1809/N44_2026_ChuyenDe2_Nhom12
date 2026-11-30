"""
objective.py - Objective Function J(x, p) and Components
=========================================================
Computes the global objective function, effective channel gains, and edge congestion penalties.

Objective function:
    J(x, p) = -sum_m w_m * ln(1 + alpha_m * p_m) + beta * sum_e (load_e)^2

where:
    alpha_m(x) = sum_k g_mk * x_mk        (effective channel gain)
    load_e = sum_m sum_{k: e in P_mk} x_mk (number of flows sharing edge e)
"""

import numpy as np
from typing import List, Dict, Any, Optional


def compute_alpha(
    routing: np.ndarray,
    path_gains: np.ndarray
) -> np.ndarray:
    """
    Compute effective channel gain vector alpha_m for each flow.
    
    Parameters
    ----------
    routing : np.ndarray, shape (M,), dtype int
        routing[m] = k, selected path index for flow m.
    path_gains : np.ndarray, shape (M, K)
        path_gains[m][k] = g_mk.
    
    Returns
    -------
    alpha : np.ndarray, shape (M,)
        alpha[m] = g_{m, routing[m]}.
    """
    M = len(routing)
    alpha = np.array([path_gains[m, routing[m]] for m in range(M)])
    return alpha


def compute_utility(
    alpha: np.ndarray,
    p: np.ndarray,
    w: np.ndarray
) -> float:
    """
    Compute weighted proportional fairness utility.
    
    utility = sum_m w_m * ln(1 + alpha_m * p_m)
    """
    return float(np.sum(w * np.log(1.0 + alpha * p)))


def compute_edge_penalty(
    routing: np.ndarray,
    all_paths: List[List[List[int]]],
    beta: float
) -> float:
    """
    Compute shared edge congestion penalty.
    
    penalty = beta * sum_e (load_e)^2
    
    Parameters
    ----------
    routing : np.ndarray, shape (M,)
    all_paths : list
        all_paths[m][k] = node sequence for path k of flow m.
    beta : float
        Congestion penalty coefficient.
    
    Returns
    -------
    penalty : float
    """
    if beta <= 0:
        return 0.0
    
    edge_load = {}
    M = len(routing)
    
    for m in range(M):
        k = routing[m]
        path = all_paths[m][k]
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge = (min(u, v), max(u, v))
            edge_load[edge] = edge_load.get(edge, 0) + 1
    
    penalty = beta * sum(load ** 2 for load in edge_load.values())
    return penalty


def compute_objective(
    routing: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    path_gains: np.ndarray,
    all_paths: List[List[List[int]]],
    beta: float
) -> Dict[str, float]:
    """
    Compute complete objective J(x, p) and its components.
    
    J = -utility + edge_penalty
    
    Parameters
    ----------
    routing : np.ndarray, shape (M,)
    p : np.ndarray, shape (M,)
    w : np.ndarray, shape (M,)
    path_gains : np.ndarray, shape (M, K)
    all_paths : list
    beta : float
    
    Returns
    -------
    result : dict
        'J' : float - Objective value (lower is better)
        'utility' : float - Total utility
        'edge_penalty' : float - Edge congestion penalty
        'alpha' : np.ndarray - Effective channel gain vector
    """
    alpha = compute_alpha(routing, path_gains)
    utility = compute_utility(alpha, p, w)
    edge_pen = compute_edge_penalty(routing, all_paths, beta)
    
    J = -utility + edge_pen
    
    return {
        'J': J,
        'utility': utility,
        'edge_penalty': edge_pen,
        'alpha': alpha,
    }


def evaluate_solution(
    routing: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    path_gains: np.ndarray,
    all_paths: List[List[List[int]]],
    beta: float,
    P_max: float
) -> Dict[str, Any]:
    """
    Comprehensive evaluation of solution (routing, p) including feasibility.
    
    Returns
    -------
    result : dict
        Includes J, utility, edge_penalty, alpha,
        power_residual, and is_feasible flag.
    """
    obj = compute_objective(routing, p, w, path_gains, all_paths, beta)
    
    total_power = float(np.sum(p))
    power_residual = max(0.0, total_power - P_max)
    is_feasible = (power_residual < 1e-6) and np.all(p >= -1e-10)
    
    obj['total_power'] = total_power
    obj['power_residual'] = power_residual
    obj['is_feasible'] = is_feasible
    
    return obj


if __name__ == '__main__':
    M, K = 3, 2
    path_gains = np.array([[0.1, 0.05], [0.08, 0.12], [0.15, 0.07]])
    routing = np.array([0, 1, 0])
    p = np.array([4.0, 3.0, 3.0])
    w = np.array([1.0, 1.5, 0.8])
    
    alpha = compute_alpha(routing, path_gains)
    print(f"Alpha: {alpha}")
    print(f"Utility: {compute_utility(alpha, p, w):.6f}")
    print(f"Objective (without edge penalty): {-compute_utility(alpha, p, w):.6f}")
