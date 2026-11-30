"""
baseline.py - Benchmark Routing Baseline Algorithms
====================================================
Implements classical routing baselines:
- Random Path Selection
- Shortest Path Routing (minimum hop/cost)
- Greedy Routing (iterative sequential congestion avoidance)
- Exhaustive Search (exact combinatorial global optimum)

All baselines utilize the identical KKT Water-Filling power allocation solver
to ensure rigorous and fair comparative evaluation.
"""

import numpy as np
import itertools
import time
from typing import Dict, Any, List

from water_filling import solve_water_filling
from objective import compute_alpha, compute_objective


def random_routing(M: int, K: int, rng: np.random.Generator = None) -> np.ndarray:
    """Random path selection: uniformly picks 1 of K paths per flow."""
    if rng is None:
        rng = np.random.default_rng()
    return rng.integers(0, K, size=M)


def shortest_path_routing(M: int, K: int) -> np.ndarray:
    """Shortest path routing: selects path 0 (Yen paths ordered by ascending cost)."""
    return np.zeros(M, dtype=int)


def greedy_routing(
    path_gains: np.ndarray,
    all_paths: List[List[List[int]]],
    w: np.ndarray,
    beta: float,
    P_max: float
) -> np.ndarray:
    """
    Greedy heuristic: sequentially selects path minimizing marginal global cost,
    accounting for shared-edge interactions with previously committed flows.
    """
    M, K = path_gains.shape
    routing = np.zeros(M, dtype=int)
    
    for m in range(M):
        best_k = 0
        best_J = float('inf')
        
        for k in range(K):
            routing[m] = k
            alpha_partial = np.array([
                path_gains[i, routing[i]] for i in range(m + 1)
            ])
            w_partial = w[:m + 1]
            
            try:
                wf = solve_water_filling(alpha_partial, w_partial, P_max)
                p_partial = wf['p']
                
                obj = compute_objective(
                    routing[:m + 1], p_partial, w_partial,
                    path_gains[:m + 1], all_paths[:m + 1], beta
                )
                
                if obj['J'] < best_J:
                    best_J = obj['J']
                    best_k = k
            except Exception:
                continue
        
        routing[m] = best_k
    
    return routing


def exhaustive_search(
    path_gains: np.ndarray,
    all_paths: List[List[List[int]]],
    w: np.ndarray,
    beta: float,
    P_max: float,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Evaluates all K^M routing combinations to find the exact global minimum.
    Intended for small-scale benchmark instances.
    
    Returns
    -------
    result : dict
        'routing' : np.ndarray - Optimal routing vector
        'p' : np.ndarray - Optimal power allocation
        'J' : float - Minimum global objective value
        'num_configs' : int - Total configurations searched
        'time' : float - Elapsed wall-clock time in seconds
    """
    M, K = path_gains.shape
    total_configs = K ** M
    
    if verbose:
        print(f"Exhaustive Search: evaluating {total_configs} configurations (M={M}, K={K})")
    
    best_routing = None
    best_p = None
    best_J = float('inf')
    
    start_time = time.time()
    
    for idx, combo in enumerate(itertools.product(range(K), repeat=M)):
        routing = np.array(combo)
        alpha = np.array([path_gains[m, routing[m]] for m in range(M)])
        
        try:
            wf = solve_water_filling(alpha, w, P_max)
            obj = compute_objective(routing, wf['p'], w, path_gains, all_paths, beta)
            
            if obj['J'] < best_J:
                best_J = obj['J']
                best_routing = routing.copy()
                best_p = wf['p'].copy()
        except Exception:
            continue
        
        if verbose and (idx + 1) % 100 == 0:
            print(f"  Searched {idx+1}/{total_configs}, Best J = {best_J:.6f}")
    
    elapsed = time.time() - start_time
    
    return {
        'routing': best_routing,
        'p': best_p,
        'J': best_J,
        'num_configs': total_configs,
        'time': elapsed,
    }


def run_baseline(
    method: str,
    path_gains: np.ndarray,
    all_paths: List[List[List[int]]],
    w: np.ndarray,
    beta: float,
    P_max: float,
    rng: np.random.Generator = None
) -> Dict[str, Any]:
    """
    Execute a baseline routing algorithm and evaluate resulting performance.
    
    Parameters
    ----------
    method : str
        'random', 'shortest', 'greedy', or 'exhaustive'
    """
    M, K = path_gains.shape
    start = time.time()
    
    if method == 'random':
        routing = random_routing(M, K, rng)
    elif method == 'shortest':
        routing = shortest_path_routing(M, K)
    elif method == 'greedy':
        routing = greedy_routing(path_gains, all_paths, w, beta, P_max)
    elif method == 'exhaustive':
        ex_result = exhaustive_search(path_gains, all_paths, w, beta, P_max)
        elapsed = time.time() - start
        alpha = np.array([path_gains[m, ex_result['routing'][m]] for m in range(M)])
        return {
            'method': method,
            'routing': ex_result['routing'],
            'p': ex_result['p'],
            'J': ex_result['J'],
            'alpha': alpha,
            'utility': -ex_result['J'] + compute_objective(
                ex_result['routing'], ex_result['p'], w, path_gains, all_paths, beta
            )['edge_penalty'],
            'time': elapsed,
            'num_configs': ex_result['num_configs'],
        }
    else:
        raise ValueError(f"Invalid method: {method}")
    
    alpha = np.array([path_gains[m, routing[m]] for m in range(M)])
    wf = solve_water_filling(alpha, w, P_max)
    obj = compute_objective(routing, wf['p'], w, path_gains, all_paths, beta)
    elapsed = time.time() - start
    
    return {
        'method': method,
        'routing': routing,
        'p': wf['p'],
        'J': obj['J'],
        'alpha': alpha,
        'utility': obj['utility'],
        'edge_penalty': obj['edge_penalty'],
        'time': elapsed,
    }


if __name__ == '__main__':
    import yaml
    from graph_builder import build_graph, generate_flows, get_flow_weights
    from path_generation import generate_all_candidates
    
    with open('configs/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    rng = np.random.default_rng(config['seed'])
    G = build_graph(config, rng)
    M = config['flows']['num_flows']
    K = config['flows']['num_paths']
    beta = config['optimization']['beta']
    P_max = config['optimization']['P_max']
    
    flows = generate_flows(G, M, rng=rng)
    w = get_flow_weights(flows)
    cand = generate_all_candidates(G, flows, K, noise_std=0.3, rng=rng)
    
    print("=" * 60)
    print("BASELINE ALGORITHM COMPARISON")
    print("=" * 60)
    
    for method in ['random', 'shortest', 'greedy', 'exhaustive']:
        result = run_baseline(method, cand['path_gains'], cand['all_paths'],
                              w, beta, P_max, rng)
        print(f"\n{method.upper():>12}: J = {result['J']:.6f}, "
              f"time = {result['time']:.4f}s, "
              f"routing = {result['routing']}")
