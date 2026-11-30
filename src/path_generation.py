"""
path_generation.py - Candidate Path Generation via Yen's K-Shortest Paths
==========================================================================
Computes K loop-free shortest paths for each flow (source-destination pair).
Calculates effective channel gain g_mk for each candidate path.
"""

import numpy as np
import networkx as nx
from typing import List, Dict, Any, Optional


def find_k_shortest_paths(
    G: nx.Graph,
    source: int,
    target: int,
    K: int,
    weight: str = 'weight'
) -> List[List[int]]:
    """
    Find K simple shortest paths from source to target using Yen's algorithm.
    
    Parameters
    ----------
    G : nx.Graph
    source, target : int
    K : int
        Maximum number of paths to find.
    weight : str
        Edge weight attribute name.
    
    Returns
    -------
    paths : list of list of int
        List of paths (each path is a sequence of node IDs).
    """
    paths = []
    try:
        for i, path in enumerate(nx.shortest_simple_paths(G, source, target, weight=weight)):
            paths.append(path)
            if i + 1 >= K:
                break
    except nx.NetworkXNoPath:
        pass
    
    return paths


def compute_path_cost(G: nx.Graph, path: List[int], weight: str = 'weight') -> float:
    """Sum of edge weights along a path (routing cost)."""
    cost = 0.0
    for i in range(len(path) - 1):
        cost += G[path[i]][path[i + 1]][weight]
    return cost


def compute_path_gain(
    G: nx.Graph,
    path: List[int],
    noise_std: float = 0.0,
    rng: np.random.Generator = None
) -> float:
    """
    Compute effective channel gain g_mk for a path.
    
    g_mk = (1 / total_edge_cost) * exp(noise)
    
    Higher edge cost = longer/lossier path = lower channel gain.
    Log-normal noise models small-scale channel variations.
    
    Parameters
    ----------
    G : nx.Graph
    path : list of int
    noise_std : float
        Log-normal noise standard deviation (0 = deterministic).
    rng : np.random.Generator, optional
    
    Returns
    -------
    gain : float
        Positive channel gain.
    """
    cost = compute_path_cost(G, path)
    if cost <= 0:
        cost = 1e-6
    
    gain = 1.0 / cost
    
    if noise_std > 0 and rng is not None:
        noise = rng.normal(0, noise_std)
        gain *= np.exp(noise)
    
    return max(gain, 1e-10)


def get_path_edges(path: List[int]) -> List[tuple]:
    """Return list of undirected edges (min(u, v), max(u, v)) along a path."""
    edges = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edges.append((min(u, v), max(u, v)))
    return edges


def generate_all_candidates(
    G: nx.Graph,
    flows: List[Dict[str, Any]],
    K: int,
    noise_std: float = 0.0,
    rng: np.random.Generator = None
) -> Dict[str, Any]:
    """
    Generate complete candidate path structures for all flows.
    
    Parameters
    ----------
    G : nx.Graph
    flows : list of dict
        Flow definitions from graph_builder.generate_flows().
    K : int
        Number of candidate paths per flow.
    noise_std : float
        Log-normal noise standard deviation for channel gains.
    rng : np.random.Generator, optional
    
    Returns
    -------
    result : dict
        'all_paths' : list of list of list[int]
            all_paths[m][k] = node sequence for path k of flow m
        'path_gains' : np.ndarray shape (M, K)
            path_gains[m][k] = g_mk
        'path_costs' : np.ndarray shape (M, K)
            path_costs[m][k] = sum of edge weights
        'path_hops'  : np.ndarray shape (M, K)
            path_hops[m][k] = hop count (number of edges)
        'path_mask'  : np.ndarray shape (M, K) bool
            True if path exists
    """
    if rng is None:
        rng = np.random.default_rng()
    
    M = len(flows)
    all_paths = []
    path_gains = np.zeros((M, K))
    path_costs = np.zeros((M, K))
    path_hops = np.zeros((M, K), dtype=int)
    path_mask = np.zeros((M, K), dtype=bool)
    
    for m, flow in enumerate(flows):
        paths = find_k_shortest_paths(G, flow['source'], flow['dest'], K)
        
        while len(paths) < K:
            if len(paths) > 0:
                paths.append(paths[-1])
            else:
                raise ValueError(
                    f"No path found between source {flow['source']} and dest {flow['dest']}"
                )
        
        flow_paths = []
        for k in range(K):
            path = paths[k]
            flow_paths.append(path)
            path_gains[m, k] = compute_path_gain(G, path, noise_std, rng)
            path_costs[m, k] = compute_path_cost(G, path)
            path_hops[m, k] = len(path) - 1
            path_mask[m, k] = True
        
        all_paths.append(flow_paths)
    
    return {
        'all_paths': all_paths,
        'path_gains': path_gains,
        'path_costs': path_costs,
        'path_hops': path_hops,
        'path_mask': path_mask,
    }


if __name__ == '__main__':
    import yaml
    from graph_builder import build_graph, generate_flows
    
    with open('configs/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    rng = np.random.default_rng(config['seed'])
    G = build_graph(config, rng)
    
    M = config['flows']['num_flows']
    K = config['flows']['num_paths']
    flows = generate_flows(G, M, rng=rng)
    
    cand = generate_all_candidates(G, flows, K, noise_std=0.3, rng=rng)
    
    print(f"Flows: {M}, Paths per flow: {K}")
    print(f"Channel gain matrix g_mk:\n{cand['path_gains']}")
    print(f"Hop count matrix:\n{cand['path_hops']}")
