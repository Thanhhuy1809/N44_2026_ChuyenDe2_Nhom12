"""
graph_builder.py - Communication Network Graph Generation
==========================================================
Generates random connected network topologies with positive edge weights.
Creates M random source-destination pairs as concurrent data flows.
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any


def build_graph(config: Dict[str, Any], rng: np.random.Generator = None) -> nx.Graph:
    """
    Generate a connected Erdos-Renyi graph with positive edge weights.
    
    Parameters
    ----------
    config : dict
        Network configuration (num_nodes, edge_prob, weight_min, weight_max).
    rng : np.random.Generator, optional
        Random number generator for reproducibility.
    
    Returns
    -------
    G : nx.Graph
        Connected graph with 'weight' attribute on each edge.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    net_cfg = config['network']
    N = net_cfg['num_nodes']
    p = net_cfg['edge_prob']
    w_min = net_cfg['weight_min']
    w_max = net_cfg['weight_max']
    
    max_attempts = 50
    for attempt in range(max_attempts):
        seed_val = int(rng.integers(0, 2**31))
        G = nx.erdos_renyi_graph(N, p, seed=seed_val)
        
        if nx.is_connected(G):
            break
    else:
        # Fallback: create random spanning tree then add extra random edges
        G = nx.random_tree(N, seed=int(rng.integers(0, 2**31)))
        nodes = list(G.nodes())
        num_extra = int(N * (N - 1) * p / 2) - G.number_of_edges()
        for _ in range(max(0, num_extra)):
            u, v = rng.choice(nodes, size=2, replace=False)
            if not G.has_edge(u, v):
                G.add_edge(u, v)
    
    # Assign positive weights to each edge
    for u, v in G.edges():
        G[u][v]['weight'] = float(rng.uniform(w_min, w_max))
    
    return G


def generate_flows(
    G: nx.Graph,
    M: int,
    w_min: float = 0.5,
    w_max: float = 2.0,
    rng: np.random.Generator = None
) -> List[Dict[str, Any]]:
    """
    Generate M data flows with random source-destination pairs and priority weights.
    
    Parameters
    ----------
    G : nx.Graph
        Connected network graph.
    M : int
        Number of data flows.
    w_min, w_max : float
        Range for generating priority weights w_m.
    rng : np.random.Generator, optional
        Random number generator.
    
    Returns
    -------
    flows : list of dict
        Each element contains {'source': int, 'dest': int, 'weight': float}.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    nodes = list(G.nodes())
    flows = []
    used_pairs = set()
    
    for _ in range(M):
        max_try = 100
        for _ in range(max_try):
            s, d = rng.choice(nodes, size=2, replace=False)
            s, d = int(s), int(d)
            if (s, d) not in used_pairs and nx.has_path(G, s, d):
                used_pairs.add((s, d))
                break
        
        w_m = float(rng.uniform(w_min, w_max))
        flows.append({
            'source': s,
            'dest': d,
            'weight': w_m
        })
    
    return flows


def get_flow_weights(flows: List[Dict[str, Any]]) -> np.ndarray:
    """Extract weight vector w from list of flows."""
    return np.array([f['weight'] for f in flows])


if __name__ == '__main__':
    import yaml
    
    with open('configs/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    rng = np.random.default_rng(config['seed'])
    
    G = build_graph(config, rng)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(G)}")
    
    M = config['flows']['num_flows']
    flows = generate_flows(G, M, rng=rng)
    for i, f in enumerate(flows):
        print(f"  Flow {i}: {f['source']} -> {f['dest']}, w = {f['weight']:.3f}")
