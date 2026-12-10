from __future__ import annotations

import numpy as np

from .graph_io import Graph


def biharmonic_distance_squared_exact(
    graph: Graph,
    source: int,
    target: int,
    *,
    max_nodes: int = 512,
) -> float:
    """Compute exact squared biharmonic distance on small graphs.

    This dense solver is for validation only. It is intentionally separate from
    ProbeWalk and should not be used for large graphs.
    """

    if graph.n > max_nodes:
        raise ValueError(f"exact dense solver is limited to {max_nodes} nodes")
    if source < 0 or source >= graph.n or target < 0 or target >= graph.n:
        raise ValueError("source/target out of range")
    if source == target:
        return 0.0

    adjacency = np.zeros((graph.n, graph.n), dtype=float)
    for u in range(graph.n):
        for v in graph.adj[u]:
            adjacency[u, v] = 1.0
    degree = adjacency.sum(axis=1)
    laplacian = np.diag(degree) - adjacency
    lap_pinv = np.linalg.pinv(laplacian, rcond=1e-10)
    diff = np.zeros(graph.n, dtype=float)
    diff[source] = 1.0
    diff[target] = -1.0
    vector = lap_pinv @ diff
    return float(vector @ vector)
