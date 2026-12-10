from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Graph:
    """Simple undirected graph stored as sorted adjacency lists."""

    n: int
    degree: list[int]
    adj: list[list[int]]

    @property
    def m(self) -> int:
        return sum(self.degree) // 2


def from_edges(n: int, edges: Iterable[tuple[int, int]]) -> Graph:
    """Build a simple undirected graph from zero-based integer edges."""

    if n < 0:
        raise ValueError("n must be non-negative")
    edge_set: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v:
            continue
        if u < 0 or v < 0 or u >= n or v >= n:
            raise ValueError(f"edge ({u}, {v}) is outside node range 0..{n - 1}")
        a, b = (u, v) if u < v else (v, u)
        edge_set.add((a, b))

    adj: list[list[int]] = [[] for _ in range(n)]
    degree = [0] * n
    for u, v in sorted(edge_set):
        adj[u].append(v)
        adj[v].append(u)
        degree[u] += 1
        degree[v] += 1

    for neighbors in adj:
        neighbors.sort()
    return Graph(n=n, degree=degree, adj=adj)


def load_edge_list(
    path: str | Path,
    *,
    relabel: bool = False,
    has_header: bool | str = "auto",
) -> Graph:
    """Load an undirected edge list.

    A first non-comment line with one integer is treated as the node count when
    `has_header` is true or "auto". Comment lines starting with "#", "%", or
    "//" are skipped. Self-loops and duplicate undirected edges are dropped.
    """

    path = Path(path)
    if has_header not in (True, False, "auto"):
        raise ValueError("has_header must be True, False, or 'auto'")

    header_n: int | None = None
    raw_edges: list[tuple[int, int]] = []
    first_data_line = True

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("#", "%", "//")):
                continue
            parts = stripped.split()
            if first_data_line and len(parts) == 1 and has_header in (True, "auto"):
                header_n = int(parts[0])
                if header_n < 0:
                    raise ValueError(f"negative node count on line {line_no}")
                first_data_line = False
                continue
            first_data_line = False
            if len(parts) < 2:
                raise ValueError(f"expected an edge on line {line_no}: {stripped!r}")
            try:
                u = int(parts[0])
                v = int(parts[1])
            except ValueError as exc:
                raise ValueError(f"node ids must be integers on line {line_no}") from exc
            raw_edges.append((u, v))

    if relabel:
        if header_n is not None:
            raise ValueError("relabel=True cannot preserve isolated nodes from a header")
        nodes = sorted({x for edge in raw_edges for x in edge})
        mapping = {old: new for new, old in enumerate(nodes)}
        edges = [(mapping[u], mapping[v]) for u, v in raw_edges]
        return from_edges(len(nodes), edges)

    if header_n is None:
        max_node = max((max(u, v) for u, v in raw_edges), default=-1)
        n = max_node + 1
    else:
        n = header_n
    return from_edges(n, raw_edges)


def write_edge_list(graph: Graph, path: str | Path) -> None:
    """Write a graph as `n` followed by one undirected edge per line."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{graph.n}\n")
        for u in range(graph.n):
            for v in graph.adj[u]:
                if u < v:
                    f.write(f"{u} {v}\n")
