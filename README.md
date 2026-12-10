# ProbeWalk

This repository contains the Python implementation of **ProbeWalk**, an estimator for pairwise squared biharmonic distance on unweighted graphs. ProbeWalk uses randomized probes, endpoint random walks, and median-of-means aggregation.

**Paper**: Dehong Zheng and Zhongzhi Zhang, [Efficient Evaluation of Biharmonic Distance on Graphs via Probe-Driven Random Walks](https://doi.org/10.1145/3862868.3871264), KDD 2027 Research Track.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional Numba acceleration:

```bash
pip install -e ".[fast]"
```

## Input Format

Graphs are undirected edge lists. The first non-comment line may be a single integer `n`; if omitted, `n` is inferred from the largest node id.

```text
5
0 1
1 2
2 3
3 4
4 0
```

Node ids should be non-negative integers. Self-loops and duplicate undirected edges are ignored by the loader.

## Run ProbeWalk

```python
from efficient_bd import ProbeWalk, load_edge_list

graph = load_edge_list("graph.edges")
result = ProbeWalk().estimate(
    graph,
    source=0,
    target=3,
    L=8,
    R=20,
    G=5,
    m=5,
    seed=42,
)

print(result.estimate)
print(result.timings_ms)
```

You can also build a graph directly in Python:

```python
from efficient_bd import ProbeWalk, from_edges

graph = from_edges(
    6,
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)],
)
result = ProbeWalk().estimate(graph, source=0, target=3)
print(result.estimate)
```

For small graphs, use the exact dense solver for sanity checks:

```python
from efficient_bd import biharmonic_distance_squared_exact

exact = biharmonic_distance_squared_exact(graph, 0, 3)
print(exact)
```

## Public Contents

```text
src/efficient_bd/probewalk.py   ProbeWalk estimator.
src/efficient_bd/graph_io.py    Graph loading, writing, and construction helpers.
src/efficient_bd/exact.py       Dense exact solver for small sanity checks.
figures/                       Selected paper figures.
```

The package intentionally has no `scripts/` or `examples/` directory. The quick-start snippets above are the public entry points.

## Figures

The `figures/` directory contains selected paper figures only. Raw figure inputs and figure-generation scripts are not included.
