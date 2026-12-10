from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .graph_io import Graph, load_edge_list

try:
    import numba as nb

    _HAS_NUMBA = True
except Exception:
    nb = None
    _HAS_NUMBA = False


MASK64 = (1 << 64) - 1
_GAMMA = 0xD1342543DE82EF95


@dataclass(frozen=True)
class _CSR:
    n: int
    indptr: np.ndarray
    indices: np.ndarray
    inv_deg: np.ndarray


@dataclass(frozen=True)
class ProbeWalkResult:
    method: str
    estimate: float
    timings_ms: dict[str, float]
    n: int
    source: int
    target: int
    L: int
    R: int
    G: int
    m: int
    K: int
    seed: int
    workers: int
    use_numba: bool
    jit_warmup_ms: float

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["bst_2"] = self.estimate
        return out


def _build_csr(graph: Graph) -> _CSR:
    indptr = np.empty(graph.n + 1, dtype=np.int64)
    indptr[0] = 0
    total = 0
    for i, neighbors in enumerate(graph.adj):
        total += len(neighbors)
        indptr[i + 1] = total

    indices = np.empty(total, dtype=np.int32)
    pos = 0
    for neighbors in graph.adj:
        count = len(neighbors)
        if count:
            indices[pos : pos + count] = np.asarray(neighbors, dtype=np.int32)
            pos += count

    degree = np.asarray(graph.degree, dtype=np.int64)
    inv_deg = np.zeros(graph.n, dtype=np.float64)
    mask = degree > 0
    inv_deg[mask] = 1.0 / degree[mask]
    return _CSR(n=graph.n, indptr=indptr, indices=indices, inv_deg=inv_deg)


def _median(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot take median of an empty list")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _splitmix64_py(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z ^= z >> 30
    z = (z * 0xBF58476D1CE4E5B9) & MASK64
    z ^= z >> 27
    z = (z * 0x94D049BB133111EB) & MASK64
    z ^= z >> 31
    return z & MASK64


def _affine_params_py(seed: int, trial: int, n: int) -> tuple[int, int, int, int]:
    """Return parameters for an affine permutation over an even domain."""

    modulus = n if n % 2 == 0 else n + 1
    mixed = _splitmix64_py((seed ^ ((trial * _GAMMA) & MASK64)) & MASK64)
    a = int(mixed % modulus)
    if a % 2 == 0:
        a = (a + 1) % modulus
    if a == 0:
        a = 1
    while math.gcd(a, modulus) != 1:
        a = (a + 2) % modulus
        if a == 0:
            a = 1
    b = int(_splitmix64_py(mixed ^ 0x9E3779B97F4A7C15) % modulus)
    inva = pow(a, -1, modulus)
    return modulus, a, b, inva


def _sigma_base_py(i: int, seed: int, trial: int) -> float:
    value = (i ^ seed ^ ((trial * _GAMMA) & MASK64)) & MASK64
    return 1.0 if (_splitmix64_py(value) & 1) == 0 else -1.0


def _partner_index_py(i: int, modulus: int, a: int, b: int, inva: int) -> int:
    rank = (((i - b) % modulus) * inva) % modulus
    partner_rank = rank ^ 1
    return (a * partner_rank + b) % modulus


def _matched_pair_sign_py(
    i: int,
    n: int,
    seed: int,
    trial: int,
    modulus: int,
    a: int,
    b: int,
    inva: int,
) -> float:
    partner = _partner_index_py(i, modulus, a, b, inva)
    base = i if partner >= n or i < partner else partner
    sign = _sigma_base_py(base, seed, trial)
    return sign if partner >= n or i < partner else -sign


def _random_neighbor_py(state: int, start: int, end: int, indices: np.ndarray) -> tuple[int, int]:
    degree = end - start
    if degree <= 0:
        return state, -1
    threshold = ((1 << 64) - degree) % degree
    while True:
        state = _splitmix64_py(state)
        if state >= threshold:
            return state, int(indices[start + (state % degree)])


def _accumulate_moments_py(
    csr: _CSR,
    source: int,
    target: int,
    L: int,
    R: int,
    seed: int,
    trial: int,
) -> tuple[float, float]:
    sum_u = 0.0
    sum_u2 = 0.0
    modulus, a, b, inva = _affine_params_py(seed, trial, csr.n)
    state = _splitmix64_py((seed ^ (trial * 0x94D049BB133111EB)) & MASK64)

    for _ in range(R):
        x = source
        y = target
        value_x = csr.inv_deg[source] * _matched_pair_sign_py(
            source, csr.n, seed, trial, modulus, a, b, inva
        )
        value_y = csr.inv_deg[target] * _matched_pair_sign_py(
            target, csr.n, seed, trial, modulus, a, b, inva
        )
        for _ in range(L):
            state, nxt = _random_neighbor_py(
                state, int(csr.indptr[x]), int(csr.indptr[x + 1]), csr.indices
            )
            if nxt >= 0:
                x = nxt
            state, nxt = _random_neighbor_py(
                state, int(csr.indptr[y]), int(csr.indptr[y + 1]), csr.indices
            )
            if nxt >= 0:
                y = nxt
            value_x += csr.inv_deg[x] * _matched_pair_sign_py(
                x, csr.n, seed, trial, modulus, a, b, inva
            )
            value_y += csr.inv_deg[y] * _matched_pair_sign_py(
                y, csr.n, seed, trial, modulus, a, b, inva
            )
        diff = value_x - value_y
        sum_u += diff
        sum_u2 += diff * diff
    return sum_u, sum_u2


if _HAS_NUMBA:

    @nb.njit(cache=True)
    def _splitmix64(x):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z ^= z >> np.uint64(30)
        z *= np.uint64(0xBF58476D1CE4E5B9)
        z ^= z >> np.uint64(27)
        z *= np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
        return z

    @nb.njit(cache=True, inline="always")
    def _sigma_base(i, seed, trial):
        value = np.uint64(i) ^ np.uint64(seed) ^ (
            np.uint64(trial) * np.uint64(_GAMMA & MASK64)
        )
        return 1.0 if (_splitmix64(value) & np.uint64(1)) == np.uint64(0) else -1.0

    @nb.njit(cache=True, inline="always")
    def _partner_index(i, modulus, a, b, inva):
        rank = (((i - b) % modulus) * inva) % modulus
        partner_rank = rank ^ 1
        return (a * partner_rank + b) % modulus

    @nb.njit(cache=True, inline="always")
    def _matched_pair_sign(i, n, seed, trial, modulus, a, b, inva):
        partner = _partner_index(i, modulus, a, b, inva)
        base = i if partner >= n or i < partner else partner
        sign = _sigma_base(base, seed, trial)
        return sign if partner >= n or i < partner else -sign

    @nb.njit(cache=True)
    def _accumulate_moments_jit(
        indptr,
        indices,
        inv_deg,
        n,
        source,
        target,
        L,
        R,
        seed,
        trial,
        modulus,
        a,
        b,
        inva,
    ):
        sum_u = 0.0
        sum_u2 = 0.0
        state = _splitmix64(
            np.uint64(seed) ^ (np.uint64(trial) * np.uint64(0x94D049BB133111EB))
        )
        for _ in range(R):
            x = source
            y = target
            value_x = inv_deg[source] * _matched_pair_sign(
                source, n, seed, trial, modulus, a, b, inva
            )
            value_y = inv_deg[target] * _matched_pair_sign(
                target, n, seed, trial, modulus, a, b, inva
            )
            for _ in range(L):
                start = indptr[x]
                degree = int(indptr[x + 1] - start)
                if degree > 0:
                    bound = np.uint64(degree)
                    threshold = (np.uint64(0) - bound) % bound
                    while True:
                        state = _splitmix64(state)
                        if state >= threshold:
                            x = int(indices[start + int(state % bound)])
                            break

                start_y = indptr[y]
                degree_y = int(indptr[y + 1] - start_y)
                if degree_y > 0:
                    bound_y = np.uint64(degree_y)
                    threshold_y = (np.uint64(0) - bound_y) % bound_y
                    while True:
                        state = _splitmix64(state)
                        if state >= threshold_y:
                            y = int(indices[start_y + int(state % bound_y)])
                            break

                value_x += inv_deg[x] * _matched_pair_sign(
                    x, n, seed, trial, modulus, a, b, inva
                )
                value_y += inv_deg[y] * _matched_pair_sign(
                    y, n, seed, trial, modulus, a, b, inva
                )
            diff = value_x - value_y
            sum_u += diff
            sum_u2 += diff * diff
        return sum_u, sum_u2


class ProbeWalk:
    """ProbeWalk estimator for pairwise squared biharmonic distance."""

    name = "probewalk"

    def __init__(self) -> None:
        self._graph_cache: dict[str, Graph] = {}
        self._csr_cache: dict[str, _CSR] = {}
        self._jit_ready = False

    def _coerce_graph(self, graph: Graph | str | Path) -> tuple[str, Graph]:
        if isinstance(graph, Graph):
            key = f"object:{id(graph)}"
            return key, graph
        path = Path(graph)
        key = f"path:{path.resolve()}"
        cached = self._graph_cache.get(key)
        if cached is not None:
            return key, cached
        loaded = load_edge_list(path)
        self._graph_cache[key] = loaded
        return key, loaded

    def _get_csr(self, key: str, graph: Graph) -> _CSR:
        csr = self._csr_cache.get(key)
        if csr is None:
            csr = _build_csr(graph)
            self._csr_cache[key] = csr
        return csr

    def _jit_warmup_once(self, csr: _CSR, source: int, target: int, seed: int) -> float:
        if not _HAS_NUMBA or self._jit_ready:
            return 0.0
        modulus, a, b, inva = _affine_params_py(seed, -1, csr.n)
        start = time.perf_counter_ns()
        _accumulate_moments_jit(
            csr.indptr,
            csr.indices,
            csr.inv_deg,
            int(csr.n),
            int(source),
            int(target),
            1,
            2,
            int(seed),
            -1,
            int(modulus),
            int(a),
            int(b),
            int(inva),
        )
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        self._jit_ready = True
        return elapsed_ms

    def estimate(
        self,
        graph: Graph | str | Path,
        *,
        source: int,
        target: int,
        L: int = 8,
        R: int = 20,
        G: int = 5,
        m: int = 5,
        seed: int = 42,
        use_numba: bool = True,
        jit_warmup: bool = True,
    ) -> ProbeWalkResult:
        """Estimate the squared biharmonic distance between two nodes."""

        if L < 0:
            raise ValueError("L must be non-negative")
        if R < 2:
            raise ValueError("R must be at least 2")
        if G < 1 or m < 1:
            raise ValueError("G and m must be positive")

        key, loaded_graph = self._coerce_graph(graph)
        if loaded_graph.n < 2:
            raise ValueError("graph must contain at least two nodes")
        if source < 0 or source >= loaded_graph.n or target < 0 or target >= loaded_graph.n:
            raise ValueError("source/target out of range")
        if source == target:
            raise ValueError("source and target must be distinct")
        if loaded_graph.degree[source] == 0 or loaded_graph.degree[target] == 0:
            raise ValueError("source and target must both have non-zero degree")

        t0 = time.perf_counter_ns()
        csr = self._get_csr(key, loaded_graph)
        t1 = time.perf_counter_ns()

        run_numba = bool(use_numba and _HAS_NUMBA)
        warmup_ms = 0.0
        if run_numba and jit_warmup:
            warmup_ms = self._jit_warmup_once(csr, source, target, seed)

        group_means: list[float] = []
        group_sum = 0.0
        group_count = 0
        K = G * m

        t2 = time.perf_counter_ns()
        for trial in range(K):
            if run_numba:
                modulus, a, b, inva = _affine_params_py(seed, trial, csr.n)
                sum_u, sum_u2 = _accumulate_moments_jit(
                    csr.indptr,
                    csr.indices,
                    csr.inv_deg,
                    int(csr.n),
                    int(source),
                    int(target),
                    int(L),
                    int(R),
                    int(seed),
                    int(trial),
                    int(modulus),
                    int(a),
                    int(b),
                    int(inva),
                )
            else:
                sum_u, sum_u2 = _accumulate_moments_py(
                    csr, int(source), int(target), int(L), int(R), int(seed), int(trial)
                )

            sample = (sum_u * sum_u - sum_u2) / (R * (R - 1))
            group_sum += sample
            group_count += 1
            if group_count == m:
                group_means.append(group_sum / m)
                group_sum = 0.0
                group_count = 0

        estimate = _median(group_means)
        t3 = time.perf_counter_ns()

        timings = {
            "preprocessing": (t1 - t0) / 1_000_000.0,
            "random_walk": (t3 - t2) / 1_000_000.0,
            "key_algo": (t3 - t2) / 1_000_000.0,
            "total": (t3 - t0) / 1_000_000.0,
        }
        return ProbeWalkResult(
            method=self.name,
            estimate=float(estimate),
            timings_ms=timings,
            n=int(loaded_graph.n),
            source=int(source),
            target=int(target),
            L=int(L),
            R=int(R),
            G=int(G),
            m=int(m),
            K=int(K),
            seed=int(seed),
            workers=1,
            use_numba=run_numba,
            jit_warmup_ms=float(warmup_ms),
        )
