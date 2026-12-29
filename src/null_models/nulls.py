"""Null models (after Di Marco et al. 2026, Methods 'Null models').

Null A (primary, `null_a_outdegree`): out-degree-constrained rewiring.  For every source
node i, its k_i out-edges are re-targeted to k_i distinct nodes drawn uniformly without
replacement from V \\ {i}.  Preserves: node set, every out-degree, simple-graph property
(no self-loops, no duplicate arcs).  The edge weights of node i travel with its edges
(assigned to the new targets in random order), hence out-strength and the per-node
outgoing weight multiset are also preserved.  In-degrees are NOT preserved.
The reference paper describes this null as 'rewiring of the edges, without considering
the weights ... akin to Maslov & Sneppen (2002)' and states that it preserves the
out-degree distribution.  The null-model code was not available in the study's public
repository, so this implementation is an approximation, not an exact replication.

Null A_MS (sensitivity, `null_a_maslov_sneppen`): directed Maslov-Sneppen double-edge swaps
(a->b, c->d) => (a->d, c->b), rejecting self-loops and duplicate arcs.  Preserves in- AND
out-degree sequences; weights travel with the source.

Null B (`null_b_weight_shuffle`): for every node, its observed outgoing weights are
randomly permuted over its existing out-edges.  Preserves the directed edge set, node set,
out-degree, out-strength and outgoing-weight multiset.
"""
from __future__ import annotations

import numpy as np


def null_a_outdegree(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    W = np.asarray(W)
    n = W.shape[0]
    R = np.zeros_like(W)
    for i in range(n):
        # exclude self-loop weight (primary nets are loop-free)
        row = W[i].copy()
        row[i] = 0
        w = row[row > 0]
        k = len(w)
        if k == 0:
            continue
        cand = np.delete(np.arange(n), i)
        tgt = rng.choice(cand, size=k, replace=False)
        R[i, tgt] = rng.permutation(w)
    return R


def null_a_maslov_sneppen(W: np.ndarray, rng: np.random.Generator, swaps_per_edge: int = 10) -> np.ndarray:
    R = np.asarray(W).copy()
    np.fill_diagonal(R, 0)
    src, dst = np.nonzero(R)
    m = len(src)
    if m < 2:
        return R
    for _ in range(swaps_per_edge * m):
        e1, e2 = rng.integers(0, m, size=2)
        if e1 == e2:
            continue
        a, b, c, d = src[e1], dst[e1], src[e2], dst[e2]
        if a == d or c == b or R[a, d] > 0 or R[c, b] > 0:
            continue
        wab, wcd = R[a, b], R[c, d]
        R[a, b] = 0
        R[c, d] = 0
        R[a, d] = wab
        R[c, b] = wcd
        dst[e1], dst[e2] = d, b
    return R


def null_b_weight_shuffle(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    R = np.asarray(W).copy()
    np.fill_diagonal(R, 0)
    for i in range(R.shape[0]):
        js = np.nonzero(R[i])[0]
        if len(js) > 1:
            R[i, js] = rng.permutation(R[i, js])
    return R


NULLS = {"A": null_a_outdegree, "B": null_b_weight_shuffle, "A_MS": null_a_maslov_sneppen}


def check_invariants(W: np.ndarray, R: np.ndarray, kind: str) -> dict:
    """Programmatic invariant verification for one null draw."""
    W = np.asarray(W).copy()
    np.fill_diagonal(W, 0)
    out = {
        "same_n_nodes": R.shape == W.shape,
        "no_self_loops": bool(np.all(np.diag(R) == 0)),
        "nonnegative": bool((R >= 0).all()),
        "out_degree_preserved": bool(np.array_equal((W > 0).sum(1), (R > 0).sum(1))),
        "out_strength_preserved": bool(np.array_equal(W.sum(1), R.sum(1))),
        "out_weight_multiset_preserved": all(
            np.array_equal(np.sort(W[i][W[i] > 0]), np.sort(R[i][R[i] > 0])) for i in range(W.shape[0])),
        "total_weight_preserved": int(W.sum()) == int(R.sum()),
    }
    # dense matrix representation cannot hold duplicate arcs; count of edges must match
    out["no_duplicate_arcs"] = int((R > 0).sum()) == int((W > 0).sum())
    if kind == "B":
        out["edge_set_preserved"] = bool(np.array_equal(W > 0, R > 0))
    if kind == "A_MS":
        out["in_degree_preserved"] = bool(np.array_equal((W > 0).sum(0), (R > 0).sum(0)))
    out["all_ok"] = all(v for v in out.values())
    return out
