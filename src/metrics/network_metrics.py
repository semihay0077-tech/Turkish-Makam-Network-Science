"""Network metrics (definitions follow Di Marco et al. 2026, Methods).

All functions take a dense weight matrix W (n x n, non-negative integer counts).
Primary networks are loop-free (diag(W) == 0).  For loop-inclusive sensitivity networks
the `loops=True` conventions described in docs/methodology.md apply.

Undefined values are returned as NaN, never as an arbitrary number.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.sparse.csgraph import shortest_path

NAN = float("nan")


def _offdiag(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=float).copy()
    np.fill_diagonal(W, 0.0)
    return W


def n_edges(W, loops: bool = False) -> int:
    W = np.asarray(W)
    return int((W > 0).sum()) if loops else int((_offdiag(W) > 0).sum())


def density(W, loops: bool = False) -> float:
    """|E| / (|V|(|V|-1)) for loop-free graphs; |E| / |V|^2 when loops are allowed."""
    n = W.shape[0]
    if loops:
        return n_edges(W, True) / (n * n) if n >= 1 else NAN
    if n < 2:
        return NAN
    return n_edges(W) / (n * (n - 1))


def reciprocity_fraction(W) -> float:
    """r = L<->/L : fraction of (off-diagonal) edges whose reverse edge exists."""
    A = _offdiag(W) > 0
    L = A.sum()
    if L == 0:
        return NAN
    return float((A & A.T).sum() / L)


def reciprocity_gl(W) -> float:
    """Garlaschelli-Loffredo reciprocity rho = (r - a) / (1 - a), a = density (Di Marco eq. 1)."""
    n = W.shape[0]
    if n < 2:
        return NAN
    r = reciprocity_fraction(W)
    a = density(W)
    if math.isnan(r) or a >= 1.0:
        return NAN
    return (r - a) / (1 - a)


def weighted_reciprocity_r(W) -> float:
    """Squartini et al. (2013) r = W<-> / W with W<-> = sum_{i!=j} min(w_ij, w_ji)."""
    W = _offdiag(W)
    tot = W.sum()
    if tot == 0:
        return NAN
    return float(np.minimum(W, W.T).sum() / tot)


def weighted_reciprocity_rho(r_obs: float, r_null_mean: float) -> float:
    """Di Marco et al.: rho_w = (r - r_NM) / (1 - r_NM)."""
    if any(math.isnan(x) for x in (r_obs, r_null_mean)) or r_null_mean >= 1.0:
        return NAN
    return (r_obs - r_null_mean) / (1 - r_null_mean)


def node_entropies(W, loops: bool = False):
    """Return (H_norm per node or NaN, out-degree per node).

    p_ij = w_ij / sum_j w_ij;  H_i = -sum p log p / log k_i, defined only for k_i >= 2."""
    W = np.asarray(W, dtype=float) if loops else _offdiag(W)
    n = W.shape[0]
    H = np.full(n, np.nan)
    k = (W > 0).sum(axis=1)
    for i in range(n):
        if k[i] >= 2:
            w = W[i][W[i] > 0]
            p = w / w.sum()
            H[i] = float(-(p * np.log(p)).sum() / math.log(k[i]))
    return H, k


def mean_node_entropy(W, loops: bool = False, convention: str = "alln") -> float:
    """Normalized mean node entropy.

    PRIMARY: 'alln' - Di Marco et al. average H_i over all N vertices;
    the article does not specify H_i for k_i <= 1 (log k_i = 0), so H_i := 0 for k_i in {0, 1} is an
    explicitly documented operational convention.  NaN for graphs with |V| < 2.

    convention 'k2' (sensitivity): mean over nodes with out-degree >= 2 (where log k_i > 0).
    convention 'k1zero'         : H_i := 0 for k_i == 1; mean over nodes with k_i >= 1.
    convention 'alln'           : H_i := 0 for k_i <= 1; mean over all |V| nodes.
    """
    H, k = node_entropies(W, loops)
    n = len(k)
    if n == 0:
        return NAN
    if convention == "k2":
        m = k >= 2
        return float(H[m].mean()) if m.any() else NAN
    if convention == "k1zero":
        m = k >= 1
        if not m.any():
            return NAN
        return float(np.where(k >= 2, H, 0.0)[m].mean())
    if convention == "alln":
        return float(np.where(k >= 2, H, 0.0).mean()) if n >= 2 else NAN
    raise ValueError(convention)


def _efficiency_from_lengths(L: np.ndarray) -> float:
    n = L.shape[0]
    if n < 2:
        return NAN
    D = shortest_path(L, method="D", directed=True)   # dense input: zeros are non-edges
    with np.errstate(divide="ignore"):
        inv = 1.0 / D
    inv[~np.isfinite(inv)] = 0.0                     # disconnected pairs contribute 0
    np.fill_diagonal(inv, 0.0)
    return float(inv.sum() / (n * (n - 1)))


def global_efficiency(W) -> float:
    """Latora-Marchiori directed global efficiency, unit edge lengths."""
    return _efficiency_from_lengths((_offdiag(W) > 0).astype(float))


def weighted_global_efficiency(W) -> float:
    """Primary (reference-study convention, igraph semantics): raw transition counts are
    edge LENGTHS.  E_w = 1/(n(n-1)) sum_{i!=j} 1/d^w_ij."""
    return _efficiency_from_lengths(_offdiag(W))


def weighted_global_efficiency_inverse(W) -> float:
    """Sensitivity only: edge length = 1 / w_ij (frequent transitions are 'short')."""
    W = _offdiag(W)
    L = np.zeros_like(W)
    m = W > 0
    L[m] = 1.0 / W[m]
    return _efficiency_from_lengths(L)


PRIMARY_METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity_r",
                   "mean_node_entropy", "global_efficiency", "weighted_global_efficiency"]


def compute_metrics(W, loops: bool = False) -> Dict[str, float]:
    W = np.asarray(W)
    n = W.shape[0]
    _, k = node_entropies(W, loops)
    return {
        "n_nodes": n,
        "n_edges": n_edges(W, loops),
        "total_weight": int(np.asarray(W).sum() if loops else _offdiag(W).sum()),
        "density": density(W, loops),
        "reciprocity_fraction": reciprocity_fraction(W),
        "reciprocity": reciprocity_gl(W),
        "weighted_reciprocity_r": weighted_reciprocity_r(W),
        "mean_node_entropy": mean_node_entropy(W, loops, "alln"),          # primary
        "mean_node_entropy_k2": mean_node_entropy(W, loops, "k2"),          # sensitivity
        "mean_node_entropy_k1zero": mean_node_entropy(W, loops, "k1zero"),  # sensitivity
        "n_nodes_outdeg0": int((k == 0).sum()),
        "n_nodes_outdeg1": int((k == 1).sum()),
        "n_nodes_outdeg2plus": int((k >= 2).sum()),
        "global_efficiency": global_efficiency(W),
        "weighted_global_efficiency": weighted_global_efficiency(W),
        "weighted_global_efficiency_inverse": weighted_global_efficiency_inverse(W),
    }
