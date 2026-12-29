"""Melodic transition network construction G_s = (V_s, E_s, W_s).

A network is stored as a light-weight `Net` object: an ordered node list (absolute Koma53
values, octave-resolved), and a dense integer weight matrix W (W[i, j] = number of
within-segment adjacent transitions node_i -> node_j).  Networks here are small
(|V| < 100), so dense matrices are the simplest exact representation.

Variants
* primary         : self-loops removed (w_ii = 0), isolated sounded-pitch nodes retained.
* selfloop        : sensitivity; w_ii kept.
* octave_folded   : sensitivity; node = Koma53 mod 53, self-loops (after folding) removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.preprocessing.sequence import ScoreSequence, adjacent_pairs


@dataclass
class Net:
    nodes: np.ndarray        # sorted node identities (int)
    W: np.ndarray            # (n, n) int64 weight matrix
    variant: str = "primary"

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def A(self) -> np.ndarray:
        return (self.W > 0).astype(np.int8)

    def edges(self) -> List[Tuple[int, int, int]]:
        ii, jj = np.nonzero(self.W)
        return [(int(self.nodes[i]), int(self.nodes[j]), int(self.W[i, j])) for i, j in zip(ii, jj)]


def net_from_pairs(node_values: Sequence[int], pairs: Sequence[Tuple[int, int]],
                   keep_self_loops: bool = False, variant: str = "primary") -> Net:
    nodes = np.array(sorted(set(int(v) for v in node_values)), dtype=np.int64)
    idx: Dict[int, int] = {int(v): i for i, v in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)), dtype=np.int64)
    for a, b in pairs:
        if a == b and not keep_self_loops:
            continue
        W[idx[a], idx[b]] += 1
    return Net(nodes, W, variant)


def build_network(ss: ScoreSequence, variant: str = "primary") -> Net:
    notes = [e.koma for e in ss.notes]
    pairs = adjacent_pairs(ss)
    if variant == "primary":
        return net_from_pairs(notes, pairs, False, variant)
    if variant == "selfloop":
        return net_from_pairs(notes, pairs, True, variant)
    if variant == "octave_folded":
        return net_from_pairs([k % 53 for k in notes], [(a % 53, b % 53) for a, b in pairs], False, variant)
    raise ValueError(variant)


def net_to_records(file_id: str, net: Net, nota_labels: Dict[int, str] | None = None):
    """Long-format node and edge records for parquet storage."""
    node_rec = [{"file_id": file_id, "variant": net.variant, "node": int(v),
                 "nota53": (nota_labels or {}).get(int(v), ""),
                 "out_degree": int((net.W[i] > 0).sum() - (net.W[i, i] > 0)),
                 "in_degree": int((net.W[:, i] > 0).sum() - (net.W[i, i] > 0)),
                 "out_strength": int(net.W[i].sum())}
                for i, v in enumerate(net.nodes)]
    edge_rec = [{"file_id": file_id, "variant": net.variant, "src": s, "dst": d, "weight": w}
                for s, d, w in net.edges()]
    return node_rec, edge_rec


def net_from_records(nodes: Sequence[int], edges: Sequence[Tuple[int, int, int]], variant="primary") -> Net:
    nodes = np.array(sorted(int(v) for v in nodes), dtype=np.int64)
    idx = {int(v): i for i, v in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)), dtype=np.int64)
    for s, d, w in edges:
        W[idx[int(s)], idx[int(d)]] = int(w)
    return Net(nodes, W, variant)
