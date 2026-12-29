# SPDX-License-Identifier: GPL-3.0-only
#
# This file follows the graph2vec and Weisfeiler-Lehman hashing implementation of karateclub 1.3.3
# (https://github.com/benedekrozemberczki/karateclub, author: Benedek Rozemberczki), which is
# distributed under the GNU General Public License v3.0.  It was rewritten and extended by Semih Ay
# in December 2026.  It is distributed under the GPL v3.0 (LICENSES/GPL-3.0.txt), not under the MIT
# License that covers the rest of this repository.
"""graph2vec (Narayanan et al. 2017) re-implemented to match karateclub 1.3.3 `Graph2Vec`
defaults, because karateclub cannot be imported in the pinned environment (it pulls optional
dependencies such as pygsp / python-louvain and legacy networkx/numpy pins).

Faithful-to-karateclub semantics (variant 'g2v_undirected_degree'):
* graph treated as UNDIRECTED and UNWEIGHTED; initial node label = degree;
* Weisfeiler-Lehman relabelling for `wl_iterations` rounds, label = md5(own + sorted neighbours);
* every node label of every round is a 'word' of the graph 'document';
* PV-DBOW Doc2Vec (gensim) with vector_size=128, window=0, min_count=5, dm=0,
  sample=1e-4, epochs=10, alpha=0.025.
Information DISCARDED by this variant: edge direction, edge weights (transition counts),
absolute pitch identity (Koma53) of nodes.

A clearly labelled extension 'g2v_directed_pitchclass' (NOT original graph2vec) uses
directed out-neighbour WL with initial labels = Koma53 mod 53; it is exploratory only.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np


def _md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def wl_document(nodes: List[int], edges: List[tuple], iterations: int = 2, directed_pitch: bool = False) -> List[str]:
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    nbr = [set() for _ in range(n)]
    for s, d, _w in edges:
        if s == d:
            continue
        nbr[idx[s]].add(idx[d])
        if not directed_pitch:
            nbr[idx[d]].add(idx[s])
    if directed_pitch:
        feats = {i: str(int(nodes[i]) % 53) for i in range(n)}
    else:
        feats = {i: str(len(nbr[i])) for i in range(n)}
    words = list(feats.values())
    for _ in range(iterations):
        new = {}
        for i in range(n):
            new[i] = _md5("_".join([feats[i]] + sorted(feats[j] for j in nbr[i])))
        feats = new
        words += list(feats.values())
    return words


def graph2vec(docs: Dict[str, List[str]], dimensions=128, epochs=10, min_count=5, learning_rate=0.025,
              seed=42, workers=1) -> np.ndarray:
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    keys = list(docs)
    corpus = [TaggedDocument(words=docs[k], tags=[str(i)]) for i, k in enumerate(keys)]
    model = Doc2Vec(corpus, vector_size=dimensions, window=0, min_count=min_count, dm=0, sample=0.0001,
                    workers=workers, epochs=epochs, alpha=learning_rate, seed=seed)
    return np.vstack([model.dv[str(i)] for i in range(len(keys))])
