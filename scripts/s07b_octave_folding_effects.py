"""Structural consequences of folding octaves (Koma53 mod 53) in the transition networks.

Compares each core piece's octave-folded network with its primary, octave-resolved network.
Uses results/core/graph_metrics_base.csv and corpus_manifest.csv; writes
octave_folding_structural_effects.csv and octave_folding_merge_summary.csv to results/sensitivity.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.utils.common import p

S = p("results/sensitivity")
S.mkdir(parents=True, exist_ok=True)
b = pd.read_csv(p("results/core/graph_metrics_base.csv"))
c = pd.read_csv(p("results/core/corpus_manifest.csv"))
core = c[c.included_core].set_index("file_id")
prim = b[b.variant == "primary"].set_index("file_id").loc[core.index]
fold = b[b.variant == "octave_folded"].set_index("file_id").loc[core.index]
rows = []
for m in ["n_nodes", "n_edges", "total_weight", "density", "reciprocity", "weighted_reciprocity_r",
          "mean_node_entropy", "global_efficiency", "weighted_global_efficiency"]:
    d = fold[m] - prim[m]
    rows.append({"metric": m, "primary_median": prim[m].median(), "folded_median": fold[m].median(),
                 "median_change": d.median(), "median_rel_change": (d / prim[m]).median(),
                 "share_pieces_increase": (d > 1e-12).mean(), "share_pieces_decrease": (d < -1e-12).mean(),
                 "spearman_primary_vs_folded": prim[m].corr(fold[m], method="spearman")})
pd.DataFrame(rows).to_csv(S / "octave_folding_structural_effects.csv", index=False)
merge = {"pieces_with_any_node_merge": (fold.n_nodes < prim.n_nodes).mean(),
         "median_nodes_merged": (prim.n_nodes - fold.n_nodes).median(),
         "share_of_nodes_merged_total": 1 - fold.n_nodes.sum() / prim.n_nodes.sum(),
         "new_self_loops_removed_total(exact octave leaps)": int(core.n_octave_multiple_nonzero_pairs.sum()),
         "transitions_lost_to_new_self_loops_share": core.n_octave_multiple_nonzero_pairs.sum() / prim.total_weight.sum(),
         "edges_merged_share_total": 1 - fold.n_edges.sum() / prim.n_edges.sum()}
pd.Series(merge).to_csv(S / "octave_folding_merge_summary.csv", header=["value"])
print(pd.DataFrame(rows).round(3).to_string())
print(pd.Series(merge).round(4).to_string())
