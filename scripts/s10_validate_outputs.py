"""Automated audit of saved outputs, with determinism and re-computation checks.

Needs the outputs of all core stages, including the figures (s08).  The expected corpus sizes are
those of SymbTr v3.0.  Writes results/core/output_validation_checks.csv (one row per check, PASS/FAIL + detail).
The exit code is 0 only if every check passes; see src/utils/validation.py."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import pandas as pd

from src.metrics.network_metrics import compute_metrics
from src.networks.build import build_network
from src.null_models.nulls import NULLS
from src.preprocessing.parser import parse_file
from src.preprocessing.sequence import extract_sequence
from src.utils.common import load_config, p
from src.utils.validation import CheckReport

cfg = load_config()
R, D = p("results/core"), p("data/processed")
report = CheckReport(R / "output_validation_checks.csv")
chk = report.add

inv = pd.read_csv(p("data/manifests/raw_file_inventory.csv"))
c = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
core = c[c.included_core]
chk("3000 raw files with unique SHA-256", len(inv) == 3000 and inv.sha256.is_unique, f"n={len(inv)}, dup={inv.sha256.duplicated().sum()}")
chk("min valid notes over CORE files >= 20 (all-files min reported)", core.n_valid_notes.min() >= 20, f"core min={core.n_valid_notes.min()}, all-files min={c.n_valid_notes.min()}")
chk("core = 3000 - exclusions", len(core) == 3000 - (c.exclusion_reason.fillna("") != "").sum(), len(core))
gm = pd.read_csv(R / "graph_metrics.csv")
chk("graph_metrics ids == core ids", set(gm.file_id) == set(core.file_id) and gm.file_id.is_unique, len(gm))
num = gm.select_dtypes("number")
chk("no NaN/inf in graph_metrics", np.isfinite(num.to_numpy()).all(), int((~np.isfinite(num.to_numpy())).sum()))
chk("Experiment A n = 2560", core.expA_form.sum() == 2560, core.expA_form.sum())
chk("Experiment B n = 1967", core.top20_makam.sum() == 1967, core.top20_makam.sum())
gd = pd.read_csv(R / "group_descriptives.csv")
chk("group descriptive n sums match populations",
    gd[gd.experiment == "A"].n.sum() == 2560 and gd[gd.experiment == "B"].n.sum() == 1967)
# independent re-computation from raw files (60 random core pieces)
rng = np.random.default_rng(0)
sample = rng.choice(core.file_id.to_numpy(), 60, replace=False)
base = pd.read_csv(R / "graph_metrics_base.csv").query("variant == 'primary'").set_index("file_id")
maxdiff, nxdiff = 0.0, 0.0
for fid in sample:
    net = build_network(extract_sequence(parse_file(p(cfg["dataset"]["txt_dir"]) / f"{fid}.txt")))
    m = compute_metrics(net.W)
    for k in ["density", "reciprocity", "weighted_reciprocity_r", "mean_node_entropy", "global_efficiency",
              "weighted_global_efficiency"]:
        maxdiff = max(maxdiff, abs(m[k] - base.at[fid, k]))
    # independent networkx implementation of efficiency and density
    G = nx.DiGraph()
    G.add_nodes_from(range(net.n))
    for i, j in zip(*np.nonzero(net.W)):
        G.add_edge(int(i), int(j), weight=int(net.W[i, j]))
    n = net.n
    eff_w = sum(1 / d for i, dd in nx.all_pairs_dijkstra_path_length(G, weight="weight") for j, d in dd.items() if i != j) / (n * (n - 1))
    eff = sum(1 / d for i, dd in nx.all_pairs_shortest_path_length(G) for j, d in dd.items() if i != j) / (n * (n - 1))
    nxdiff = max(nxdiff, abs(eff_w - m["weighted_global_efficiency"]), abs(eff - m["global_efficiency"]),
                 abs(nx.density(G) - m["density"]))
chk("re-parse of 60 pieces reproduces saved metrics", maxdiff < 1e-12, maxdiff)
chk("networkx independent efficiency/density agree (60 pieces)", nxdiff < 1e-12, nxdiff)
# null determinism: regenerate 3 pieces' first draws
draws = pd.read_parquet(R / "null_model_draws.parquet", filters=[("file_id", "in", list(sample[:3]))])
nodes = pd.read_parquet(D / "network_nodes.parquet").query("variant == 'primary'")
edges = pd.read_parquet(D / "network_edges.parquet").query("variant == 'primary'")
from src.networks.build import net_from_records
ok = True
for fid in sample[:3]:
    net = net_from_records(nodes[nodes.file_id == fid].node.tolist(),
                           list(edges[edges.file_id == fid][["src", "dst", "weight"]].itertuples(index=False)))
    for nk, code in [("A", 1), ("B", 2)]:
        rg = np.random.default_rng(np.random.SeedSequence([cfg["null_models"]["base_seed"],
                                                             int(hashlib.sha256(fid.encode()).hexdigest()[:8], 16), code]))
        Rm = NULLS[nk](net.W, rg)
        v = compute_metrics(Rm)["weighted_global_efficiency"]
        saved = draws[(draws.file_id == fid) & (draws["null"] == nk) & (draws.draw == 0)].weighted_global_efficiency.iloc[0]
        ok &= abs(v - saved) < 1e-12
chk("null draws reproducible from documented seeds", ok)
# CV split integrity
sm = pd.read_csv(R / "classification_split_manifest.csv.gz")
ok1 = all(g.file_id_test.is_unique for _, g in sm.groupby(["task", "scheme", "repeat"]))
chk("each piece tested exactly once per CV repeat", ok1)
comp = c.set_index("file_id").composer.fillna("")
bad = 0
for (task, sch, rep), g in sm[sm.scheme == "composer_disjoint"].groupby(["task", "scheme", "repeat"]):
    for f, h in g.groupby("fold"):
        test_c = set(comp.loc[h.file_id_test]) - {""}
        train_ids = set(g.file_id_test) - set(h.file_id_test)
        bad += len(test_c & (set(comp.loc[list(train_ids)]) - {""}))
chk("composer-disjoint folds share no named composer", bad == 0, bad)
fb = pd.read_csv(R / "representation_fold_scores.csv")
chk("fold scores within [0,1]", fb[["macro_f1", "accuracy"]].stack().between(0, 1).all())
# figure / table consistency
f2 = pd.read_csv(p("figures/data/fig02_makam_form_counts.csv"))
mk = pd.read_csv(R / "makam_counts.csv")
chk("fig02 data equals makam_counts", f2[f2.kind == "makam"].set_index("makam").n.equals(mk.head(30).set_index("makam").n))
nr = pd.read_csv(R / "null_model_results.csv")
chk("no infinite z", not np.isinf(nr.z.dropna()).any())
chk("invariant metrics have NaN z", nr[nr.invariant_equal_observed.astype(bool)].z.isna().all())
for f in ["omnibus_test_results", "pairwise_test_results", "adjusted_pairwise_contrasts", "effect_sizes"]:
    x = pd.read_csv(R / f"{f}.csv")
    pc = [col for col in x.columns if col in ("p", "p_holm", "p_adj", "p_holm_within_family", "p_perm")]
    chk(f"{f}: p-values within [0,1]", x[pc].stack().dropna().between(0, 1).all() if pc else True)
ia = pd.read_csv(R / "interaction_assessment.csv")
chk("interaction tests full-rank and error-free", ("error" not in ia or ia.error.isna().all()) and ia.cell_model_full_rank.all())
report.finish()
