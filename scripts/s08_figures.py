"""Figures 1-20, drawn from saved outputs only.
Every figure is exported as PNG (300 dpi), PDF and SVG, and its underlying numbers are saved to
figures/data/<name>.csv.  Usage: python scripts/s08_figures.py
Palette: fixed categorical order, sequential blue ramp,
diverging blue<->red with gray midpoint.  Categorical colour is used for at most 8 series; larger
groupings are shown on axes (small multiples / heatmaps) or folded into 'Other'.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram, linkage

from src.networks.build import net_from_records
from src.utils.common import p

warnings.filterwarnings("ignore")
R, D, S, F = p("results/core"), p("data/processed"), p("results/sensitivity"), p("figures")
(F / "data").mkdir(parents=True, exist_ok=True)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#b3b3b3"
INK, INK2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#f4f9ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c0282a"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.family": "DejaVu Sans", "svg.fonttype": "none"})
METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]
LAB = {"n_nodes": "Nodes |V| (distinct Koma53 pitches)", "density": "Density", "reciprocity": "Reciprocity ρ",
       "weighted_reciprocity": "Weighted reciprocity ρ_w", "mean_node_entropy": "Mean normalized node entropy (all nodes)",
       "global_efficiency": "Global efficiency", "weighted_global_efficiency": "Weighted global efficiency"}
FORM_TR = {"sarki": "şarkı", "turku": "türkü", "sazsemaisi": "saz semaisi", "kupe": "küpe", "pesrev": "peşrev",
           "aranagme": "aranağme", "beste": "beste", "ilahi": "ilâhî", "agirsemai": "ağır semai",
           "yuruksemai": "yürük semai", "fantezi": "fantezi"}
manifest = []


def save(fig, name, data: pd.DataFrame, caption: str, script="scripts/s08_figures.py"):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(F / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(F / "data" / f"{name}.csv", index=False)
    manifest.append({"figure": name, "files": f"figures/{name}.png|pdf|svg", "data": f"figures/data/{name}.csv",
                     "script": script, "caption": caption})


corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
core = corpus[corpus.included_core].copy()
gm = pd.read_csv(R / "graph_metrics.csv")
df = core.merge(gm[["file_id"] + METRICS + ["weighted_reciprocity_r"]], on="file_id")
A = df[df.expA_form].copy()
A["form_lbl"] = A.form.map(FORM_TR)
B = df[df.top20_makam].copy()
forder = A.form.value_counts().index.tolist()
morder = B.makam.value_counts().index.tolist()

# ---------- Fig 1: processing flow ----------
ex = corpus.exclusion_reason.fillna("").replace("", "included").value_counts()
steps = [("SymbTr v3.0 TXT files", len(corpus)), ("parsed successfully", len(corpus) - int(ex.get("parse_error", 0))),
         ("excluded: didactic labels (seyir, örnek öz)", int(ex.get("didactic_form_label", 0))),
         ("excluded: exact musical duplicates", int(ex.get("exact_musical_duplicate", 0))),
         ("excluded: too short / no transitions", int(ex.get("too_few_valid_notes", 0) + ex.get("no_nonself_transitions", 0) + ex.get("too_few_nodes", 0))),
         ("core corpus", int(corpus.included_core.sum())),
         (f"Experiment A: {A.form.nunique()} forms with n ≥ 30", len(A)),
         (f"Experiment B: top-20 makams (n ≥ 20)", len(B))]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.axis("off")
for i, (t, n) in enumerate(steps):
    y = 1 - i * 0.125
    excl = t.startswith("excluded")
    ax.add_patch(plt.Rectangle((0.08 if not excl else 0.5, y - 0.09), 0.4 if not excl else 0.45, 0.08,
                               fc="#f4f9ff" if not excl else "#fafafa", ec="#84b9f3" if not excl else OTHER, lw=1))
    ax.text(0.1 if not excl else 0.52, y - 0.05, f"{t}\nn = {n:,}", va="center", fontsize=8, color=INK)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
save(fig, "fig01_processing_flow", pd.DataFrame(steps, columns=["step", "n"]),
     "Corpus processing flow from the 3,000 SymbTr v3.0 TXT files to the analysis populations.")

# ---------- Fig 2: makam & form counts ----------
mk = pd.read_csv(R / "makam_counts.csv").head(30)
fm = pd.read_csv(R / "form_counts.csv").head(20)
fig, axs = plt.subplots(1, 2, figsize=(10, 5.5))
axs[0].barh(mk.makam[::-1], mk.n[::-1], color=[CAT[0] if e else OTHER for e in mk.top20_eligible[::-1]], height=0.7)
axs[0].set_xlabel("Pieces in core corpus"); axs[0].set_title("30 most frequent makams (blue = Experiment B)", loc="left")
axs[1].barh([FORM_TR.get(f, f) for f in fm.form[::-1]], fm.n[::-1], color=[CAT[0] if e else OTHER for e in fm.expA_eligible[::-1]], height=0.7)
axs[1].set_xscale("log"); axs[1].set_xlabel("Pieces in core corpus (log scale)")
axs[1].set_title("20 most frequent forms (blue = Experiment A, n ≥ 30)", loc="left")
for a in axs: a.grid(axis="y", visible=False)
save(fig, "fig02_makam_form_counts", pd.concat([mk.assign(kind="makam"), fm.assign(kind="form")]),
     "Group sizes after cleaning. Bars in blue are eligible for Experiments B and A respectively; taksim (n = 11) does not meet the n ≥ 30 form threshold.")

# ---------- Fig 3: makam x form heatmap ----------
ct = pd.crosstab(B[B.expA_form].makam, B[B.expA_form].form).reindex(index=morder, columns=forder).fillna(0)
fig, ax = plt.subplots(figsize=(7.5, 7))
im = ax.imshow(ct.values, cmap=SEQ, aspect="auto", norm=matplotlib.colors.LogNorm(vmin=1, vmax=ct.values.max()))
ax.set_xticks(range(len(forder)), [FORM_TR[f] for f in forder], rotation=45, ha="right")
ax.set_yticks(range(len(morder)), morder); ax.grid(False)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        v = int(ct.values[i, j])
        if v: ax.text(j, i, v, ha="center", va="center", fontsize=6.5, color="white" if v > 40 else INK)
fig.colorbar(im, ax=ax, label="pieces (log colour scale)", shrink=0.6)
ax.set_title("Makam × form support (cells ≥ 5 enter the interaction sub-design)", loc="left")
save(fig, "fig03_makam_form_heatmap", ct.reset_index(), "Contingency of top-20 makams and Experiment-A forms; the design is highly unbalanced (şarkı dominates).")

# ---------- Fig 4: length distributions ----------
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
data = [A[A.form == f].n_valid_notes for f in forder]
axs[0].boxplot(data, vert=True, labels=[FORM_TR[f] for f in forder], showfliers=False, widths=0.6,
               medianprops=dict(color=CAT[1], lw=2), boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
axs[0].set_yscale("log"); axs[0].set_ylabel("Valid note events per piece (log)"); axs[0].tick_params(axis="x", rotation=45)
axs[0].set_title("Note-event counts by form", loc="left")
axs[1].hist(np.log10(core.total_duration), bins=40, color=CAT[0], edgecolor="white", linewidth=0.5)
axs[1].set_xlabel("log10 total notated duration (whole-note units)"); axs[1].set_ylabel("Pieces")
axs[1].set_title("Score duration, core corpus", loc="left")
save(fig, "fig04_length_distributions", A[["file_id", "form", "n_valid_notes", "total_duration"]],
     "Score length differs strongly between forms (e.g. küpe and aranağme are short, peşrev and saz semaisi long), motivating length adjustment.")

# ---------- Fig 5: representative networks ----------
nodes = pd.read_parquet(D / "network_nodes.parquet"); edges = pd.read_parquet(D / "network_edges.parquet")
nodes, edges = nodes[nodes.variant == "primary"], edges[edges.variant == "primary"]
picks = []
for f in ["sarki", "pesrev", "turku", "sazsemaisi"]:
    x = A[(A.form == f) & (A.makam.isin(["hicaz", "rast", "nihavent", "ussak"]))]
    med = x.n_valid_notes.median()
    picks.append(x.iloc[(x.n_valid_notes - med).abs().argsort().iloc[0]].file_id)
fig, axs = plt.subplots(1, 4, figsize=(14, 4))
rows = []
for ax, fid in zip(axs, picks):
    nd = nodes[nodes.file_id == fid]; ed = edges[edges.file_id == fid]
    net = net_from_records(nd.node.tolist(), list(ed[["src", "dst", "weight"]].itertuples(index=False)))
    G = nx.DiGraph()
    lab = dict(zip(nd.node, nd.nota53))
    for v in net.nodes: G.add_node(int(v))
    for s_, d_, w in net.edges(): G.add_edge(s_, d_, weight=w)
    pos = nx.circular_layout(sorted(G.nodes()))
    w = np.array([G[u][v]["weight"] for u, v in G.edges()])
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.4 + 2.5 * w / w.max(), edge_color=CAT[0], alpha=0.6, arrowsize=6,
                           connectionstyle="arc3,rad=0.15")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=180, node_color="white", edgecolors=INK2, linewidths=0.8)
    nx.draw_networkx_labels(G, pos, {k: lab.get(k, k) for k in G.nodes()}, ax=ax, font_size=5.5)
    m = gm.set_index("file_id").loc[fid]
    meta = core.set_index("file_id").loc[fid]
    ax.set_title(f"{meta.makam} {FORM_TR[meta.form]}\n|V|={int(m.n_nodes)}, E_w={m.weighted_global_efficiency:.3f}, H={m.mean_node_entropy:.2f}", fontsize=8)
    ax.axis("off")
    rows += [{"file_id": fid, "src": s_, "dst": d_, "weight": w_} for s_, d_, w_ in net.edges()]
save(fig, "fig05_representative_networks", pd.DataFrame(rows),
     "Representative melodic transition networks (nodes = absolute Koma53 pitches ordered clockwise by pitch, labelled with Nota53; edge width ∝ transition count). Pieces chosen deterministically as median-length examples.")

# ---------- Fig 6/7: metric distributions by form / makam ----------
for nm, d, col, order, lbl in [("fig06_metrics_by_form", A, "form", forder, FORM_TR), ("fig07_metrics_by_makam", B, "makam", morder, None)]:
    fig, axs = plt.subplots(len(METRICS), 1, figsize=(9 if col == "form" else 12, 15), sharex=True)
    for ax, m in zip(axs, METRICS):
        data = [d.loc[d[col] == g, m].dropna() for g in order]
        ax.boxplot(data, showfliers=False, widths=0.6, medianprops=dict(color=CAT[1], lw=2),
                   boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        ax.set_ylabel(LAB[m], fontsize=7, rotation=0, ha="right", va="center")
    axs[-1].set_xticks(range(1, len(order) + 1), [lbl[g] if lbl else g for g in order], rotation=45, ha="right")
    axs[0].set_title(f"Primary network metrics by {col} (groups ordered by size; boxes = IQR, whiskers 1.5×IQR)", loc="left")
    save(fig, nm, d[["file_id", col] + METRICS],
         f"Distributions of the seven primary network metrics by {col}. Unadjusted; see adjusted models for makam/length-controlled contrasts.")

# ---------- Fig 8: metric correlations & metric vs length ----------
cc = df[METRICS + ["n_valid_notes"]].corr(method="spearman")
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
im = axs[0].imshow(cc.values, cmap=DIV, vmin=-1, vmax=1)
axs[0].set_xticks(range(len(cc)), [c.replace("_", " ") for c in cc.columns], rotation=45, ha="right", fontsize=7)
axs[0].set_yticks(range(len(cc)), [c.replace("_", " ") for c in cc.columns], fontsize=7); axs[0].grid(False)
for i in range(len(cc)):
    for j in range(len(cc)):
        axs[0].text(j, i, f"{cc.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color=INK)
fig.colorbar(im, ax=axs[0], shrink=0.7, label="Spearman ρ")
axs[0].set_title("Metric inter-correlations (core corpus)", loc="left")
top = A.form.value_counts().index[:4]
for i, f in enumerate(top):
    x = A[A.form == f]
    axs[1].scatter(x.n_valid_notes, x.weighted_global_efficiency, s=8, color=CAT[i], alpha=0.5, label=FORM_TR[f], edgecolors="none")
axs[1].set_xscale("log"); axs[1].set_xlabel("Valid note events (log)"); axs[1].set_ylabel("Weighted global efficiency")
axs[1].legend(frameon=False, markerscale=2); axs[1].set_title("Weighted efficiency vs length (4 largest forms)", loc="left")
save(fig, "fig08_metric_correlations_length", cc.reset_index(),
     "Left: Spearman correlations among metrics and length. Right: weighted efficiency decreases with piece length (raw counts as edge lengths), a mechanical dependence controlled in adjusted models.")

# ---------- Fig 9: observed vs null ----------
nr = pd.read_csv(R / "null_model_results.csv")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"wspace": 0.75})
for ax, (nl, met, ttl) in zip(axs[:2], [("A", "global_efficiency", "Global efficiency vs Null A (out-degree rewiring)"),
                                         ("B", "weighted_global_efficiency", "Weighted efficiency vs Null B (weight reshuffle)")]):
    x = nr[(nr.null == nl) & (nr.metric == met)]
    ax.scatter(x.null_mean, x.observed, s=5, color=CAT[0], alpha=0.35, edgecolors="none")
    lo, hi = min(x.null_mean.min(), x.observed.min()), max(x.null_mean.max(), x.observed.max())
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.set_xlabel("Null-model mean (100 draws)"); ax.set_ylabel("Observed"); ax.set_title(ttl, loc="left", fontsize=8)
zz = nr[~nr.invariant_equal_observed.astype(bool) & nr.null.isin(["A", "B"]) & nr.metric.isin(
    ["global_efficiency", "weighted_global_efficiency", "reciprocity", "weighted_reciprocity_r"])]
grp = [(n, m) for n in ["A", "B"] for m in ["global_efficiency", "weighted_global_efficiency", "reciprocity", "weighted_reciprocity_r"]
       if len(zz[(zz.null == n) & (zz.metric == m)])]
axs[2].boxplot([zz[(zz.null == n) & (zz.metric == m)].z.dropna().clip(-30, 30) for n, m in grp], vert=False, showfliers=False,
               medianprops=dict(color=CAT[1], lw=2))
axs[2].set_yticks(range(1, len(grp) + 1), [f"Null {n}: {m.replace('_', ' ')}" for n, m in grp], fontsize=7)
axs[2].axvline(0, color=INK2, lw=1); axs[2].set_xlabel("z = (observed − null mean)/null SD")
axs[2].set_title("Standardized deviations (non-invariant metrics only)", loc="left", fontsize=8)
save(fig, "fig09_observed_vs_null", nr[nr.null.isin(["A", "B"])],
     "Observed metrics vs null-model baselines. Metrics invariant under a null (density, entropy under both; unweighted metrics under Null B) are omitted from the z panel.")

# ---------- Fig 10: R1 / R2 / R3 heatmaps by makam ----------
R1 = pd.read_csv(D / "R1_counts.csv", index_col=0); R2 = pd.read_csv(D / "R2_counts.csv", index_col=0); R3 = pd.read_csv(D / "R3.csv", index_col=0)
lbl = B.set_index("file_id").makam
r1 = R1.loc[lbl.index].groupby(lbl).sum().reindex(morder); r1 = r1.div(r1.sum(1), axis=0)
r2 = R2.loc[lbl.index].groupby(lbl).sum().reindex(morder); r2 = r2.div(r2.sum(1), axis=0)
r3 = R3.loc[lbl.index].groupby(lbl).median().reindex(morder); r3z = (r3 - r3.mean()) / r3.std()
fig, axs = plt.subplots(1, 3, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.1, 1.6, 1]})
cols1 = list(range(0, 27))
im = axs[0].imshow(r1.iloc[:, cols1].values, cmap=SEQ, aspect="auto", vmin=0)
axs[0].set_xticks(range(0, 27, 3), [str(b) for b in range(0, 27, 3)]); axs[0].set_xlabel("|Δ| mod 53 (koma), bins 0–26 shown")
axs[0].set_yticks(range(len(morder)), morder); axs[0].grid(False); axs[0].set_title("R1: interval-magnitude share", loc="left")
fig.colorbar(im, ax=axs[0], shrink=0.5, label="share of adjacent pairs")
sel = list(range(1, 23)) + list(range(53 + 1, 53 + 23))
im = axs[1].imshow(r2.iloc[:, sel].values, cmap=SEQ, aspect="auto", vmin=0)
axs[1].set_xticks([0, 10, 21, 22, 32, 43], ["+1", "+11", "+22", "−1", "−11", "−22"]); axs[1].axvline(21.5, color=INK, lw=1)
axs[1].set_yticks([]); axs[1].grid(False); axs[1].set_title("R2: ascending | descending intervals (1–22 koma)", loc="left")
fig.colorbar(im, ax=axs[1], shrink=0.5, label="share of non-repeated pairs")
im = axs[2].imshow(r3z.values, cmap=DIV, aspect="auto", vmin=-2.5, vmax=2.5)
axs[2].set_xticks(range(19), [c.replace("R3_", "") for c in r3z.columns], rotation=90, fontsize=6)
axs[2].set_yticks([]); axs[2].grid(False); axs[2].set_title("R3: makam medians (z across makams)", loc="left")
fig.colorbar(im, ax=axs[2], shrink=0.5, label="z")
save(fig, "fig10_R1_R2_R3_by_makam", pd.concat([r1.add_prefix("R1share_"), r2.add_prefix("R2share_"), r3], axis=1).reset_index(),
     "Makam-level microtonal interval profiles (R1, R2) and automated contour descriptors (R3). 9 koma ≈ whole tone; 4–5 koma ≈ small steps of makam theory. R3 are descriptive contour surrogates, not validated seyir estimates.")

# ---------- Fig 11: benchmark ----------
bm = pd.read_csv(R / "representation_benchmarks.csv")
reps = ["R1", "R2", "R3", "R1+R2", "R1+R3", "R2+R3", "R1+R2+R3", "NET", "NET+R1+R2+R3 (exploratory)"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
for ax, task, ttl in zip(axs, ["makam_top20", "form_expA"], ["Task 1: top-20 makam", "Task 2: Experiment-A form"]):
    for k, (sch, clf, c, off) in enumerate([("repeated_stratified", "SVM_RBF", CAT[0], -0.2), ("composer_disjoint", "SVM_RBF", CAT[1], 0.0),
                                            ("repeated_stratified", "LogReg", CAT[2], 0.2)]):
        x = bm[(bm.task == task) & (bm.scheme == sch) & (bm.classifier == clf)].set_index("representation").reindex(reps)
        ax.errorbar(np.arange(len(reps)) + off, x.macro_f1, yerr=[x.macro_f1 - x.macro_f1_ci_low, x.macro_f1_ci_high - x.macro_f1],
                    fmt="o", ms=5, color=c, capsize=2, lw=1, label=f"{clf}, {sch.replace('_', ' ')}")
    base = bm[(bm.task == task) & (bm.representation == "baseline")]
    for b, ls in [("Majority", ":"), ("StratifiedRandom", "--")]:
        v = base[(base.classifier == b) & (base.scheme == "repeated_stratified")].macro_f1
        if len(v): ax.axhline(v.iloc[0], color=INK2, ls=ls, lw=1, label=f"{b} baseline")
    ax.set_xticks(range(len(reps)), [r.replace(" (exploratory)", "*") for r in reps], rotation=45, ha="right")
    ax.set_ylabel("Macro-F1 (corrected 95% CI)"); ax.set_title(ttl, loc="left")
axs[0].legend(frameon=False, fontsize=7)
save(fig, "fig11_representation_benchmark", bm,
     "Representation benchmark (diagnostic). Error bars: Nadeau–Bengio corrected 95% CIs over 5×5 repeated stratified CV (composer-disjoint: 5 folds). *exploratory network+musical combination.")

# confusion matrix (best primary rep, task 1)
t1 = bm[(bm.task == "makam_top20") & (bm.scheme == "repeated_stratified") & (bm.classifier == "SVM_RBF") & bm.representation.isin(reps[:7])]
best = t1.sort_values("macro_f1").representation.iloc[-1]
cmf = R / "confusion_matrices" / f"cm_makam_top20_{best.replace('+', '_')}_SVM_RBF.csv"
if cmf.exists():
    cm = pd.read_csv(cmf, index_col=0)
    cmn = cm.div(cm.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn.values, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=90, fontsize=7); ax.set_yticks(range(len(cm)), cm.index, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="row-normalized share")
    ax.set_title(f"Confusion matrix, top-20 makams, {best}, SVM-RBF (repeat 1 of 5)", loc="left")
    save(fig, "fig12_confusion_makam", cmn.reset_index(), f"Row-normalized confusion matrix for the best required representation ({best}).")

# ---------- Fig 13: UMAP ----------
emb = pd.read_csv(R / "embedding_coordinates.csv", keep_default_na=False, na_values=[""])
urep = ["NET", "R1", "R2", "R3", "R1+R2+R3", "G2V"]
for nm, colname, topn, lblmap in [("fig13_umap_by_makam", "makam", 7, None), ("fig14_umap_by_form", "form", 7, FORM_TR)]:
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    tops = core[colname].value_counts().index[:topn].tolist()
    for ax, r in zip(axs.ravel(), urep):
        x = emb[emb.representation == r]
        if not len(x):
            ax.axis("off"); continue
        o = x[~x[colname].isin(tops)]
        ax.scatter(o.umap1, o.umap2, s=3, color=OTHER, alpha=0.4, edgecolors="none", label="Other")
        for i, g in enumerate(tops):
            y = x[x[colname] == g]
            ax.scatter(y.umap1, y.umap2, s=4, color=CAT[i], alpha=0.6, edgecolors="none", label=lblmap.get(g, g) if lblmap else g)
        ax.set_title(r if r != "G2V" else "graph2vec (undirected, unweighted)", loc="left"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axs[0, 0].legend(frameon=False, markerscale=3, fontsize=7, loc="best")
    save(fig, nm, emb[emb.representation.isin(urep)][["file_id", "representation", "umap1", "umap2", colname]],
         f"UMAP projections (n_neighbors=15, min_dist=0.1, seed 0) coloured by {colname} (7 largest + Other). Exploratory only; separate embeddings do not share axes.")

# ---------- Fig 15: makam similarity + dendrogram ----------
ms = pd.read_csv(R / "makam_similarity_matrix.csv")
lk = pd.read_csv(R / "centroid_linkages.csv")
fig, axs = plt.subplots(2, 2, figsize=(13, 11), gridspec_kw={"height_ratios": [1, 0.6]})
for j, r in enumerate(["R1+R2+R3", "NET"]):
    M = ms[(ms.representation == r) & (ms.distance == "euclidean")].pivot(index="group_a", columns="group_b", values="centroid_distance")
    L = lk[(lk.representation == r) & (lk.grouping == "makam_top20")].sort_values("step")
    leaves = L.leaves.iloc[0].split("|")
    Z = L[["a", "b", "dist", "count"]].to_numpy(dtype=float)
    dn = dendrogram(Z, labels=leaves, ax=axs[1, j], leaf_rotation=90, color_threshold=0, above_threshold_color=CAT[0])
    order = dn["ivl"]
    M = M.loc[order, order]
    im = axs[0, j].imshow(M.values, cmap=SEQ.reversed())
    axs[0, j].set_xticks(range(len(order)), order, rotation=90, fontsize=7); axs[0, j].set_yticks(range(len(order)), order, fontsize=7)
    axs[0, j].grid(False); axs[0, j].set_title(f"Makam centroid distances, {r} (Euclidean, standardized space)", loc="left", fontsize=8)
    fig.colorbar(im, ax=axs[0, j], shrink=0.6, label="distance (darker = closer)")
    axs[1, j].set_ylabel("average-linkage distance"); axs[1, j].grid(False)
save(fig, "fig15_makam_similarity_dendrogram", ms[ms.representation.isin(["R1+R2+R3", "NET"])],
     "Makam similarity in high-dimensional representation spaces (centroids of standardized features) with average-linkage dendrograms. Descriptive; clusters are not evidence of musicological families.")

# ---------- Fig 16: within/between ----------
wb = pd.read_csv(R / "within_between_group_distances.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, g, ttl in zip(axs, ["makam_top20", "form_expA"], ["Top-20 makams", "Experiment-A forms"]):
    x = wb[wb.grouping == g].set_index("representation")
    ax.bar(range(len(x)), x.permanova_R2, color=CAT[0], width=0.6)
    ax.set_xticks(range(len(x)), x.index, rotation=45, ha="right")
    ax.set_ylabel("PERMANOVA R² (share of variance between groups)"); ax.set_title(ttl, loc="left")
save(fig, "fig16_permanova_r2", wb, "Share of multivariate variance explained by group labels in each representation space (Euclidean PERMANOVA, 999 permutations; all p-values in table).")

# ---------- Fig 17: effect-size heatmaps & forest ----------
pw = pd.read_csv(R / "pairwise_test_results.csv")
ct = pd.read_csv(R / "adjusted_pairwise_contrasts.csv")
fig, axs = plt.subplots(2, 4, figsize=(17, 8.5))
for ax, m in zip(axs.ravel(), METRICS):
    x = pw[(pw.experiment == "A") & (pw.metric == m)]
    Mx = pd.DataFrame(0.0, index=forder, columns=forder)
    for _, r in x.iterrows():
        Mx.loc[r.group_a, r.group_b] = r.cliffs_delta; Mx.loc[r.group_b, r.group_a] = -r.cliffs_delta
    im = ax.imshow(Mx.values, cmap=DIV, vmin=-1, vmax=1)
    for _, r in x[x.p_holm < 0.05].iterrows():
        i, j = forder.index(r.group_a), forder.index(r.group_b)
        ax.text(j, i, "•", ha="center", va="center", fontsize=7, color=INK); ax.text(i, j, "•", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(forder)), [FORM_TR[f] for f in forder], rotation=90, fontsize=6)
    ax.set_yticks(range(len(forder)), [FORM_TR[f] for f in forder], fontsize=6); ax.grid(False)
    ax.set_title(LAB[m], fontsize=8, loc="left")
axs[-1, -1].axis("off")
fig.colorbar(im, ax=axs[-1, -1], shrink=0.8, label="Cliff's δ (row vs column)")
save(fig, "fig17_form_cliffs_delta", pw[pw.experiment == "A"], "Unadjusted pairwise Cliff's δ between forms (row minus column). • = Holm-adjusted Mann–Whitney p < 0.05 within metric.")

fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for ax, m in zip(axs, ["weighted_global_efficiency", "mean_node_entropy"]):
    x = ct[(ct.experiment == "A") & (ct.metric == m) & (ct.group_b == "sarki")].copy()
    x2 = ct[(ct.experiment == "A") & (ct.metric == m) & (ct.group_a == "sarki")].copy()
    x2 = x2.assign(group_a=x2.group_b, estimate_link=-x2.estimate_link, ci_low=-x2.ci_high, ci_high=-x2.ci_low)
    x = pd.concat([x, x2]).sort_values("estimate_link")
    y = np.arange(len(x))
    ax.errorbar(x.estimate_link, y, xerr=[x.estimate_link - x.ci_low, x.ci_high - x.estimate_link], fmt="o", color=CAT[0], capsize=2, ms=5)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks(y, [FORM_TR[g] for g in x.group_a])
    ax.set_xlabel("Adjusted contrast vs şarkı (logit scale, 95% CI)"); ax.set_title(LAB[m] + " — adjusted for makam, log(1+N)", loc="left", fontsize=8)
save(fig, "fig18_form_adjusted_forest", ct[ct.experiment == "A"], "Adjusted contrasts (fractional-logit GLM, HC1) of each form vs şarkı controlling for makam and length.")

# ---------- Fig 19: sensitivity summary ----------
rs = pd.read_csv(S / "robustness_summary.csv")
for E in ["A", "B"]:
    x = rs[rs.experiment == E].pivot_table(index="condition", columns="metric", values="epsilon2_ratio")
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(np.log2(x.values.astype(float)), cmap=DIV, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(x.shape[1]), [c.replace("_", " ") for c in x.columns], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(x.shape[0]), x.index, fontsize=7); ax.grid(False)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            v = x.values[i, j]
            if v == v: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.6, label="log2(ε² sensitivity / ε² primary)")
    ax.set_title(f"Experiment {E}: effect-size stability across sensitivity analyses", loc="left")
    save(fig, f"fig19{'a' if E == 'A' else 'b'}_sensitivity_{E}", x.reset_index(), "Ratio of Kruskal–Wallis ε² under each sensitivity condition to the primary analysis (1 = unchanged).")

# ---------- Fig 20: representative contours ----------
notes = pd.read_parquet(D / "notes.parquet")
fig, axs = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
rows = []
for ax, fid in zip(axs.ravel(), picks):
    x = notes[notes.file_id == fid].reset_index(drop=True)
    pos = np.arange(len(x)) / (len(x) - 1)
    ax.plot(pos, x.koma53, color=CAT[0], lw=0.8)
    for b in [1 / 3, 2 / 3]: ax.axvline(b, color=INK2, ls="--", lw=0.8)
    meta = core.set_index("file_id").loc[fid]
    ax.set_title(f"{meta.makam} {FORM_TR[meta.form]}", loc="left", fontsize=8); ax.set_ylabel("Koma53")
    rows.append(x.assign(position=pos)[["file_id", "koma53"]].assign(position=pos))
axs[1, 0].set_xlabel("normalized sounded-event position"); axs[1, 1].set_xlabel("normalized sounded-event position")
save(fig, "fig20_contours", pd.concat(rows), "Pitch contours of the representative pieces; dashed lines mark the deterministic R3 region thirds.")

mf = pd.DataFrame(manifest)
if (F / "figure_manifest.csv").exists():   # keep figures produced by other scripts (s11)
    prev = pd.read_csv(F / "figure_manifest.csv")
    mf = pd.concat([mf, prev[prev.script != "scripts/s08_figures.py"]])
mf.to_csv(F / "figure_manifest.csv", index=False)
print(len(manifest), "figures")
