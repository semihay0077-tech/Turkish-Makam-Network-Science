"""Sensitivity, robustness and ablation analyses for Experiments A and B.

For every (experiment, metric, sensitivity condition) we recompute (i) the Kruskal-Wallis
omnibus test + epsilon^2 and (ii) the robust Wald test of the grouping factor in the adjusted
additive model M2, and compare with the primary analysis.
Usage: python scripts/s07_sensitivity.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from joblib import Parallel, delayed

from src.metrics.network_metrics import compute_metrics, mean_node_entropy
from src.networks.build import build_network, net_from_records
from src.preprocessing.parser import parse_file
from src.preprocessing.sequence import extract_sequence
from src.statistics import inference as I
from src.utils.common import get_logger, load_config, n_workers, p, write_json

warnings.filterwarnings("ignore")
cfg = load_config()
log = get_logger("s07_sensitivity")
R, D, S = p("results/core"), p("data/processed"), p("results/sensitivity")
S.mkdir(exist_ok=True, parents=True)
METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]
corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
for c in ["makam", "form", "usul", "composer"]:
    corpus[c] = corpus[c].fillna("")
gm = pd.read_csv(R / "graph_metrics.csv").set_index("file_id")
base = pd.read_csv(R / "graph_metrics_base.csv")


def prep(df):
    df = df.copy()
    df["log_n"] = np.log1p(df.n_valid_notes)
    df["form_c"] = np.where(df.expA_form, df.form, "other_form")
    df["makam_c"] = np.where(df.top20_makam, df.makam, "other_makam")
    df["composer_cl"] = np.where(df.composer == "", "anon_" + df.file_id, df.composer)
    return df


core = prep(corpus[corpus.included_core].merge(gm[METRICS + ["weighted_reciprocity_r"]], left_on="file_id",
                                              right_index=True))
EXP = {"A": ("form", "makam_c", "expA_form"), "B": ("makam", "form_c", "top20_makam")}


def analyze(df, E, metric, ycol=None, family=None, cluster=None, mixed=False):
    F, C, flag = EXP[E]
    d = df[df[flag]].dropna(subset=[ycol or metric])
    y = ycol or metric
    out = {"n": len(d), "k_groups": d[F].nunique()}
    if d[F].nunique() < 2:
        return out
    k = I.kruskal(d, y, F)
    out.update({"kw_H": k["H"], "kw_p": k["p"], "epsilon2": k["epsilon2"]})
    ref = d[F].value_counts().index[0]
    cref = d[C].value_counts().index[0]
    fml = f"{y} ~ C({F}, Treatment(reference='{ref}')) + C({C}, Treatment(reference='{cref}')) + log_n"
    if d[C].nunique() < 2:
        fml = f"{y} ~ C({F}, Treatment(reference='{ref}')) + log_n"
    try:
        if mixed:
            res = smf.mixedlm(fml, d, groups=d["composer_cl"]).fit(reml=False, method="lbfgs")
            out["wald_p"] = I.wald_block(res, f"C({F}")["p"]
        else:
            res = I.fit_model(d, fml, family or I.model_family(metric), cluster=cluster)
            out["wald_p"] = I.wald_block(res, f"C({F}")["p"]
    except Exception as e:  # noqa
        out["model_error"] = repr(e)[:150]
    return out


rows = []


def add(cond, desc, df, E, metric, **kw):
    r = analyze(df, E, metric, **kw)
    rows.append({"condition": cond, "description": desc, "experiment": E, "metric": metric, **r})


# Raw weighted reciprocity r is a DIFFERENT metric from null-normalised rho_w: conditions that
# cannot compute rho_w (no nulls) are compared with the primary analysis of raw r, never with rho_w.
METRICS_RAW = [m if m != "weighted_reciprocity" else "weighted_reciprocity_r" for m in METRICS]
for E in EXP:
    for m in METRICS + ["weighted_reciprocity_r"]:
        add("primary", "primary analysis (entropy: all-node convention)", core, E, m)
log.info("primary reference done")

# composition length
for E in EXP:
    F, C, flag = EXP[E]
    sub = core[core[flag]]
    lo, hi = sub.n_valid_notes.quantile([.25, .75])
    mid = core[(core.n_valid_notes >= lo) & (core.n_valid_notes <= hi)]
    for m in METRICS:
        add("length_IQR_subset", f"pieces with N_notes in [{lo:.0f},{hi:.0f}] (central 50%)", mid, E, m)
        for t, (a, b) in enumerate(zip(sub.n_valid_notes.quantile([0, 1 / 3, 2 / 3]).values,
                                       sub.n_valid_notes.quantile([1 / 3, 2 / 3, 1]).values)):
            add(f"length_tertile_{t + 1}", f"N_notes in [{a:.0f},{b:.0f}]",
                core[(core.n_valid_notes >= a) & (core.n_valid_notes <= b)], E, m)
        alt = core.copy()
        alt["log_n"] = np.log1p(alt.total_duration)
        add("length_def_duration", "log(1+total notated duration) as length covariate", alt, E, m)
log.info("length done")

# alternative network conventions
for variant in ["octave_folded", "selfloop"]:
    b = base[base.variant == variant].set_index("file_id")
    alt = core.drop(columns=METRICS + ["weighted_reciprocity_r"]).merge(
        b[["n_nodes", "density", "reciprocity", "weighted_reciprocity_r", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]], left_on="file_id", right_index=True)
    for E in EXP:
        for m in METRICS_RAW:
            add(f"network_{variant}", f"{variant} networks (raw r compared with primary raw r)", alt, E, m)
pb = base[base.variant == "primary"].set_index("file_id")
alt = core.copy()
alt["weighted_global_efficiency_inverse"] = alt.file_id.map(pb.weighted_global_efficiency_inverse)
alt["mean_node_entropy_k1zero"] = alt.file_id.map(pb.mean_node_entropy_k1zero)
alt["mean_node_entropy_k2"] = alt.file_id.map(pb.mean_node_entropy_k2)
alt["repeated_note_share"] = alt.n_repeated_note_pairs / alt.n_adjacent_pairs
for E in EXP:
    add("wglobeff_inverse_lengths", "weighted efficiency with 1/w edge lengths", alt, E, "weighted_global_efficiency",
        ycol="weighted_global_efficiency_inverse", family="ols_hc3")  # unbounded above 1
    add("entropy_k1zero", "entropy: H=0 for k_out=1, mean over k_out>=1", alt, E, "mean_node_entropy",
        ycol="mean_node_entropy_k1zero")
    add("entropy_k2", "entropy: mean over nodes with k_out>=2", alt, E, "mean_node_entropy",
        ycol="mean_node_entropy_k2")
    add("repeated_note_share", "share of same-note adjacent pairs (self-loop behaviour, descriptive)", alt, E,
        "density", ycol="repeated_note_share", family="fractional_logit")
nb = pd.read_csv(R / "null_model_results.csv")
rhoA = nb[(nb.metric == "weighted_reciprocity_r") & (nb.null == "A")].set_index("file_id").null_mean
alt["wr_rhoA"] = [(r - a) / (1 - a) if a < 1 else np.nan for r, a in zip(alt.weighted_reciprocity_r, alt.file_id.map(rhoA))]
for E in EXP:
    add("weighted_reciprocity_rho_nullA", "rho_w with r_NM from Null A", alt, E, "weighted_reciprocity", ycol="wr_rhoA")
log.info("conventions done")

# grace-note inclusion (re-parse)
def grace_metrics(fid):
    ps = parse_file(p(cfg["dataset"]["txt_dir"]) / f"{fid}.txt")
    net = build_network(extract_sequence(ps, grace_policy="include"))
    m = compute_metrics(net.W)
    return {"file_id": fid, **{k: m[k] for k in METRICS if k in m}, "weighted_reciprocity_r": m["weighted_reciprocity_r"]}
g = pd.DataFrame(Parallel(n_jobs=n_workers())(delayed(grace_metrics)(f) for f in core.file_id))
g.to_csv(S / "graph_metrics_grace_inclusive.csv", index=False)
alt = core.drop(columns=METRICS + ["weighted_reciprocity_r"]).merge(g.drop(columns=["weighted_reciprocity"], errors="ignore"), on="file_id")
for E in EXP:
    for m in METRICS_RAW:
        add("grace_notes_included", "zero-duration grace notes (code 8) included as nodes; raw r vs primary raw r", alt, E, m)
log.info("grace done")

# cleaning
allc = prep(corpus.merge(gm[METRICS + ["weighted_reciprocity_r"]], left_on="file_id", right_index=True, how="inner"))
for E in EXP:
    for m in METRICS:
        for thr in [50, 100]:
            add(f"min_notes_{thr}", f"exclude pieces with < {thr} valid notes", core[core.n_valid_notes >= thr], E, m)
        nd = core.sort_values("file_id")
        nd = nd[~nd.near_duplicate_candidate | ~nd.duplicated(["makam", "pitch_seq_hash"]) ]
        nd2 = nd[~(nd.same_title_makam_composer_n > 1) | ~nd.duplicated(["makam", "name_slug", "composer"])]
        add("near_duplicates_removed", "keep first of same pitch-sequence or same title+makam+composer", nd2, E, m)
log.info("cleaning done")
# didactic labels included in the makam comparison (they need nulls for rho_w -> raw r)
did = corpus[corpus.exclusion_reason == "didactic_form_label"]
if len(did):
    bd = base[(base.variant == "primary") & base.file_id.isin(did.file_id)].set_index("file_id")
    x = prep(did.merge(bd[["n_nodes", "density", "reciprocity", "mean_node_entropy", "global_efficiency",
                           "weighted_global_efficiency", "weighted_reciprocity_r"]], left_on="file_id", right_index=True))
    x["top20_makam"] = x.makam.isin(core[core.top20_makam].makam.unique())
    x["expA_form"] = False
    y = pd.concat([core, x])
    for m in METRICS_RAW:
        add("didactic_included", "seyir/ornek_oz examples added (B only; raw r vs primary raw r)", y, "B", m)

# composer dependence
top5 = core.composer[core.composer != ""].value_counts().index[:5].tolist()
for E in EXP:
    for m in METRICS:
        add("drop_top5_composers", "exclude 5 most prolific composers: " + ", ".join(top5),
            core[~core.composer.isin(top5)], E, m)
        add("composer_cluster_se", "M2 with composer-clustered SEs", core, E, m, cluster="composer_cl")
        if m in ("reciprocity", "weighted_reciprocity"):
            add("composer_random_intercept", "linear mixed model, composer random intercept", core, E, m, mixed=True)
        # restrict to most common form (B) / most common makam-independent: within-sarki makam comparison
    if E == "B":
        for m in METRICS:
            add("within_sarki_only", "makam comparison restricted to sarki", core[core.form == "sarki"], E, m)
log.info("composer done")

res = pd.DataFrame(rows)
res.to_csv(S / "sensitivity_analysis_results.csv", index=False)
prim = res[res.condition == "primary"].set_index(["experiment", "metric"])
summ = []
for _, r in res[res.condition != "primary"].iterrows():
    pr = prim.loc[(r.experiment, r.metric)]
    summ.append({"condition": r.condition, "experiment": r.experiment, "metric": r.metric, "n": r.n,
                 "primary_epsilon2": pr.epsilon2, "sens_epsilon2": r.get("epsilon2"),
                 "epsilon2_ratio": r.get("epsilon2") / pr.epsilon2 if pr.epsilon2 else np.nan,
                 "primary_kw_p": pr.kw_p, "sens_kw_p": r.get("kw_p"), "primary_wald_p": pr.get("wald_p"),
                 "sens_wald_p": r.get("wald_p"),
                 "kw_significance_persists": (pr.kw_p < .05) == (r.get("kw_p", np.nan) < .05),
                 "wald_significance_persists": (pr.get("wald_p", np.nan) < .05) == (r.get("wald_p", np.nan) < .05),
                 "material_change_eps2": abs(np.log((r.get("epsilon2") or np.nan) / pr.epsilon2)) > np.log(2)
                 if pr.epsilon2 and r.get("epsilon2") and r.get("epsilon2") > 0 else np.nan})
pd.DataFrame(summ).to_csv(S / "robustness_summary.csv", index=False)
write_json({"n_conditions": int(res.condition.nunique()), "top5_composers": top5}, S / "sensitivity_summary.json")
log.info("sensitivity done: %d rows", len(res))
