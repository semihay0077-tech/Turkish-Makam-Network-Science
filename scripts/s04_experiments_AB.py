"""Experiment A (musical forms) and Experiment B (top-20 makams):
descriptives, omnibus + pairwise tests, adjusted models, interaction assessment, composer
clustering, matched within-stratum comparisons, balanced subsampling, null-deviation summaries.

Usage: python scripts/s04_experiments_AB.py [--pilot]
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from src.statistics import inference as I
from src.utils.common import get_logger, load_config, n_workers, p, write_json

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--perm", type=int, default=5000)  # 1,000 permutations cannot reach the Holm threshold for 190 pairs
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()
cfg = load_config()
log = get_logger("s04_experiments_AB")
R = p("results/pilot") if args.pilot else p("results/core")
METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy",
           "global_efficiency", "weighted_global_efficiency"]

corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
for c in ["makam", "form", "usul", "composer"]:
    corpus[c] = corpus[c].fillna("")
gm = pd.read_csv(R / "graph_metrics.csv")
df = corpus[corpus.included_core].merge(gm[["file_id"] + METRICS + ["weighted_reciprocity_r"]], on="file_id")
df["log_n"] = np.log1p(df.n_valid_notes)
if args.pilot:   # pilot: emulate eligibility with what is available
    df["expA_form"] = df.form.isin(df.form.value_counts().index[:4])
    df["top20_makam"] = df.makam.isin(df.makam.value_counts().index[:4])
df["form_c"] = np.where(df.expA_form, df.form, "other_form")
df["makam_c"] = np.where(df.top20_makam, df.makam, "other_makam")
df["composer_cl"] = np.where(df.composer == "", "anon_" + df.file_id, df.composer)

EXPS = {
    "A": dict(pop=df[df.expA_form].copy(), factor="form", cov="makam_c", strata="makam"),
    "B": dict(pop=df[df.top20_makam].copy(), factor="makam", cov="form_c", strata="form"),
}
omni, pair, models, contrasts, diags, matched, balanced, desc, inter = [], [], [], [], [], [], [], [], []

for E, spec in EXPS.items():
    d, F, C = spec["pop"], spec["factor"], spec["cov"]
    levels = d[F].value_counts().index.tolist()
    ref = levels[0]
    log.info("Experiment %s: n=%d, %d groups (ref=%s)", E, len(d), len(levels), ref)
    # ---------------- descriptives ----------------
    for l in levels:
        x = d[d[F] == l]
        top_cov = x[C].value_counts(normalize=True).head(3)
        comp = x.composer_cl.value_counts()
        row = {"experiment": E, "group": l, "n": len(x), "n_notes_median": x.n_valid_notes.median(),
               "n_notes_iqr": x.n_valid_notes.quantile(.75) - x.n_valid_notes.quantile(.25),
               "duration_median": x.total_duration.median(), "n_composers": comp.size,
               "top_composer_share": comp.iloc[0] / len(x), "top_composer": comp.index[0],
               f"top3_{C}": "; ".join(f"{k} {v:.2f}" for k, v in top_cov.items())}
        for m in METRICS + ["weighted_reciprocity_r"]:
            v = x[m].dropna()
            row.update({f"{m}_mean": v.mean(), f"{m}_sd": v.std(), f"{m}_median": v.median(),
                        f"{m}_q25": v.quantile(.25), f"{m}_q75": v.quantile(.75), f"{m}_n_missing": x[m].isna().sum()})
        desc.append(row)
    for m in METRICS:
        dm = d.dropna(subset=[m])
        # 1. unadjusted omnibus + pairwise
        k = I.kruskal(dm, m, F)
        omni.append({"experiment": E, "metric": m, "analysis": "unadjusted_kruskal", **k})
        pw = I.pairwise_mwu(dm, m, F, levels, n_boot=args.boot, seed=11)
        pw.insert(0, "metric", m)
        pw.insert(0, "experiment", E)
        pw["analysis"] = "unadjusted_mwu"
        pair.append(pw)
        # 2. adjusted models
        fam = I.model_family(m)
        fF = f"C({F}, Treatment(reference='{ref}'))"
        cref = dm[C].value_counts().index[0]
        fC = f"C({C}, Treatment(reference='{cref}'))"
        specs = {"M0_factor_only": f"{m} ~ {fF}", "M1_length_adjusted": f"{m} ~ {fF} + log_n",
                 "M2_additive_full": f"{m} ~ {fF} + {fC} + log_n"}
        for name, fml in specs.items():
            for cl in ([None, "composer_cl"] if name == "M2_additive_full" else [None]):
                try:
                    res = I.fit_model(dm, fml, fam, cluster=cl)
                except Exception as e:  # noqa
                    models.append({"experiment": E, "metric": m, "model": name, "error": repr(e)[:200]})
                    continue
                wf = I.wald_block(res, f"C({F}")
                wc = I.wald_block(res, f"C({C}") if C in fml else {"chi2": np.nan, "df": 0, "p": np.nan}
                lab = name + ("_composer_cluster" if cl else "")
                models.append({"experiment": E, "metric": m, "model": lab, "family": fam, "formula": fml,
                               "cov_type": "cluster(composer)" if cl else ("HC3" if fam == "ols_hc3" else "HC1"),
                               "n": int(res.nobs), "k_params": len(res.params),
                               "wald_factor_chi2": wf["chi2"], "wald_factor_df": wf["df"], "wald_factor_p": wf["p"],
                               "wald_cov_chi2": wc["chi2"], "wald_cov_df": wc["df"], "wald_cov_p": wc["p"],
                               "coef_log_n": res.params.get("log_n", np.nan),
                               "coef_log_n_se": res.bse.get("log_n", np.nan),
                               "aic": getattr(res, "aic", np.nan),
                               "r2_or_pseudo": getattr(res, "rsquared", np.nan) if fam == "ols_hc3" else
                               1 - res.deviance / res.null_deviance})
                omni.append({"experiment": E, "metric": m, "analysis": f"wald_{lab}", "test": "robust_wald",
                             "H": wf["chi2"], "df": wf["df"], "p": wf["p"], "n": int(res.nobs)})
                if name == "M2_additive_full" and not cl:
                    ct = I.adjusted_contrasts(res, F, levels, ref)
                    sdy = dm[m].std()
                    pm = I.predicted_means(res, dm, F, levels)
                    ct["pred_mean_a"] = ct.group_a.map(pm)
                    ct["pred_mean_b"] = ct.group_b.map(pm)
                    ct["adj_diff_response"] = ct.pred_mean_a - ct.pred_mean_b
                    ct["adj_diff_std"] = ct.adj_diff_response / sdy
                    ct.insert(0, "metric", m)
                    ct.insert(0, "experiment", E)
                    ct["family"] = fam
                    contrasts.append(ct)
                    # diagnostics
                    resid = res.resid_pearson if fam != "ols_hc3" else res.resid
                    dg = {"experiment": E, "metric": m, "model": lab, "family": fam, "n": int(res.nobs),
                          "resid_skew": stats.skew(resid), "resid_excess_kurtosis": stats.kurtosis(resid),
                          "n_at_lower_bound": int((dm[m] <= (0 if fam == "fractional_logit" else -np.inf)).sum()),
                          "n_at_upper_bound": int((dm[m] >= 1).sum()) if fam == "fractional_logit" else 0,
                          "outcome_min": dm[m].min(), "outcome_max": dm[m].max()}
                    if fam == "ols_hc3":
                        try:
                            dg["breusch_pagan_p"] = het_breuschpagan(res.resid, res.model.exog)[1]
                        except Exception:  # noqa
                            dg["breusch_pagan_p"] = np.nan
                    else:
                        dg["pearson_chi2_over_df"] = res.pearson_chi2 / res.df_resid
                    diags.append(dg)
        # 3. interaction assessment on cells with n >= 5
        mincell = cfg["groups"]["interaction_min_cell_n"]
        cellv = dm[~dm[C].str.startswith("other")].groupby([F, C]).size()
        good = cellv[cellv >= mincell].reset_index()[[F, C]]
        sub = dm.merge(good, on=[F, C])
        # keep levels appearing in >= 2 good cells on both axes so the interaction is estimable
        for _ in range(3):
            okF = sub.groupby(F)[C].nunique()
            okC = sub.groupby(C)[F].nunique()
            sub = sub[sub[F].isin(okF[okF >= 2].index) & sub[C].isin(okC[okC >= 2].index)]
        rec = {"experiment": E, "metric": m, "n_cells_ge_min": int(len(good)), "n_obs_subset": len(sub),
               "n_factor_levels": sub[F].nunique(), "n_cov_levels": sub[C].nunique()}
        if len(sub) > 0 and sub[F].nunique() >= 2 and sub[C].nunique() >= 2:
            # Full-rank comparison: cell-means model (one parameter per observed cell) vs additive
            # model; the difference is exactly the estimable interaction.  Rank-deficient
            # C(F)*C(C) parameterisations are never used.
            try:
                rec.update(I.interaction_nested_test(sub, m, F, C))
            except Exception as e:  # noqa
                rec["error"] = repr(e)[:200]
        else:
            rec["note"] = "insufficient crossed support; additive model only"
        inter.append(rec)

    # 4. matched within-stratum comparisons (stratified permutation)
    strata = spec["strata"]
    jobs = [(m, a, b) for m in METRICS for i, a in enumerate(levels) for b in levels[i + 1:]]
    res_m = Parallel(n_jobs=n_workers())(delayed(I.stratified_perm_diff)(
        d, m, F, a, b, strata, args.perm, 17) for m, a, b in jobs)
    for (m, a, b), r in zip(jobs, res_m):
        matched.append({"experiment": E, "metric": m, "group_a": a, "group_b": b, "stratified_by": strata, **r})

    # 5. balanced repeated subsampling
    nmin = int(d[F].value_counts().min())
    rng = np.random.default_rng(99)
    for m in METRICS:
        ps, es = [], []
        for _ in range(200):
            idx = np.concatenate([rng.choice(np.flatnonzero(d[F].to_numpy() == l), nmin, replace=False) for l in levels])
            k = I.kruskal(d.iloc[idx], m, F)
            ps.append(k["p"])
            es.append(k["epsilon2"])
        balanced.append({"experiment": E, "metric": m, "n_per_group": nmin, "n_groups": len(levels), "replicates": 200,
                         "kw_p_median": np.median(ps), "frac_p_lt_0.05": np.mean(np.array(ps) < 0.05),
                         "epsilon2_median": np.median(es), "epsilon2_q025": np.quantile(es, .025),
                         "epsilon2_q975": np.quantile(es, .975)})

# ---------------- null-model deviation by group ----------------
nm = pd.read_csv(R / "null_model_results.csv")
nmg = []
for E, spec in EXPS.items():
    d, F = spec["pop"], spec["factor"]
    x = nm.merge(d[["file_id", F]], on="file_id")
    x = x[~x.invariant_equal_observed.fillna(False).astype(bool)]
    for (nl, met, g), y in x.groupby(["null", "metric", F]):
        nmg.append({"experiment": E, "null": nl, "metric": met, "group": g, "n": len(y),
                    "median_obs_minus_null": y["diff"].median(), "median_z": y.z.median(),
                    "frac_obs_below_null_q025": (y.observed < y.null_q025).mean(),
                    "frac_obs_above_null_q975": (y.observed > y.null_q975).mean(),
                    "frac_p_two_lt_0.05": (y.p_two_sided < 0.05).mean()})
    for (nl, met), y in x.groupby(["null", "metric"]):
        k = I.kruskal(y, "z", F)
        omni.append({"experiment": E, "metric": f"z_{met}_null{nl}", "analysis": "exploratory_null_z_kruskal", **k})

# ---------------- write & multiplicity ----------------
omni = pd.DataFrame(omni)
# family for Holm: (experiment, analysis) across the 7 primary metrics
omni["p_holm_within_family"] = omni.groupby(["experiment", "analysis"]).p.transform(lambda s: I.holm(s.values))
pair = pd.concat(pair, ignore_index=True)
contrasts = pd.concat(contrasts, ignore_index=True)
matched = pd.DataFrame(matched)
if "p_perm" in matched:
    matched["p_holm"] = matched.groupby(["experiment", "metric"]).p_perm.transform(lambda s: I.holm(s.values))
out = {"omnibus_test_results": omni, "pairwise_test_results": pair, "adjusted_pairwise_contrasts": contrasts,
       "statistical_models": pd.DataFrame(models), "model_diagnostics": pd.DataFrame(diags),
       "matched_within_stratum_comparisons": matched, "balanced_subsampling": pd.DataFrame(balanced),
       "group_descriptives": pd.DataFrame(desc), "interaction_assessment": pd.DataFrame(inter),
       "null_deviation_by_group": pd.DataFrame(nmg)}
for k, v in out.items():
    v.to_csv(R / f"{k}.csv", index=False)
# consolidated adjusted p-values, effect sizes and CIs
adj = pd.concat([
    omni.assign(source="omnibus")[["source", "experiment", "metric", "analysis", "p", "p_holm_within_family"]]
        .rename(columns={"p_holm_within_family": "p_adj"}),
    pair.assign(source="pairwise_mwu", analysis="unadjusted_mwu", comparison=pair.group_a + " vs " + pair.group_b)
        [["source", "experiment", "metric", "analysis", "comparison", "p", "p_holm"]].rename(columns={"p_holm": "p_adj"}),
    contrasts.assign(source="adjusted_contrast", analysis="M2_additive_full", comparison=contrasts.group_a + " vs " + contrasts.group_b)
        [["source", "experiment", "metric", "analysis", "comparison", "p", "p_holm"]].rename(columns={"p_holm": "p_adj"}),
], ignore_index=True)
adj["adjustment"] = "holm"
adj.to_csv(R / "adjusted_pvalues.csv", index=False)
eff = pd.concat([
    omni[omni.analysis == "unadjusted_kruskal"].assign(effect="epsilon2", value=lambda x: x.epsilon2)
        [["experiment", "metric", "effect", "value"]],
    pair.assign(effect="cliffs_delta", comparison=pair.group_a + " vs " + pair.group_b, value=pair.cliffs_delta,
                ci_low=pair.cliffs_delta_ci_low, ci_high=pair.cliffs_delta_ci_high)
        [["experiment", "metric", "comparison", "effect", "value", "ci_low", "ci_high"]],
    contrasts.assign(effect="adjusted_std_diff", comparison=contrasts.group_a + " vs " + contrasts.group_b,
                     value=contrasts.adj_diff_std)[["experiment", "metric", "comparison", "effect", "value"]],
], ignore_index=True)
eff.to_csv(R / "effect_sizes.csv", index=False)
contrasts.assign(comparison=contrasts.group_a + " vs " + contrasts.group_b, scale="link")[
    ["experiment", "metric", "comparison", "scale", "estimate_link", "ci_low", "ci_high"]].to_csv(
    R / "confidence_intervals.csv", index=False)
write_json({"n_A": len(EXPS["A"]["pop"]), "n_B": len(EXPS["B"]["pop"]),
            "levels_A": EXPS["A"]["pop"].form.value_counts().to_dict(),
            "levels_B": EXPS["B"]["pop"].makam.value_counts().to_dict()}, R / "experiments_AB_summary.json")
log.info("done")
