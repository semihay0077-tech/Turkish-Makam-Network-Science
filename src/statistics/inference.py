"""Statistical helpers: non-parametric tests, effect sizes, Holm correction, robust/GLM models,
stratified permutation tests.  Every function returns plain dicts for tabulation."""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    m = ~np.isnan(p)
    if m.any():
        out[m] = multipletests(p[m], method="holm")[1]
    return out


def epsilon_squared_kw(H: float, n: int) -> float:
    """Kruskal-Wallis epsilon^2 = H / ((n^2 - 1)/(n + 1)) = H/(n-1)."""
    return H / (n - 1) if n > 1 else np.nan


def kruskal(df: pd.DataFrame, y: str, g: str) -> dict:
    groups = [x[y].dropna().to_numpy() for _, x in df.groupby(g)]
    groups = [x for x in groups if len(x) > 0]
    n = sum(len(x) for x in groups)
    if len(groups) < 2:
        return {"test": "kruskal", "H": np.nan, "df": np.nan, "p": np.nan, "epsilon2": np.nan, "n": n}
    H, pv = stats.kruskal(*groups)
    return {"test": "kruskal", "H": H, "df": len(groups) - 1, "p": pv, "epsilon2": epsilon_squared_kw(H, n), "n": n,
            "k_groups": len(groups)}


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    U = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * U / (len(x) * len(y)) - 1


def _fast_delta(x, y):
    # rank-based U for speed in bootstrap
    allv = np.concatenate([x, y])
    r = stats.rankdata(allv)
    U = r[: len(x)].sum() - len(x) * (len(x) + 1) / 2
    return 2 * U / (len(x) * len(y)) - 1


def pairwise_mwu(df: pd.DataFrame, y: str, g: str, levels=None, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    levels = levels or sorted(df[g].unique())
    data = {l: df.loc[df[g] == l, y].dropna().to_numpy() for l in levels}
    rows = []
    for a, b in itertools.combinations(levels, 2):
        x, z = data[a], data[b]
        if len(x) < 2 or len(z) < 2:
            continue
        res = stats.mannwhitneyu(x, z, alternative="two-sided")
        d = 2 * res.statistic / (len(x) * len(z)) - 1
        bs = np.array([_fast_delta(rng.choice(x, len(x)), rng.choice(z, len(z))) for _ in range(n_boot)])
        rows.append({"group_a": a, "group_b": b, "n_a": len(x), "n_b": len(z), "median_a": np.median(x),
                     "median_b": np.median(z), "U": res.statistic, "p": res.pvalue, "cliffs_delta": d,
                     "cliffs_delta_ci_low": np.quantile(bs, .025), "cliffs_delta_ci_high": np.quantile(bs, .975)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p)
    return out


# ------------------------------------------------------------------ regression models
def model_family(metric: str) -> str:
    if metric == "n_nodes":
        return "negbin"
    if metric in ("density", "mean_node_entropy", "global_efficiency", "weighted_global_efficiency"):
        return "fractional_logit"
    return "ols_hc3"


def fit_model(df: pd.DataFrame, formula: str, family: str, cluster: str | None = None):
    """Fit a distribution-appropriate model with robust (HC3) or cluster-robust covariance."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "ols_hc3":
            mod = smf.ols(formula, df)
        elif family == "fractional_logit":
            mod = smf.glm(formula, df, family=sm.families.Binomial())
        elif family == "negbin":
            mod = smf.glm(formula, df, family=sm.families.NegativeBinomial(alpha=_nb_alpha(df, formula)))
        else:
            raise ValueError(family)
        if cluster:
            groups = pd.factorize(df[cluster])[0]
            res = mod.fit(cov_type="cluster", cov_kwds={"groups": groups})
        else:
            res = mod.fit(cov_type="HC3" if family == "ols_hc3" else "HC1")
    return res


def _nb_alpha(df, formula) -> float:
    """Method-of-moments NB2 dispersion from a Poisson fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pois = smf.glm(formula, df, family=sm.families.Poisson()).fit()
    mu = pois.fittedvalues
    y = pois.model.endog
    a = (((y - mu) ** 2 - mu) / mu ** 2).mean()
    return float(max(a, 1e-6))


def wald_block(res, prefix: str) -> dict:
    """Robust Wald test that all coefficients whose names start with `prefix` are zero."""
    names = [n for n in res.params.index if n.startswith(prefix) and ":" not in n]
    if not names:
        return {"chi2": np.nan, "df": 0, "p": np.nan}
    R = np.zeros((len(names), len(res.params)))
    for i, n in enumerate(names):
        R[i, list(res.params.index).index(n)] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = res.wald_test(R, scalar=True)
    return {"chi2": float(w.statistic), "df": len(names), "p": float(w.pvalue)}


def wald_interaction(res) -> dict:
    names = [n for n in res.params.index if ":" in n]
    if not names:
        return {"chi2": np.nan, "df": 0, "p": np.nan}
    R = np.zeros((len(names), len(res.params)))
    for i, n in enumerate(names):
        R[i, list(res.params.index).index(n)] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            w = res.wald_test(R, scalar=True)
            return {"chi2": float(w.statistic), "df": len(names), "p": float(w.pvalue)}
        except Exception as e:  # rank-deficient covariance
            return {"chi2": np.nan, "df": len(names), "p": np.nan, "error": repr(e)[:120]}


def adjusted_contrasts(res, factor: str, levels: list, ref: str) -> pd.DataFrame:
    """All pairwise contrasts between levels of a treatment-coded factor on the link scale."""
    cov = res.cov_params()
    pnames = list(res.params.index)

    def vec(level):
        v = np.zeros(len(pnames))
        if level != ref:
            nm = f"C({factor}, Treatment(reference='{ref}'))[T.{level}]"
            if nm not in pnames:
                return None
            v[pnames.index(nm)] = 1
        return v

    rows = []
    for a, b in itertools.combinations(levels, 2):
        va, vb = vec(a), vec(b)
        if va is None or vb is None:
            continue
        c = va - vb
        est = float(c @ res.params.values)
        se = float(np.sqrt(c @ cov.values @ c))
        z = est / se if se > 0 else np.nan
        pv = 2 * stats.norm.sf(abs(z)) if se > 0 else np.nan
        rows.append({"group_a": a, "group_b": b, "estimate_link": est, "se": se, "z": z, "p": pv,
                     "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p)
    return out


def predicted_means(res, df: pd.DataFrame, factor: str, levels: list) -> dict:
    """Average marginal predictions (response scale): set everyone's factor to level, average."""
    out = {}
    for l in levels:
        d = df.copy()
        d[factor] = l
        out[l] = float(np.mean(res.predict(d)))
    return out


def stratified_perm_diff(df, y, g, a, b, strata, n_perm=2000, seed=0, min_per_cell=3):
    """Within-stratum (e.g. within-makam) comparison of groups a vs b: weighted mean of
    stratum-wise mean differences (weights = harmonic mean of cell sizes), with a
    permutation p-value obtained by permuting labels within strata."""
    rng = np.random.default_rng(seed)
    d = df[df[g].isin([a, b])][[y, g, strata]].dropna()
    cells = []
    for s, x in d.groupby(strata):
        xa, xb = x.loc[x[g] == a, y].to_numpy(), x.loc[x[g] == b, y].to_numpy()
        if len(xa) >= min_per_cell and len(xb) >= min_per_cell:
            cells.append((s, np.concatenate([xa, xb]), len(xa), len(xb)))
    if not cells:
        return {"n_strata": 0}
    w = np.array([2 / (1 / na + 1 / nb) for _, _, na, nb in cells])

    def stat(lbls):
        return float(sum(wi * (v[l].mean() - v[~l].mean()) for wi, (_, v, _, _), l in zip(w, cells, lbls)) / w.sum())

    obs_l = [np.r_[np.ones(na, bool), np.zeros(nb, bool)] for _, _, na, nb in cells]
    obs = stat(obs_l)
    perm = np.array([stat([rng.permutation(l) for l in obs_l]) for _ in range(n_perm)])
    pv = (1 + (np.abs(perm) >= abs(obs) - 1e-15).sum()) / (n_perm + 1)
    pooled_sd = float(np.std(np.concatenate([v for _, v, _, _ in cells]), ddof=1))
    return {"n_strata": len(cells), "strata": ";".join(str(c[0]) for c in cells),
            "n_a": int(sum(c[2] for c in cells)), "n_b": int(sum(c[3] for c in cells)),
            "weighted_mean_diff": obs, "std_diff": obs / pooled_sd if pooled_sd > 0 else np.nan, "p_perm": pv}


def interaction_nested_test(sub: pd.DataFrame, y: str, F: str, Cv: str) -> dict:
    """Full-rank test of the form x makam interaction on a supported sub-design: cell-means
    model (one level per observed cell) vs additive model, both with log_n (OLS F and LR)."""
    d = sub.assign(_cell=sub[F].astype(str) + "|" + sub[Cv].astype(str))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        add_m = smf.ols(f"{y} ~ C({F}) + C({Cv}) + log_n", d).fit()
        cell_m = smf.ols(f"{y} ~ C(_cell) + log_n", d).fit()
    fstat, fp, ddf = cell_m.compare_f_test(add_m)
    lr, lrp, _ = cell_m.compare_lr_test(add_m)
    ea, ec = add_m.model.exog, cell_m.model.exog
    return {"n_cells_used": int(d._cell.nunique()), "rank_additive": int(np.linalg.matrix_rank(ea)),
            "n_params_additive": ea.shape[1], "rank_cell_means": int(np.linalg.matrix_rank(ec)),
            "n_params_cell_means": ec.shape[1], "cell_model_full_rank": int(np.linalg.matrix_rank(ec)) == ec.shape[1],
            "interaction_df": int(ddf), "interaction_F": float(fstat), "interaction_F_p": float(fp),
            "interaction_LR_p": float(lrp), "r2_additive": add_m.rsquared, "r2_cell_means": cell_m.rsquared}
