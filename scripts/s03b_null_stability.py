"""Null-model Monte Carlo stability (R=100 primary vs R=1000, and alternate seed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.utils.common import p
P = pd.read_csv(p("results/core/null_model_results.csv"))
rows = []
for tag in ["R1000", "seed2"]:
    S = pd.read_csv(p(f"results/sensitivity/null_model_results_{tag}.csv"))
    m = P.merge(S, on=["file_id", "null", "metric"], suffixes=("_R100", "_alt"))
    m = m[~m.invariant_equal_observed_R100.astype(bool)]
    for (nl, met), g in m.groupby(["null", "metric"]):
        sig1 = g.p_two_sided_R100 < .05; sig2 = g.p_two_sided_alt < .05
        rows.append({"comparison": f"R100_vs_{tag}", "null": nl, "metric": met, "n_pieces": len(g),
                     "spearman_z": g.z_R100.corr(g.z_alt, method="spearman"),
                     "median_abs_diff_null_mean": (g.null_mean_R100 - g.null_mean_alt).abs().median(),
                     "median_rel_diff_null_mean": ((g.null_mean_R100 - g.null_mean_alt).abs() / g.null_mean_alt.abs()).median(),
                     "agreement_p_lt_0.05": (sig1 == sig2).mean(), "frac_sig_R100": sig1.mean(), "frac_sig_alt": sig2.mean(),
                     "min_attainable_p_two_sided_R100": 2 / 101,
                     "median_mc_se_p_R100": np.sqrt(g.p_two_sided_R100.clip(0, 1) * (1 - g.p_two_sided_R100.clip(0, 1)) / 100).median()})
out = pd.DataFrame(rows)
out.to_csv(p("results/sensitivity/null_model_stability.csv"), index=False)
print(out.round(4).to_string())
