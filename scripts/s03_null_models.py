"""Null-model experiments with checkpoint/resume and parallel workers.

Usage: python scripts/s03_null_models.py [--pilot] [--n 100] [--subset FILE] [--tag NAME]
Outputs (results/core or results/pilot):
  null_chunks/*.parquet (checkpoints), null_model_draws.parquet, null_model_results.csv,
  null_model_invariant_checks.csv, graph_metrics.csv (primary metrics incl. rho_w)
"""
import argparse
import hashlib
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.metrics.network_metrics import compute_metrics, weighted_reciprocity_rho
from src.networks.build import net_from_records
from src.null_models.nulls import NULLS, check_invariants
from src.utils.common import Timer, get_logger, load_config, n_workers, p, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--subset", default=None, help="text file with file_ids (sensitivity budget runs)")
ap.add_argument("--tag", default="")
ap.add_argument("--nulls", default="A,B,A_MS")
ap.add_argument("--seed-offset", type=int, default=0)
args = ap.parse_args()
cfg = load_config()
R = args.n or cfg["null_models"]["n_randomizations"]
base_seed = cfg["null_models"]["base_seed"] + args.seed_offset
log = get_logger("s03_null_models")
src_dir = p("results/pilot") if args.pilot else p("data/processed")
out = (p("results/pilot") if args.pilot else (p("results/sensitivity") if args.tag else p("results/core")))
tag = f"_{args.tag}" if args.tag else ""
chunk_dir = out / f"null_chunks{tag}"
chunk_dir.mkdir(parents=True, exist_ok=True)
corpus = pd.read_csv((p("results/pilot") if args.pilot else p("results/core")) / "corpus_manifest.csv")
ids = corpus.loc[corpus.included_core, "file_id"].tolist()
if args.subset:
    keep = set(Path(args.subset).read_text(encoding="utf-8").split())
    ids = [i for i in ids if i in keep]
nodes = pd.read_parquet(src_dir / "network_nodes.parquet")
edges = pd.read_parquet(src_dir / "network_edges.parquet")
nodes = nodes[(nodes.variant == "primary") & nodes.file_id.isin(ids)]
edges = edges[(edges.variant == "primary") & edges.file_id.isin(ids)]
ng = dict(tuple(nodes.groupby("file_id")))
eg = dict(tuple(edges.groupby("file_id")))
nulls = args.nulls.split(",")
NULL_CODE = {"A": 1, "B": 2, "A_MS": 3}
KEEP = ["density", "reciprocity_fraction", "reciprocity", "weighted_reciprocity_r", "mean_node_entropy",
        "global_efficiency", "weighted_global_efficiency", "weighted_global_efficiency_inverse"]


def file_seed(fid: str) -> int:
    return int(hashlib.sha256(fid.encode()).hexdigest()[:8], 16)


def run_one(fid, node_df, edge_df):
    e = edge_df[["src", "dst", "weight"]].itertuples(index=False) if edge_df is not None else []
    net = net_from_records(node_df.node.tolist(), list(e))
    draws, checks = [], []
    for nk in nulls:
        ss = np.random.SeedSequence([base_seed, file_seed(fid), NULL_CODE[nk]])
        rng = np.random.default_rng(ss)
        ok = 0
        for d in range(R):
            Rm = NULLS[nk](net.W, rng)
            chk = check_invariants(net.W, Rm, nk)
            ok += chk["all_ok"]
            m = compute_metrics(Rm)
            draws.append({"file_id": fid, "null": nk, "draw": d, **{k: m[k] for k in KEEP}})
        checks.append({"file_id": fid, "null": nk, "n_draws": R, "n_invariants_ok": ok,
                       "seed_entropy": str(ss.entropy), "seed_spawn_key": f"{base_seed},{file_seed(fid)},{NULL_CODE[nk]}"})
    return draws, checks


chunks = [ids[i:i + 100] for i in range(0, len(ids), 100)]
timer = Timer().__enter__()
for ci, ch in enumerate(chunks):
    fp = chunk_dir / f"chunk_{ci:03d}_R{R}.parquet"
    if fp.exists():
        log.info("chunk %d exists - skipping (resume)", ci)
        continue
    res = Parallel(n_jobs=n_workers())(delayed(run_one)(fid, ng[fid], eg.get(fid)) for fid in ch)
    d = pd.DataFrame([x for r in res for x in r[0]])
    c = pd.DataFrame([x for r in res for x in r[1]])
    c.to_parquet(chunk_dir / f"checks_{ci:03d}_R{R}.parquet", index=False)
    d.to_parquet(fp, index=False)
    log.info("chunk %d/%d done (%d files) elapsed %.0fs", ci + 1, len(chunks), len(ch), time.time() - timer.t0)
timer.__exit__()
draws = pd.concat([pd.read_parquet(f) for f in sorted(chunk_dir.glob(f"chunk_*_R{R}.parquet"))])
checks = pd.concat([pd.read_parquet(f) for f in sorted(chunk_dir.glob(f"checks_*_R{R}.parquet"))])
draws = draws[draws.file_id.isin(ids)]
draws.to_parquet(out / f"null_model_draws{tag}.parquet", index=False)
checks.to_csv(out / f"null_model_invariant_checks{tag}.csv", index=False)

base = pd.read_csv((p("results/pilot") if args.pilot else p("results/core")) / "graph_metrics_base.csv")
obs = base[(base.variant == "primary") & base.file_id.isin(ids)].set_index("file_id")
rows = []
for (fid, nk), g in draws.groupby(["file_id", "null"]):
    for k in KEEP:
        x = g[k].to_numpy(dtype=float)
        o = float(obs.at[fid, k])
        xv = x[~np.isnan(x)]
        n = len(xv)
        if np.isnan(o) or n == 0:
            rows.append({"file_id": fid, "null": nk, "metric": k, "observed": o, "n_valid": n})
            continue
        mu, sd = xv.mean(), xv.std(ddof=1) if n > 1 else np.nan
        invariant = bool(np.all(np.isclose(xv, o, rtol=0, atol=1e-12)))
        if invariant or not (sd > 1e-12):
            sd = 0.0 if n > 1 else sd   # exact zero variance (float noise suppressed)
        pl = (1 + (xv <= o + 1e-12).sum()) / (n + 1)
        pu = (1 + (xv >= o - 1e-12).sum()) / (n + 1)
        rows.append({"file_id": fid, "null": nk, "metric": k, "observed": o, "null_mean": mu, "null_sd": sd,
                     "null_q025": np.quantile(xv, .025), "null_q975": np.quantile(xv, .975),
                     "diff": o - mu, "z": (o - mu) / sd if sd and sd > 0 else np.nan,
                     "zero_null_variance": bool(not (sd and sd > 0)), "invariant_equal_observed": invariant,
                     "p_lower": pl, "p_upper": pu, "p_two_sided": min(1.0, 2 * min(pl, pu)), "n_valid": n})
res = pd.DataFrame(rows)
res.to_csv(out / f"null_model_results{tag}.csv", index=False)

if not args.tag:
    rnm = res[(res.metric == "weighted_reciprocity_r")].pivot(index="file_id", columns="null", values="null_mean")
    gm = obs.copy()
    for nk in [c for c in ["A", "B", "A_MS"] if c in rnm.columns]:
        gm[f"weighted_reciprocity_rho_null{nk}"] = [weighted_reciprocity_rho(gm.at[f, "weighted_reciprocity_r"],
                                                                             rnm.at[f, nk] if f in rnm.index else np.nan)
                                                    for f in gm.index]
    prim = cfg["null_models"]["weighted_reciprocity_rho_null"]
    gm["weighted_reciprocity"] = gm[f"weighted_reciprocity_rho_null{prim}"]
    gm.reset_index().to_csv(out / "graph_metrics.csv", index=False)
write_json({"R": R, "n_files": len(ids), "nulls": nulls, "runtime_s": timer.dt,
            "invariant_failures": int((checks.n_invariants_ok < checks.n_draws).sum())},
           out / f"null_run_summary{tag}.json")
log.info("done: %d files x %s x %d draws in %.0fs; invariant failures=%d", len(ids), nulls, R, timer.dt,
         int((checks.n_invariants_ok < checks.n_draws).sum()))
