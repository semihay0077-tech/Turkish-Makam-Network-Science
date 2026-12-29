"""Golden-score audit (requires a local copy of SymbTr).

Selects up to 24 scores deterministically (covering makams, forms and every row class), writes
row-by-row parser records that a human reader can check against the published scores, and saves
the outputs of the current implementation as expected values for tests/golden.  Also runs a
corpus-wide Nota53 <-> Koma53 consistency check.

The expected values are produced by the implementation under test.  They detect later changes in
behaviour but do not validate the implementation independently.  All files written by this script
are derived from SymbTr; they are written to the workspace and must not be redistributed.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.metrics.network_metrics import compute_metrics
from src.networks.build import build_network
from src.preprocessing.parser import parse_file, parse_filename
from src.preprocessing.sequence import extract_sequence
from src.representations.features import all_representations
from src.utils.common import load_config, p

cfg = load_config()
txt = p(cfg["dataset"]["txt_dir"])
if not p("data/manifests/raw_file_inventory.csv").exists():
    sys.exit("File inventory not found. Run: python run_core.py s00 s01 (see docs/data_acquisition.md)")
inv = pd.read_csv(p("data/manifests/raw_file_inventory.csv"), keep_default_na=False)
inv["h"] = inv.file_id.map(lambda f: hashlib.sha256(f.encode()).hexdigest())
inv = inv.sort_values("h")
sel = []
for f in ["sarki", "turku", "pesrev", "sazsemaisi", "kupe", "aranagme", "ilahi", "beste", "agirsemai",
          "yuruksemai", "fantezi", "taksim", "seyir"]:
    sel.append(inv[inv.form == f].file_id.iloc[0])
for col in ["rows_GRACE_ZERO", "rows_MALFORMED", "rows_CONTROL"]:
    c = inv[pd.to_numeric(inv[col], errors="coerce").fillna(0) > 0]
    sel += c.file_id.head(2).tolist()
# additional makam coverage
for m in ["hicaz", "rast", "segah", "saba", "huzzam", "ussak", "nihavent"]:
    sel.append(inv[(inv.makam == m) & (inv.form == "sarki")].file_id.iloc[1])
sel = list(dict.fromkeys(sel))[:24]
outd = p("tests/golden/records")
outd.mkdir(parents=True, exist_ok=True)
p("results/core").mkdir(parents=True, exist_ok=True)
manifest, expected = [], {}
for fid in sel:
    ps = parse_file(txt / f"{fid}.txt")
    ss = extract_sequence(ps)
    # row-by-row record
    seg_of_line = {e.line_no: si for si, s in enumerate(ss.segments) for e in s}
    prev, rows = None, []
    for r in ps.rows:
        trans = ""
        if r.row_class == "NOTE":
            si = seg_of_line[r.line_no]
            if prev is not None and prev[1] == si:
                trans = f"{prev[0]}->{r.koma53}" + (" (self-loop: R1 bin0 only, removed from graph)" if prev[0] == r.koma53 else "")
            elif prev is not None:
                trans = "BREAK (no transition from previous note)"
            prev = (r.koma53, si)
        rows.append({"line": r.line_no, "Sira": r.sira, "Kod": r.code, "Nota53": r.nota53, "Koma53_raw": r.koma53_raw,
                     "Pay": r.pay_raw, "Payda": r.payda_raw, "row_class": r.row_class, "parser_note": r.note,
                     "pitch_identity_koma53": r.koma53 if r.row_class == "NOTE" else "",
                     "duration": str(r.duration) if r.row_class == "NOTE" else "",
                     "segment": seg_of_line.get(r.line_no, ""), "transition_created": trans,
                     "HUMAN_CHECK_ok(Y/N)": "", "HUMAN_comment": ""})
    pd.DataFrame(rows).to_csv(outd / f"{fid}.csv", index=False, encoding="utf-8-sig")
    net = build_network(ss)
    m = compute_metrics(net.W)
    rep = all_representations(ss)
    expected[fid] = {"nodes": net.nodes.tolist(), "edges": net.edges(), "n_segments": len(ss.segments),
                     "n_notes": len(ss.notes), "metrics": {k: (None if v != v else v) for k, v in m.items()},
                     "R1_counts": rep["R1_counts"].tolist(), "R2_counts": rep["R2_counts"].tolist(),
                     "R3": [None if v != v else float(v) for v in rep["R3"]]}
    meta = parse_filename(fid)
    cls = collections.Counter(r.row_class for r in ps.rows)
    manifest.append({"file_id": fid, **{k: meta[k] for k in ["makam", "form", "usul", "composer"]}, "n_rows": len(ps.rows),
                     **{f"n_{k}": v for k, v in cls.items()}, "n_segments": len(ss.segments), "n_nodes": net.n,
                     "n_edges": int((net.W > 0).sum()), "record_file": f"tests/golden/records/{fid}.csv",
                     "automated_inspection": "parser classes, segmentation and transitions generated; Nota53/Koma53 consistency checked",
                     "human_verification_status": "PENDING"})
pd.DataFrame(manifest).to_csv(p("data/manifests/golden_score_manifest.csv"), index=False, encoding="utf-8")
(p("tests/golden") / "golden_expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")

# corpus-wide Nota53 <-> Koma53 consistency
pairs = collections.defaultdict(collections.Counter)
for f in sorted(txt.glob("*.txt")):
    for r in parse_file(f).rows:
        if r.row_class == "NOTE":
            pairs[r.nota53][r.koma53] += 1
incons = {n: dict(c) for n, c in pairs.items() if len(c) > 1}
pd.DataFrame([{"nota53": n, "n_distinct_koma53": len(c), "koma53_counts": json.dumps(dict(c))}
              for n, c in sorted(pairs.items())]).to_csv(p("results/core/nota53_koma53_consistency.csv"), index=False)
print(len(sel), "golden scores;", len(pairs), "distinct Nota53 labels;", len(incons), "labels map to >1 Koma53:",
      list(incons.items())[:10])
