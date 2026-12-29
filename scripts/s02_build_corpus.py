"""Cleaning, eligibility, corpus characterisation, networks, metrics (no nulls), representations.

Usage: python scripts/s02_build_corpus.py [--pilot IDS_FILE]
--pilot takes a user-supplied text file with one file_id per line and writes to results/pilot.
"""
import argparse
import collections
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.metrics.network_metrics import compute_metrics
from src.networks.build import build_network, net_to_records
from src.preprocessing.parser import parse_file, parse_filename
from src.preprocessing.sequence import extract_sequence
from src.representations.features import R1_NAMES, R2_NAMES, R3_NAMES, UNFOLD_MAX, all_representations
from src.utils.common import Timer, get_logger, load_config, p, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", default=None, help="file with file_ids; writes to results/pilot")
args = ap.parse_args()
log = get_logger("s02_build_corpus")
cfg = load_config()
inc = cfg["inclusion"]
files = sorted(p(cfg["dataset"]["txt_dir"]).glob("*.txt"))
outdir_res = p("results/core")
outdir_data = p("data/processed")
if args.pilot:
    ids = set(Path(args.pilot).read_text(encoding="utf-8").split())
    files = [f for f in files if f.stem in ids]
    outdir_res = outdir_data = p("results/pilot")
outdir_res.mkdir(parents=True, exist_ok=True)
outdir_data.mkdir(parents=True, exist_ok=True)
if not files:
    sys.exit("No TXT scores found. Run: python scripts/s00_download_data.py (see docs/data_acquisition.md)")
log.info("processing %d files -> %s", len(files), outdir_data)

recs, note_rows, nodes_all, edges_all, metric_rows, rep_rows = [], [], [], [], [], []
timer = Timer().__enter__()
for f in files:
    try:
        ps = parse_file(f)
    except Exception as e:  # noqa
        recs.append({"file_id": f.stem, "parse_error": repr(e), **parse_filename(f.stem)})
        continue
    ss = extract_sequence(ps)
    meta = parse_filename(ps.file_id)
    notes = ss.notes
    ks = [e.koma for e in notes]
    nota = {}
    for e in notes:
        nota.setdefault(e.koma, e.nota53)
    # musical-content hashes for duplicate detection
    seq_full = [(r.row_class, r.koma53, r.pay, r.payda) for r in ps.rows if r.row_class in ("NOTE", "REST")]
    h_full = hashlib.sha256(repr(seq_full).encode()).hexdigest()
    h_pitch = hashlib.sha256(repr(ks).encode()).hexdigest()
    pairs = [(s[i].koma, s[i + 1].koma) for s in ss.segments for i in range(len(s) - 1)]
    a = ss.audit
    rec = {"file_id": ps.file_id, "sha256": ps.sha256, **meta, "encoding": ps.encoding,
           "n_valid_notes": len(notes), "n_distinct_pitches": len(set(ks)),
           "n_valid_transitions_nonself": sum(1 for x, y in pairs if x != y),
           "pitch_min": min(ks) if ks else np.nan, "pitch_max": max(ks) if ks else np.nan,
           "pitch_range": (max(ks) - min(ks)) if ks else np.nan,
           "music_hash": h_full, "pitch_seq_hash": h_pitch, **a}
    recs.append(rec)
    for si, s in enumerate(ss.segments):
        for t, e in enumerate(s):
            note_rows.append((ps.file_id, si, t, e.koma, e.nota53, e.duration.numerator, e.duration.denominator,
                              e.line_no, e.code))
    for variant in ["primary", "selfloop", "octave_folded"]:
        net = build_network(ss, variant)
        nr, er = net_to_records(ps.file_id, net, nota if variant != "octave_folded" else None)
        nodes_all += nr
        edges_all += er
        m = compute_metrics(net.W, loops=(variant == "selfloop"))
        metric_rows.append({"file_id": ps.file_id, "variant": variant, **m})
    if notes:
        rep = all_representations(ss)
        rep_rows.append((ps.file_id, rep))
timer.__exit__()
log.info("parsed+built in %.1fs", timer.dt)

corpus = pd.DataFrame(recs)
# ---------------- eligibility (rules fixed in configs/frozen_primary_analysis.yaml) -------------
reason = pd.Series("", index=corpus.index)
def flag(mask, why):
    m = mask & (reason == "")
    reason[m] = why
if "parse_error" in corpus:
    flag(corpus.parse_error.notna(), "parse_error")
flag(corpus.form.isin(inc["exclude_form_labels"]), "didactic_form_label")
flag((corpus.makam == "") | (corpus.form == ""), "missing_makam_or_form")
flag(corpus.n_valid_notes < inc["min_valid_notes"], "too_few_valid_notes")
flag(corpus.n_distinct_pitches < inc["min_nodes"], "too_few_nodes")
flag(corpus.n_valid_transitions_nonself < inc["min_edges"], "no_nonself_transitions")
# exact file duplicates & exact musical duplicates (keep alphabetically first eligible id)
corpus["dup_file_group"] = corpus.groupby("sha256").file_id.transform("first")
corpus["dup_music_group"] = corpus.groupby("music_hash").file_id.transform("first")
corpus["dup_music_group_size"] = corpus.groupby("music_hash").file_id.transform("size")
corpus["dup_pitchseq_group_size"] = corpus.groupby("pitch_seq_hash").file_id.transform("size")
corpus["same_title_makam_composer_n"] = corpus.groupby(["makam", "name_slug", "composer"]).file_id.transform("size")
corpus.loc[corpus.name_slug.isin(["", "1", "2", "3"]), "same_title_makam_composer_n"] = 1
elig = reason == ""
first_eligible = corpus[elig].sort_values("file_id").groupby("music_hash").file_id.first()
is_dup = elig & corpus.music_hash.map(first_eligible).ne(corpus.file_id)
reason[is_dup] = "exact_musical_duplicate"
corpus["exclusion_reason"] = reason
corpus["included_core"] = reason == ""
corpus["near_duplicate_candidate"] = (corpus.dup_pitchseq_group_size > corpus.dup_music_group_size) | (
    corpus.same_title_makam_composer_n > 1)

core = corpus[corpus.included_core]
# group eligibility (counts only; no outcomes are used)
mk = core.makam.value_counts().rename_axis("makam").reset_index(name="n")
mk = mk.sort_values(["n", "makam"], ascending=[False, True]).reset_index(drop=True)
mk["rank"] = np.arange(1, len(mk) + 1)
mk["top20_eligible"] = (mk["rank"] <= cfg["groups"]["makam_top_k"]) & (mk.n >= cfg["groups"]["makam_min_n"])
fm = core.form.value_counts().rename_axis("form").reset_index(name="n").sort_values(["n", "form"], ascending=[False, True])
fm["expA_eligible"] = fm.n >= cfg["groups"]["form_min_n"]
corpus["top20_makam"] = corpus.makam.isin(mk[mk.top20_eligible].makam) & corpus.included_core
corpus["expA_form"] = corpus.form.isin(fm[fm.expA_eligible].form) & corpus.included_core

# ---------------- write outputs ----------------
corpus.to_csv(outdir_res / "corpus_manifest.csv", index=False, encoding="utf-8")
corpus[~corpus.included_core][["file_id", "makam", "form", "usul", "composer", "n_valid_notes",
                               "exclusion_reason", "dup_music_group"]].to_csv(outdir_res / "excluded_scores.csv",
                                                                             index=False, encoding="utf-8")
mk.to_csv(outdir_res / "makam_counts.csv", index=False, encoding="utf-8")
fm.to_csv(outdir_res / "form_counts.csv", index=False, encoding="utf-8")
pd.crosstab(core.makam, core.form).to_csv(outdir_res / "makam_form_contingency.csv", encoding="utf-8")

pd.DataFrame(note_rows, columns=["file_id", "segment", "pos", "koma53", "nota53", "dur_num", "dur_den",
                                 "line_no", "code"]).to_parquet(outdir_data / "notes.parquet", index=False)
pd.DataFrame(nodes_all).to_parquet(outdir_data / "network_nodes.parquet", index=False)
pd.DataFrame(edges_all).to_parquet(outdir_data / "network_edges.parquet", index=False)
pd.DataFrame(metric_rows).to_csv(outdir_res / "graph_metrics_base.csv", index=False)

ids = [r[0] for r in rep_rows]
def mat(key, names):
    return pd.DataFrame(np.vstack([r[1][key] for r in rep_rows]), columns=names, index=pd.Index(ids, name="file_id"))
mat("R1", R1_NAMES).to_csv(outdir_data / "R1.csv")
mat("R2", R2_NAMES).to_csv(outdir_data / "R2.csv")
mat("R3", R3_NAMES).to_csv(outdir_data / "R3.csv")
mat("R3rel", [n.replace("R3_", "R3rel_") for n in R3_NAMES]).to_csv(outdir_data / "R3_first_note_relative.csv")
mat("U_signed", [f"Us_{d:+d}" for d in range(-UNFOLD_MAX, UNFOLD_MAX + 1)]).to_csv(outdir_data / "U_signed.csv")
mat("U_abs", [f"Ua_{d}" for d in range(UNFOLD_MAX + 1)]).to_csv(outdir_data / "U_abs.csv")
mat("R1_counts", [n + "_count" for n in R1_NAMES]).to_csv(outdir_data / "R1_counts.csv")
mat("R2_counts", [n + "_count" for n in R2_NAMES]).to_csv(outdir_data / "R2_counts.csv")
flags = pd.DataFrame([{**r[1]["R3_flags"], "file_id": r[0], "R2_same_note_count": r[1]["R2_same_note"],
                       "n_pairs": r[1]["n_pairs"], "n_same": r[1]["n_same"],
                       "n_exact_octave_nonzero": r[1]["n_exact_octave_nonzero"],
                       "n_octave_spanning": r[1]["n_octave_spanning"],
                       "R1_zero_vector": bool(r[1]["R1_counts"].sum() == 0),
                       "R2_zero_vector": bool(r[1]["R2_counts"].sum() == 0)} for r in rep_rows]).fillna(0)
flags.to_csv(outdir_data / "representation_quality_audit.csv", index=False)

summ = {"n_files": len(corpus), "n_included_core": int(corpus.included_core.sum()),
        "exclusions": corpus.exclusion_reason.replace("", "included").value_counts().to_dict(),
        "core_n_makams": int(core.makam.nunique()), "core_n_forms": int(core.form.nunique()),
        "core_n_usuls": int(core.usul.replace("", pd.NA).nunique()),
        "core_n_composers": int(core.composer.replace("", pd.NA).nunique()),
        "core_total_notes": int(core.n_valid_notes.sum()),
        "n_top20_makams_eligible": int(mk.top20_eligible.sum()),
        "expA_forms": fm[fm.expA_eligible].form.tolist(),
        "n_expA_pieces": int(corpus.expA_form.sum()), "n_top20_pieces": int(corpus.top20_makam.sum()),
        "runtime_s": timer.dt}
write_json(summ, outdir_res / "corpus_build_summary.json")
log.info("summary %s", summ)
