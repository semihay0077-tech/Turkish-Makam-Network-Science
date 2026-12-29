"""Dataset provenance, raw file inventory, schema and event-code audit.

Outputs: data/manifests/dataset_provenance.json, data/manifests/raw_file_inventory.csv,
         results/core/event_code_audit.csv

The Zenodo record metadata is optional: it is saved by the online download step and is absent in
the manual (offline) workflow.
"""
import collections
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.preprocessing.parser import CODE_NAMES, EXPECTED_COLUMNS, parse_file, parse_filename
from src.utils.common import WORKSPACE, get_logger, load_config, p, sha256_file, write_json

log = get_logger("s01_provenance_and_audit")
cfg = load_config()
txt_dir = p(cfg["dataset"]["txt_dir"])
files = sorted(txt_dir.glob("*.txt"))
if not files:
    sys.exit(f"No TXT scores in {txt_dir}. Run: python scripts/s00_download_data.py (see docs/data_acquisition.md)")
log.info("found %d txt files", len(files))
for d in ["data/manifests", "results/core"]:
    p(d).mkdir(parents=True, exist_ok=True)

rec = p("data/raw/zenodo_record_15470412.json")
zen = json.loads(rec.read_text(encoding="utf-8")) if rec.exists() else {}
zmeta = zen.get("metadata", {})
archive = p(cfg["dataset"]["archive"])
import hashlib
md5 = hashlib.md5(archive.read_bytes()).hexdigest()
zen_files = {f["key"]: f for f in zen.get("files", [])}
zen_txt = zen_files.get("txt_v3.zip", {})
published_md5 = zen_txt.get("checksum") or "md5:" + cfg["dataset"]["archive_md5"]
prov = {
    "dataset": "SymbTr", "version_label_on_zenodo": zmeta.get("version"),
    "zenodo_title": zmeta.get("title"), "doi": zen.get("doi") or cfg["dataset"]["doi"],
    "zenodo_record": zen.get("id"), "zenodo_publication_date": zmeta.get("publication_date"),
    "zenodo_license": zmeta.get("license", {}),
    "download_url": zen_txt.get("links", {}).get("self"),
    "download_date_utc": dt.datetime.fromtimestamp(archive.stat().st_mtime, dt.timezone.utc).isoformat(),
    "archive_file": str(archive.relative_to(WORKSPACE)), "archive_size_bytes": archive.stat().st_size,
    "archive_md5": md5, "archive_md5_published": published_md5,
    "archive_md5_matches_published": "md5:" + md5 == published_md5,
    "archive_sha256": sha256_file(archive),
    "extraction_dir": str(txt_dir.relative_to(WORKSPACE)),
    "extraction_timestamp_utc": dt.datetime.fromtimestamp(txt_dir.stat().st_mtime, dt.timezone.utc).isoformat(),
    "n_txt_files": len(files),
    "other_zenodo_files_not_used": [k for k in zen_files if k != "txt_v3.zip"],
    "note": "Original TXT notation used as ground truth; MIDI/MusicXML/time-series CSV not used.",
}

inv, rows_out = [], []
code_counter = collections.Counter()
code_files = collections.defaultdict(set)
code_example = {}
header_counter = collections.Counter()
for f in files:
    ps = parse_file(f)
    meta = parse_filename(ps.file_id)
    header_counter["\t".join(ps.header)] += 1
    cls_count = collections.Counter(r.row_class for r in ps.rows)
    inv.append({"file_id": ps.file_id, "file_name": f.name, "sha256": ps.sha256, "size_bytes": f.stat().st_size,
                "encoding": ps.encoding, "decode_replacements": ps.decode_replacements,
                "header_matches_expected": ps.header == EXPECTED_COLUMNS, "n_rows": len(ps.rows),
                **{f"rows_{k}": v for k, v in cls_count.items()}, **meta})
    for r in ps.rows:
        key = (r.code, r.row_class)
        code_counter[key] += 1
        code_files[key].add(ps.file_id)
        code_example.setdefault(key, f"{ps.file_id}:L{r.line_no} Nota53={r.nota53} Koma53={r.koma53_raw} "
                                     f"Pay={r.pay_raw} Payda={r.payda_raw}")

inv = pd.DataFrame(inv).fillna({c: 0 for c in ["rows_NOTE", "rows_REST", "rows_CONTROL", "rows_GRACE_ZERO",
                                                "rows_MALFORMED", "rows_SEGMENT_BOUNDARY"]})
inv.to_csv(p("data/manifests/raw_file_inventory.csv"), index=False, encoding="utf-8")
audit = pd.DataFrame([{"code": k[0], "code_name": CODE_NAMES.get(k[0], "see code table"),
                       "row_class": k[1], "n_rows": n, "n_files": len(code_files[k]),
                       "example": code_example[k]} for k, n in code_counter.items()]
                     ).sort_values("n_rows", ascending=False)
audit.to_csv(p("results/core/event_code_audit.csv"), index=False, encoding="utf-8")

prov.update({
    "n_unique_makam_labels_raw": int(inv.makam.nunique()), "n_unique_form_labels_raw": int(inv.form.nunique()),
    "n_unique_usul_labels_raw": int(inv.usul.replace("", pd.NA).nunique()),
    "n_unique_composer_labels_raw": int(inv.composer.replace("", pd.NA).nunique()),
    "n_files_empty_composer": int((inv.composer == "").sum()),
    "n_filenames_ambiguous": int(inv.filename_ambiguous.sum()),
    "headers_observed": {k: v for k, v in header_counter.items()},
    "encodings_observed": inv.encoding.value_counts().to_dict(),
})
write_json(prov, p("data/manifests/dataset_provenance.json"))
log.info("provenance: %s", {k: prov[k] for k in ["n_txt_files", "archive_md5_matches_published",
                                                 "n_unique_makam_labels_raw", "n_unique_form_labels_raw",
                                                 "n_unique_usul_labels_raw", "n_unique_composer_labels_raw"]})
print(audit.to_string(index=False))
