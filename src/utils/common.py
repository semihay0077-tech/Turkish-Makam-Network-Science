"""Shared utilities: project paths, config, logging, hashing."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _workspace() -> Path:
    """Directory for the dataset and all generated files.  It must lie outside the repository."""
    env = os.environ.get("MAKAM_WORKSPACE")
    ws = Path(env).expanduser().resolve() if env else ROOT.parent / f"{ROOT.name}-workspace"
    if ws == ROOT or ROOT in ws.parents:
        sys.exit(f"MAKAM_WORKSPACE must be outside the repository: {ws}")
    return ws


WORKSPACE = _workspace()
LOCAL_DIRS = ("data", "results", "figures", "tables", "logs", "tests/golden")

# Consoles with a legacy code page (e.g. Windows) cannot print all characters used in summaries.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def p(*parts) -> Path:
    """Resolve a project path: data and outputs in the workspace, everything else in the repository."""
    rel = Path(*parts)
    local = any(rel.is_relative_to(d) for d in LOCAL_DIRS)
    return (WORKSPACE if local else ROOT) / rel


def load_config(name: str = "frozen_primary_analysis.yaml") -> dict:
    with open(p("configs", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_logger(name: str) -> logging.Logger:
    p("logs").mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    fh = logging.FileHandler(p("logs", f"{name}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    return lg


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def n_workers(default: int | None = None) -> int:
    env = os.environ.get("MAKAM_WORKERS")
    if env:
        return int(env)
    return default or max(1, (os.cpu_count() or 2) - 2)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
