"""Run records for backtests, so a report can tell which results are out of date.

Every backtest writes data/backtests/<name>.meta.json (and appends the same record to
data/backtests/runs.jsonl) with fingerprints of the code and data it used:

  code_hash  sha256 of the harness and the model's own source file
  data_hash  sha256 of the frame from harness.load_frame() (clean demand + weather)

check() recomputes both fingerprints and labels each backtest:

  current       code and data both match today's
  code changed  the harness or the model's source changed since the run
  data changed  data/clean changed since the run (new download, new cleaning rule)
  no record     the backtest predates run records (before Dec 2, 2026)
"""
import datetime as dt
import hashlib
import inspect
import json
import subprocess
from pathlib import Path

import pandas as pd

from .config import ROOT
from .harness import OUT

HARNESS_FILES = ["src/gridfc/harness.py"]


def _sha(parts: list[bytes]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()[:16]


def code_hash(model_files: list[str]) -> str:
    return _sha([(ROOT / f).read_bytes() for f in sorted(set(HARNESS_FILES + model_files))])


def data_hash(frame: pd.DataFrame) -> str:
    rows = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    return _sha([rows, "|".join(map(str, frame.columns)).encode()])


def model_files(model) -> list[str]:
    """Repo-relative source file of the model's class ([] for the PJM benchmark)."""
    src = None if model is None else inspect.getsourcefile(type(model))
    return [] if src is None else [str(Path(src).resolve().relative_to(ROOT))]


def git_state() -> dict:
    def run(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": run("rev-parse", "--short", "HEAD"),
            "git_dirty": None if status is None else bool(status)}


def record(name: str, model, frame: pd.DataFrame, start: str, end: str, rows: int,
           seconds: float, out: Path = OUT) -> dict:
    files = model_files(model)
    rec = {"model": name, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "start": start, "end": end, "rows": rows, "seconds": round(seconds, 1),
           "code_files": sorted(set(HARNESS_FILES + files)), "code_hash": code_hash(files),
           "data_hash": data_hash(frame), **git_state()}
    (out / f"{name}.meta.json").write_text(json.dumps(rec, indent=2) + "\n")
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def check(names: list[str], frame: pd.DataFrame, out: Path = OUT) -> pd.DataFrame:
    """One row per backtest: when it ran, from which commit, and whether it is current."""
    now_data = data_hash(frame)
    rows = []
    for name in names:
        p = out / f"{name}.meta.json"
        if not p.exists():
            rows.append({"model": name, "status": "no record"})
            continue
        rec = json.loads(p.read_text())
        files = [f for f in rec["code_files"] if f not in HARNESS_FILES]
        missing = [f for f in rec["code_files"] if not (ROOT / f).exists()]
        if missing or code_hash(files) != rec["code_hash"]:
            status = "code changed"
        elif rec["data_hash"] != now_data:
            status = "data changed"
        else:
            status = "current"
        commit = rec.get("git_commit") or "?"
        rows.append({"model": name, "status": status, "run": rec["created_utc"][:16].replace("T", " "),
                     "commit": commit + ("+edits" if rec.get("git_dirty") else "")})
    return pd.DataFrame(rows).set_index("model")
