"""Build (or check) ``results/run_manifest.csv`` from the repo state."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
SAVED_DIR = REPO_ROOT / "saved"
OUTPUTS_DIR = REPO_ROOT / "outputs"
MANIFEST_PATH = RESULTS_DIR / "run_manifest.csv"

SCHEMA = (
    "run_id",
    "experiment_id",
    "git_commit",
    "command",
    "config_path",
    "seed",
    "data_split_checksum",
    "input_artifact_checksum",
    "output_path",
    "output_checksum",
    "start_time",
    "end_time",
    "host",
    "device",
    "n_users",
    "manifest_status",
    "notes",
)

SEED_RE = re.compile(r"(?:^|[_/])seed[_-]?(\d+)|_(\d{2,3})(?:[._]|$)")


@dataclass
class ManifestRow:
    output_path: str
    output_checksum: str
    git_commit: str = ""
    experiment_id: str = ""
    seed: str = ""
    config_path: str = ""
    command: str = ""
    data_split_checksum: str = ""
    input_artifact_checksum: str = ""
    start_time: str = ""
    end_time: str = ""
    host: str = ""
    device: str = ""
    n_users: str = ""
    manifest_status: str = "legacy_unknown"
    notes: str = ""

    def run_id(self) -> str:
        return f"{self.experiment_id or 'legacy'}::{self.output_checksum[:12]}"

    def to_csv_row(self) -> dict[str, str]:
        return {
            "run_id": self.run_id(),
            "experiment_id": self.experiment_id,
            "git_commit": self.git_commit,
            "command": self.command,
            "config_path": self.config_path,
            "seed": self.seed,
            "data_split_checksum": self.data_split_checksum,
            "input_artifact_checksum": self.input_artifact_checksum,
            "output_path": self.output_path,
            "output_checksum": self.output_checksum,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "host": self.host,
            "device": self.device,
            "n_users": self.n_users,
            "manifest_status": self.manifest_status,
            "notes": self.notes,
        }


def _sha256_file(path: Path, chunk: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _git_last_commit_for(rel: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--pretty=%H", "--", str(rel)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return ""


def _experiment_id_from_csv_name(name: str) -> str:
    base = name.removesuffix(".csv")
    for suffix in ("_summary", "_stats", "_full", "_deltas", "_legacy_permuted"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base


def _seed_from_csv_name(name: str) -> str:
    m = SEED_RE.search(name)
    if not m:
        return ""
    return m.group(1) or m.group(2) or ""


def _matched_saved_runs(experiment_id: str) -> list[Path]:
    if not SAVED_DIR.exists():
        return []
    matches: list[Path] = []
    keys = [experiment_id]
    base = experiment_id
    for prefix in ("stats_", "exp_", "agg_"):
        if base.startswith(prefix):
            keys.append(base[len(prefix):])
    for key in keys:
        if not key:
            continue
        matches.extend(p for p in SAVED_DIR.glob(f"{key}*") if p.is_dir())
        matches.extend(p for p in SAVED_DIR.glob(f"*{key}*") if p.is_dir() and p not in matches)
    seen: set[Path] = set()
    out: list[Path] = []
    for p in matches:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _build_row(csv_path: Path) -> ManifestRow:
    rel = csv_path.relative_to(REPO_ROOT)
    row = ManifestRow(
        output_path=str(rel),
        output_checksum=_sha256_file(csv_path),
        git_commit=_git_last_commit_for(rel),
        experiment_id=_experiment_id_from_csv_name(csv_path.name),
    )
    row.seed = _seed_from_csv_name(csv_path.name)
    saved_matches = _matched_saved_runs(row.experiment_id)
    if saved_matches:
        row.notes = f"saved_candidates={len(saved_matches)}"
        row.manifest_status = "partial_legacy"
        for run_dir in saved_matches:
            cfg = run_dir / "config.yaml"
            if cfg.exists():
                row.config_path = str(cfg.relative_to(REPO_ROOT))
                row.manifest_status = "partial_legacy"
                break
    if row.git_commit and row.manifest_status == "legacy_unknown":
        row.manifest_status = "partial_legacy"
    return row


def _iter_csv_files() -> Iterable[Path]:
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if p.name == "run_manifest.csv":
            continue
        yield p


def _read_existing_preserved_rows(path: Path) -> list[dict[str, str]]:
    """Existing manifest rows that must survive a rebuild."""
    if not path.exists():
        return []
    out: list[dict[str, str]] = []
    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            status = r.get("manifest_status", "")
            notes = r.get("notes", "")
            if status in {"full", "partial_runtime"} or notes.startswith("manual:"):
                out.append(r)
    return out


def build(write: bool = True) -> tuple[list[ManifestRow], list[dict[str, str]]]:
    preserved = _read_existing_preserved_rows(MANIFEST_PATH)
    covered_outputs: set[Path] = set()
    for r in preserved:
        out = r.get("output_path", "")
        if not out:
            continue
        p = Path(out)
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            covered_outputs.add(p.resolve())
        except OSError:
            pass
    rows: list[ManifestRow] = []
    for csv_path in _iter_csv_files():
        try:
            resolved = csv_path.resolve()
        except OSError:
            resolved = csv_path
        if resolved in covered_outputs:
            continue
        row = _build_row(csv_path)
        rows.append(row)
    if write:
        with MANIFEST_PATH.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(SCHEMA))
            writer.writeheader()
            for rec in preserved:
                writer.writerow({k: rec.get(k, "") for k in SCHEMA})
            for row in rows:
                writer.writerow(row.to_csv_row())
    return rows, preserved


def check() -> int:
    """Return 0 iff every results/*.csv (except the manifest itself) has a row."""
    if not MANIFEST_PATH.exists():
        print("FAIL: results/run_manifest.csv does not exist", file=sys.stderr)
        return 1
    covered: set[str] = set()
    with MANIFEST_PATH.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            covered.add(r["output_path"])
    missing: list[str] = []
    for csv_path in _iter_csv_files():
        rel = str(csv_path.relative_to(REPO_ROOT))
        if rel not in covered:
            missing.append(rel)
    if missing:
        print(f"FAIL: {len(missing)} CSV(s) missing manifest rows:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 1
    print(f"OK: manifest covers {len(covered)} result CSV(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 iff every results/*.csv has a manifest row; do not write.",
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    rows, preserved = build(write=True)
    print(
        f"Wrote {len(preserved)} preserved + {len(rows)} reconstructed legacy "
        f"row(s) to {MANIFEST_PATH.relative_to(REPO_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
