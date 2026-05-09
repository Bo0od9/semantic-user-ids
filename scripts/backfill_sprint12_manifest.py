"""Retroactive run-manifest backfill for legacy run artifacts."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"
SAVED_DIR = REPO_ROOT / "saved"
COMPAT_DIR = REPO_ROOT / "artifacts" / "compatibility"
ITEM_CODES_DIR = REPO_ROOT / "artifacts" / "item_codes"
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

LEGACY_AMENDED = "partial_legacy_amended"
SEED_RE = re.compile(r"seed[_-]?(\d+)")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)




def _sha256_file(path: Path, chunk: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _sha256_path(path: Path) -> str:
    if path.is_file():
        return _sha256_file(path)
    if path.is_dir():
        h = hashlib.sha256()
        for sub in sorted(path.rglob("*")):
            if not sub.is_file():
                continue
            h.update(sub.relative_to(path).as_posix().encode())
            h.update(b"\0")
            h.update(_sha256_file(sub).encode())
            h.update(b"\0")
        return h.hexdigest()
    return ""


def _git_head(repo_root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            check=False,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return ""


def _seed_from_name(name: str) -> str:
    m = SEED_RE.search(name)
    return m.group(1) if m else ""


def _make_run_id(experiment_id: str, seed: str, output_checksum: str) -> str:
    return f"{experiment_id}::{seed or 'noseed'}::{(output_checksum or 'noout')[:12]}"




def _scan_compat_reranker(git_commit: str, today: str) -> list[dict[str, str]]:
    """One row per ``saved/catboost_compat_*/`` (Sprint 2 reranker)."""
    rows: list[dict[str, str]] = []
    if not SAVED_DIR.exists():
        return rows
    for run_dir in sorted(SAVED_DIR.glob("catboost_compat_*")):
        if not run_dir.is_dir():
            continue
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            logger.warning("skip %s (no metrics.json)", run_dir.name)
            continue
        with metrics_path.open() as fh:
            metrics = json.load(fh)
        seed = str(metrics.get("seed") or _seed_from_name(run_dir.name))
        n_users = str(metrics.get("n_eval_users") or "")
        config_path = str(metrics_path.relative_to(REPO_ROOT))
        output_path = str(run_dir.relative_to(REPO_ROOT))
        output_checksum = _sha256_path(run_dir)
        notes = (
            f"legacy_backfill={today};"
            f"variant={metrics.get('variant', '')};"
            f"preset={metrics.get('feature_preset', '')}"
        )
        row = {
            "run_id": _make_run_id("compat_reranker", seed, output_checksum),
            "experiment_id": "compat_reranker",
            "git_commit": git_commit,
            "command": "",
            "config_path": config_path,
            "seed": seed,
            "data_split_checksum": "",
            "input_artifact_checksum": "",
            "output_path": output_path,
            "output_checksum": output_checksum,
            "start_time": "",
            "end_time": "",
            "host": "",
            "device": "",
            "n_users": n_users,
            "manifest_status": LEGACY_AMENDED,
            "notes": notes,
        }
        rows.append(row)
    return rows


def _scan_compat_tables(git_commit: str, today: str) -> list[dict[str, str]]:
    """One row per ``compat_u{du}_i{di}.npz`` under"""
    rows: list[dict[str, str]] = []
    if not COMPAT_DIR.exists():
        return rows
    for run_dir in sorted(COMPAT_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        metadata_path = run_dir / "metadata.json"
        metadata: dict = {}
        if metadata_path.exists():
            with metadata_path.open() as fh:
                metadata = json.load(fh)
        seed = str(metadata.get("seed") or _seed_from_name(run_dir.name))
        config_path = (
            str(metadata_path.relative_to(REPO_ROOT)) if metadata_path.exists() else ""
        )
        for npz_path in sorted(run_dir.glob("compat_u*_i*.npz")):
            output_path = str(npz_path.relative_to(REPO_ROOT))
            output_checksum = _sha256_file(npz_path)
            notes = f"legacy_backfill={today};alpha={metadata.get('alpha', '')}"
            row = {
                "run_id": _make_run_id("compat_tables", seed, output_checksum),
                "experiment_id": "compat_tables",
                "git_commit": git_commit,
                "command": "",
                "config_path": config_path,
                "seed": seed,
                "data_split_checksum": "",
                "input_artifact_checksum": "",
                "output_path": output_path,
                "output_checksum": output_checksum,
                "start_time": "",
                "end_time": "",
                "host": "",
                "device": "",
                "n_users": "",
                "manifest_status": LEGACY_AMENDED,
                "notes": notes,
            }
            rows.append(row)
    return rows


def _scan_item_codes(git_commit: str, today: str) -> list[dict[str, str]]:
    """One row per ``artifacts/item_codes/hsk_content_*_seed*/``."""
    rows: list[dict[str, str]] = []
    if not ITEM_CODES_DIR.exists():
        return rows
    for run_dir in sorted(ITEM_CODES_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        ext_path = run_dir / "extraction.json"
        meta: dict = {}
        if ext_path.exists():
            with ext_path.open() as fh:
                meta = json.load(fh)
        seed = str(meta.get("seed") or _seed_from_name(run_dir.name))
        config_path = (
            str(ext_path.relative_to(REPO_ROOT)) if ext_path.exists() else ""
        )
        output_path = str(run_dir.relative_to(REPO_ROOT))
        output_checksum = _sha256_path(run_dir)
        notes = (
            f"legacy_backfill={today};tokenizer={meta.get('tokenizer', '')};"
            f"branching={meta.get('branching_tag', '')}"
        )
        row = {
            "run_id": _make_run_id("item_codes", seed, output_checksum),
            "experiment_id": "item_codes",
            "git_commit": git_commit,
            "command": "",
            "config_path": config_path,
            "seed": seed,
            "data_split_checksum": "",
            "input_artifact_checksum": "",
            "output_path": output_path,
            "output_checksum": output_checksum,
            "start_time": "",
            "end_time": "",
            "host": "",
            "device": "",
            "n_users": "",
            "manifest_status": LEGACY_AMENDED,
            "notes": notes,
        }
        rows.append(row)
    return rows




CSV_UPGRADES: dict[str, dict[str, str]] = {
    "results/compatibility_diagnostics.csv": {
        "experiment_id": "compat_diagnostics",
        "seed": "",
    },
    "results/compatibility_diagnostics_seed43.csv": {
        "experiment_id": "compat_diagnostics",
        "seed": "43",
    },
    "results/compatibility_diagnostics_seed44.csv": {
        "experiment_id": "compat_diagnostics",
        "seed": "44",
    },
    "results/semantic_compat_reranker.csv": {
        "experiment_id": "compat_reranker_aggregate",
        "seed": "",
    },
    "results/stats_semantic_compat_reranker.csv": {
        "experiment_id": "compat_reranker_stats",
        "seed": "",
    },
    "results/sprint2_feature_importance.csv": {
        "experiment_id": "compat_reranker_feature_importance",
        "seed": "",
    },
}


def _maybe_upgrade(row: dict[str, str], git_commit: str, today: str) -> dict[str, str] | None:
    """If ``row`` matches a known Sprint 1/2 CSV and is ``legacy_unknown``,"""
    output = row.get("output_path", "")
    if output not in CSV_UPGRADES:
        return None
    if row.get("manifest_status") in {"full", "partial_runtime", LEGACY_AMENDED}:
        return None
    upgrade = CSV_UPGRADES[output]
    new_row = dict(row)
    new_row["experiment_id"] = upgrade["experiment_id"]
    if upgrade["seed"]:
        new_row["seed"] = upgrade["seed"]
    if not new_row.get("git_commit"):
        new_row["git_commit"] = git_commit
    new_row["manifest_status"] = LEGACY_AMENDED
    note = f"legacy_backfill={today}"
    new_row["notes"] = (
        f"{new_row['notes']}; {note}" if new_row.get("notes") else note
    )
    new_row["run_id"] = _make_run_id(
        new_row["experiment_id"], new_row.get("seed", ""), new_row.get("output_checksum", "")
    )
    return new_row




def _read_existing(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="") as fh:
        return list(csv.DictReader(fh))


def _backfill(today: str) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Compute (existing_kept, upgraded_rows, new_rows)."""
    git_commit = _git_head()
    existing = _read_existing(MANIFEST_PATH)
    new_rows = (
        _scan_compat_reranker(git_commit, today)
        + _scan_compat_tables(git_commit, today)
        + _scan_item_codes(git_commit, today)
    )
    new_outputs = {row["output_path"] for row in new_rows}

    existing_kept: list[dict[str, str]] = []
    upgraded: list[dict[str, str]] = []
    for row in existing:
        if row.get("output_path") in new_outputs:
            continue
        upgrade = _maybe_upgrade(row, git_commit, today)
        if upgrade is not None:
            upgraded.append(upgrade)
        else:
            existing_kept.append(row)
    return existing_kept, upgraded, new_rows


def _write(rows: list[dict[str, str]]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SCHEMA))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SCHEMA})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Dry-run: print the diff and exit without writing.",
    )
    args = parser.parse_args(argv)

    today = _dt.date.today().isoformat()
    existing_kept, upgraded, new_rows = _backfill(today)
    total = existing_kept + upgraded + new_rows

    print(
        f"Backfill summary "
        f"(date={today}, git_commit={_git_head()[:8] or 'unknown'}):"
    )
    print(f"  preserved existing rows : {len(existing_kept)}")
    print(f"  upgraded legacy_unknown : {len(upgraded)}")
    print(f"  new partial_legacy rows : {len(new_rows)}")
    print(f"  total after amend       : {len(total)}")

    if args.check:
        if upgraded:
            print("\nWould upgrade:")
            for r in upgraded:
                print(f"  {r['output_path']}  → {r['experiment_id']} seed={r['seed']}")
        if new_rows:
            print(f"\nWould add {len(new_rows)} new rows (top 10):")
            for r in new_rows[:10]:
                print(f"  {r['output_path']}  → {r['experiment_id']} seed={r['seed']}")
            if len(new_rows) > 10:
                print(f"  ... and {len(new_rows) - 10} more")
        return 0

    _write(total)
    print(f"\nWrote {len(total)} rows → {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
