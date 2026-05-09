"""Append efficiency-frontier runs to ``results/run_manifest.csv``."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402

DEFAULT_SUBDIR = "efficiency_frontier"
MANIFEST = RESULTS_DIR / "run_manifest.csv"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return ""


def _checksum_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument(
        "--subdir",
        type=str,
        default=DEFAULT_SUBDIR,
        help=(
            "saved/<subdir>/seed{seed} source for manifest entries. Default: "
            "'efficiency_frontier'. Use 'efficiency_frontier_seenfix' for the "
            "post-2026-05-09 exclude_seen-bug-fix recompute."
        ),
    )
    ap.add_argument(
        "--experiment-id",
        type=str,
        default="sprint3_efficiency_frontier",
        help="experiment_id field in manifest. Override for seenfix recompute.",
    )
    ap.add_argument(
        "--notes-suffix",
        type=str,
        default="",
        help="Optional suffix appended to the notes field (e.g. seen-fix recompute).",
    )
    args = ap.parse_args()

    root = SAVED_DIR / args.subdir
    git_commit = _git_commit()
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        seed_dir = root / f"seed{seed}"
        cfg_path = seed_dir / "config.json"
        summary = seed_dir / "summary.csv"
        if not cfg_path.exists() or not summary.exists():
            print(f"[skip] seed={seed}: incomplete run at {seed_dir}")
            continue
        cfg = json.load(open(cfg_path))
        run_id = f"{args.subdir}::seed{seed}"
        rows.append({
            "run_id": run_id,
            "experiment_id": args.experiment_id,
            "git_commit": git_commit,
            "command": (
                f"uv run python scripts/run_efficiency_frontier.py "
                f"--seed {seed} "
                f"--M-list {' '.join(map(str, cfg.get('M_list', [])))} "
                f"--variants {' '.join(cfg.get('variants', []))} "
                f"--top-k {cfg.get('top_k', 10)} "
                f"--out-subdir {args.subdir}"
            ),
            "config_path": str(cfg_path.relative_to(REPO_ROOT)),
            "seed": seed,
            "data_split_checksum": cfg.get("split_set", "full"),
            "input_artifact_checksum": (
                f"hsk_run={cfg.get('hsk_run', '')};"
                f"item_codes_run={cfg.get('item_codes_run', '')};"
                f"compat_run={cfg.get('compat_run', '')};"
                f"sasrec_id_run={cfg.get('sasrec_id_run', '')}"
            ),
            "output_path": str(summary.relative_to(REPO_ROOT)),
            "output_checksum": _checksum_file(summary),
            "start_time": "",
            "end_time": "",
            "host": "",
            "device": "cpu",
            "n_users": "",
            "manifest_status": "active",
            "notes": (
                f"Sprint 3 efficiency frontier (compat candidate generation). "
                f"Generators: global_pop, hsk_prefix3_distinct_real, continuous_knn, "
                f"compat_prefix_pop_{{real,permuted_user,permuted_item,random_hash_item,random_hash_user,real_noloo,real_keep_seen}}. "
                f"Pre-registration: configs/preregistration/sprint3.yaml v1.0.0."
                + (f" {args.notes_suffix}" if args.notes_suffix else "")
            ),
        })

    if not rows:
        print("nothing to append")
        return

    new_df = pl.DataFrame(rows)
    if MANIFEST.exists():
        existing = pl.read_csv(MANIFEST, infer_schema_length=10_000)
        run_ids = set(r["run_id"] for r in rows)
        existing = existing.filter(~pl.col("run_id").is_in(list(run_ids)))
        merged = pl.concat([existing, new_df], how="diagonal_relaxed")
    else:
        merged = new_df

    merged.write_csv(MANIFEST)
    print(f"wrote {MANIFEST} ({merged.shape}); appended {len(rows)} rows")


if __name__ == "__main__":
    main()
