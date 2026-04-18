from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from .io import load_metrics

logger = logging.getLogger(__name__)

_SEED_RE = re.compile(r"_seed(\d+)$")


def _flatten_metrics(nested: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in nested.items():
        path = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_metrics(value, path))
        elif isinstance(value, (int, float)):
            flat[path] = float(value)
    return flat


def collect_runs(run_dirs: Iterable[Path]) -> pd.DataFrame:
    rows = []
    for run_dir in run_dirs:
        metrics_path = Path(run_dir) / "metrics.json"
        if not metrics_path.exists():
            continue
        data = load_metrics(metrics_path)
        row = {"run": Path(run_dir).name}
        row.update(_flatten_metrics(data))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_seeds(
    run_dirs: Iterable[Path],
    model_name: str,
) -> pd.DataFrame:
    """Aggregate per-seed run metrics into one row with mean/std/per-seed columns."""
    df = collect_runs(run_dirs)
    if df.empty:
        return df
    metric_cols = [c for c in df.columns if c != "run"]

    seed_by_idx: dict[int, int] = {}
    unmatched: list[str] = []
    for i, run_name in enumerate(df["run"].tolist()):
        match = _SEED_RE.search(str(run_name))
        if match is None:
            unmatched.append(str(run_name))
        else:
            seed_by_idx[i] = int(match.group(1))
    if unmatched:
        logger.warning(
            "aggregate_seeds(%s): %d run(s) without _seedN suffix — "
            "per-seed columns will be omitted (mean/std still computed). "
            "Examples: %s",
            model_name, len(unmatched), unmatched[:3],
        )
    seeds_sorted = sorted(set(seed_by_idx.values()))

    summary: dict[str, Any] = {"model": model_name, "n_runs": len(df)}
    for col in metric_cols:
        summary[f"{col}_mean"] = float(df[col].mean())
        std_val = df[col].std(ddof=1)
        summary[f"{col}_std"] = 0.0 if pd.isna(std_val) else float(std_val)
        for seed in seeds_sorted:
            idxs = [i for i, s in seed_by_idx.items() if s == seed]
            if len(idxs) == 1:
                summary[f"{col}_seed{seed}"] = float(df[col].iloc[idxs[0]])
            else:
                summary[f"{col}_seed{seed}"] = float(df[col].iloc[idxs].mean())
    return pd.DataFrame([summary])


def write_results_csv(
    path: str | Path,
    frames: Iterable[pd.DataFrame],
) -> None:
    frames_list = [f for f in frames if not f.empty]
    if not frames_list:
        raise ValueError("No non-empty frames to write")
    merged = pd.concat(frames_list, ignore_index=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
