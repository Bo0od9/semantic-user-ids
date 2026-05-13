from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from src.utils.aggregator import aggregate_seeds


def _write_run(run_dir: Path, metrics: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f)


def test_aggregate_seeds_adds_per_seed_columns(tmp_path: Path) -> None:
    runs = []
    seed_values = {42: 0.10, 43: 0.20, 44: 0.30}
    for seed, value in seed_values.items():
        run_dir = tmp_path / f"dummy_seed{seed}"
        _write_run(run_dir, {"test": {"ndcg": {"10": value}}})
        runs.append(run_dir)

    out = aggregate_seeds(runs, model_name="dummy")
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 1
    row = out.iloc[0]

    expected_mean = sum(seed_values.values()) / 3
    assert row["test/ndcg/10_mean"] == pytest.approx(expected_mean)
    assert row["test/ndcg/10_std"] > 0

    for seed, value in seed_values.items():
        col = f"test/ndcg/10_seed{seed}"
        assert col in out.columns, f"missing per-seed column: {col}"
        assert row[col] == pytest.approx(value), (
            f"{col}: got {row[col]}, expected {value}"
        )


def test_aggregate_seeds_fallback_when_seed_not_in_run_name(
    tmp_path: Path, caplog
) -> None:
    """Unmatched run names → mean/std present, per-seed columns absent."""
    run_dir = tmp_path / "weird_run_name_no_suffix"
    _write_run(run_dir, {"test": {"ndcg": {"10": 0.42}}})

    with caplog.at_level(logging.WARNING, logger="src.utils.aggregator"):
        out = aggregate_seeds([run_dir], model_name="dummy")

    assert len(out) == 1
    row = out.iloc[0]
    assert row["test/ndcg/10_mean"] == 0.42
    assert row["test/ndcg/10_std"] == 0.0
    assert not any(c.startswith("test/ndcg/10_seed") for c in out.columns)
    assert any("without _seedN suffix" in rec.message for rec in caplog.records)


def test_aggregate_seeds_empty_input(tmp_path: Path) -> None:
    """No metrics.json found → empty DataFrame, no crash."""
    out = aggregate_seeds([tmp_path / "missing"], model_name="dummy")
    assert isinstance(out, pd.DataFrame)
    assert out.empty


def test_aggregate_seeds_legacy_column_order_preserved(tmp_path: Path) -> None:
    """``model`` and ``n_runs`` lead; per-metric block is mean, std, seed*."""
    for seed, value in [(42, 0.1), (43, 0.2)]:
        _write_run(tmp_path / f"r_seed{seed}", {"x": value})
    out = aggregate_seeds(
        [tmp_path / "r_seed42", tmp_path / "r_seed43"], model_name="m"
    )
    cols = list(out.columns)
    assert cols[0] == "model"
    assert cols[1] == "n_runs"
    x_cols = [c for c in cols if c.startswith("x")]
    assert x_cols == ["x_mean", "x_std", "x_seed42", "x_seed43"]
