from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_backfill():
    spec = importlib.util.spec_from_file_location(
        "backfill_under_test",
        REPO_ROOT / "scripts" / "backfill_sprint12_manifest.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_tree(tmp_path: Path) -> dict[str, Path]:
    """Mock a minimal repo subtree the backfill scanners traverse."""
    saved = tmp_path / "saved"
    compat = tmp_path / "artifacts" / "compatibility"
    item_codes = tmp_path / "artifacts" / "item_codes"
    results = tmp_path / "results"
    saved.mkdir(parents=True)
    compat.mkdir(parents=True)
    item_codes.mkdir(parents=True)
    results.mkdir(parents=True)

    for variant in ("compat_real", "compat_permuted_user"):
        run = saved / f"catboost_compat_compat_strong_{variant}_seed42"
        run.mkdir()
        (run / "metrics.json").write_text(
            json.dumps(
                {
                    "run_name": run.name,
                    "experiment": "sprint2_compat_reranker",
                    "feature_preset": "compat_strong",
                    "variant": variant,
                    "seed": 42,
                    "n_eval_users": 1500,
                    "metrics": {"recall": {"10": 0.1}},
                }
            )
        )
        (run / "model.cbm").write_bytes(b"\x00\x01")

    cdir = compat / "hsk_user_x_hsk_item_seed42"
    cdir.mkdir()
    (cdir / "metadata.json").write_text(
        json.dumps({"seed": 42, "alpha": 1.0, "depths": [1, 2]})
    )
    np.savez_compressed(cdir / "compat_u1_i1.npz", x=np.zeros(1))
    np.savez_compressed(cdir / "compat_u2_i2.npz", x=np.zeros(1))

    idir = item_codes / "hsk_content_B16-8-8_m5_seed42"
    idir.mkdir()
    (idir / "extraction.json").write_text(
        json.dumps(
            {
                "kind": "item_codes",
                "tokenizer": "hskmeans",
                "seed": 42,
                "branching_tag": "16-8-8",
            }
        )
    )
    (idir / "item_codes.npy").write_bytes(b"\x00\x01")

    return {
        "tmp_path": tmp_path,
        "saved": saved,
        "compat": compat,
        "item_codes": item_codes,
        "results": results,
    }


def _patch_paths(monkeypatch: pytest.MonkeyPatch, mod, tmp_path: Path) -> None:
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(mod, "SAVED_DIR", tmp_path / "saved")
    monkeypatch.setattr(mod, "COMPAT_DIR", tmp_path / "artifacts" / "compatibility")
    monkeypatch.setattr(mod, "ITEM_CODES_DIR", tmp_path / "artifacts" / "item_codes")
    monkeypatch.setattr(mod, "MANIFEST_PATH", tmp_path / "results" / "run_manifest.csv")


def test_scan_compat_reranker_recovers_seed_and_variant(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _make_tree(tmp_path)
    _patch_paths(monkeypatch, mod, tmp_path)
    rows = mod._scan_compat_reranker(git_commit="deadbeef", today="2026-05-05")
    assert len(rows) == 2
    seeds = {r["seed"] for r in rows}
    assert seeds == {"42"}
    statuses = {r["manifest_status"] for r in rows}
    assert statuses == {"partial_legacy_amended"}
    variants = {r["notes"].split("variant=")[1].split(";")[0] for r in rows}
    assert variants == {"compat_real", "compat_permuted_user"}
    for r in rows:
        assert r["experiment_id"] == "compat_reranker"
        assert r["git_commit"] == "deadbeef"
        assert r["n_users"] == "1500"
        assert r["output_checksum"], "checksum must be non-empty"


def test_scan_compat_tables_one_row_per_npz(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _make_tree(tmp_path)
    _patch_paths(monkeypatch, mod, tmp_path)
    rows = mod._scan_compat_tables(git_commit="deadbeef", today="2026-05-05")
    assert len(rows) == 2
    paths = {r["output_path"] for r in rows}
    assert any("compat_u1_i1.npz" in p for p in paths)
    assert any("compat_u2_i2.npz" in p for p in paths)
    for r in rows:
        assert r["experiment_id"] == "compat_tables"
        assert r["seed"] == "42"
        assert r["manifest_status"] == "partial_legacy_amended"


def test_scan_item_codes_recovers_tokenizer(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _make_tree(tmp_path)
    _patch_paths(monkeypatch, mod, tmp_path)
    rows = mod._scan_item_codes(git_commit="deadbeef", today="2026-05-05")
    assert len(rows) == 1
    r = rows[0]
    assert r["experiment_id"] == "item_codes"
    assert r["seed"] == "42"
    assert "tokenizer=hskmeans" in r["notes"]
    assert "branching=16-8-8" in r["notes"]


def test_maybe_upgrade_converts_legacy_unknown_to_amended(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _patch_paths(monkeypatch, mod, tmp_path)
    legacy = {
        "run_id": "compatibility_diagnostics::abc",
        "experiment_id": "compatibility_diagnostics",
        "manifest_status": "legacy_unknown",
        "output_path": "results/compatibility_diagnostics_seed43.csv",
        "output_checksum": "abc123",
        "seed": "",
        "git_commit": "",
        "command": "",
        "config_path": "",
        "data_split_checksum": "",
        "input_artifact_checksum": "",
        "start_time": "",
        "end_time": "",
        "host": "",
        "device": "",
        "n_users": "",
        "notes": "",
    }
    upgraded = mod._maybe_upgrade(legacy, git_commit="newcommit", today="2026-05-05")
    assert upgraded is not None
    assert upgraded["manifest_status"] == "partial_legacy_amended"
    assert upgraded["experiment_id"] == "compat_diagnostics"
    assert upgraded["seed"] == "43"
    assert upgraded["git_commit"] == "newcommit"
    assert "legacy_backfill=2026-05-05" in upgraded["notes"]


def test_maybe_upgrade_does_not_touch_runtime_rows(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _patch_paths(monkeypatch, mod, tmp_path)
    runtime = {
        "manifest_status": "full",
        "output_path": "results/compatibility_diagnostics.csv",
        "experiment_id": "compat_diagnostics",
        "seed": "42",
    }
    assert mod._maybe_upgrade(runtime, git_commit="x", today="t") is None


def test_maybe_upgrade_skips_unknown_csvs(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    _patch_paths(monkeypatch, mod, tmp_path)
    legacy = {
        "manifest_status": "legacy_unknown",
        "output_path": "results/some_other_unrelated.csv",
        "experiment_id": "unrelated",
    }
    assert mod._maybe_upgrade(legacy, git_commit="x", today="t") is None


def test_backfill_e2e_preserves_runtime_and_amends_legacy(tmp_path: Path, monkeypatch):
    mod = _load_backfill()
    tree = _make_tree(tmp_path)
    _patch_paths(monkeypatch, mod, tmp_path)

    manifest = tree["results"] / "run_manifest.csv"
    rows_pre = [
        {
            "run_id": "runtime::xyz",
            "experiment_id": "demo",
            "git_commit": "abc",
            "command": "uv run x",
            "config_path": "",
            "seed": "42",
            "data_split_checksum": "",
            "input_artifact_checksum": "",
            "output_path": "results/demo.csv",
            "output_checksum": "xyz",
            "start_time": "2026-01-01T00:00:00+00:00",
            "end_time": "2026-01-01T00:01:00+00:00",
            "host": "h",
            "device": "cpu",
            "n_users": "10",
            "manifest_status": "full",
            "notes": "",
        },
        {
            "run_id": "compatibility_diagnostics::abc",
            "experiment_id": "compatibility_diagnostics_seed43",
            "git_commit": "",
            "command": "",
            "config_path": "",
            "seed": "43",
            "data_split_checksum": "",
            "input_artifact_checksum": "",
            "output_path": "results/compatibility_diagnostics_seed43.csv",
            "output_checksum": "abc",
            "start_time": "",
            "end_time": "",
            "host": "",
            "device": "",
            "n_users": "",
            "manifest_status": "legacy_unknown",
            "notes": "",
        },
    ]
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(mod.SCHEMA))
        writer.writeheader()
        for r in rows_pre:
            writer.writerow({k: r.get(k, "") for k in mod.SCHEMA})

    existing_kept, upgraded, new_rows = mod._backfill(today="2026-05-05")

    assert any(r["run_id"] == "runtime::xyz" for r in existing_kept)
    assert len(upgraded) == 1
    assert upgraded[0]["manifest_status"] == "partial_legacy_amended"
    assert upgraded[0]["experiment_id"] == "compat_diagnostics"
    assert len(new_rows) == 5
    statuses = {r["manifest_status"] for r in new_rows}
    assert statuses == {"partial_legacy_amended"}


def test_backfill_check_mode_does_not_write(tmp_path: Path, monkeypatch, capsys):
    mod = _load_backfill()
    _make_tree(tmp_path)
    _patch_paths(monkeypatch, mod, tmp_path)
    manifest = tmp_path / "results" / "run_manifest.csv"
    assert not manifest.exists()
    rc = mod.main(["--check"])
    assert rc == 0
    assert not manifest.exists(), "--check must not write the manifest"
    out = capsys.readouterr().out
    assert "Backfill summary" in out
    assert "Would add" in out
