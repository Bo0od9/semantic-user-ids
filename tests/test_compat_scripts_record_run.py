from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _module_source(rel_script: str) -> str:
    path = REPO_ROOT / rel_script
    return path.read_text()


@pytest.mark.parametrize(
    "rel_script",
    [
        "scripts/build_compatibility_tables.py",
        "scripts/run_compatibility_diagnostics.py",
        "scripts/train_compat_reranker.py",
    ],
)
def test_script_imports_record_run(rel_script: str) -> None:
    src = _module_source(rel_script)
    assert "from src.utils.manifest import record_run" in src, (
        f"{rel_script} does not import record_run; "
        "Sprint 3 manifest coverage requires it"
    )
    assert "record_run(" in src, (
        f"{rel_script} imports record_run but does not call it inside main"
    )


@pytest.mark.parametrize(
    "rel_script,experiment_id",
    [
        ("scripts/build_compatibility_tables.py", "compat_tables"),
        ("scripts/run_compatibility_diagnostics.py", "compat_diagnostics"),
        ("scripts/train_compat_reranker.py", "compat_reranker"),
    ],
)
def test_script_uses_expected_experiment_id(rel_script: str, experiment_id: str) -> None:
    src = _module_source(rel_script)
    assert f'experiment_id="{experiment_id}"' in src, (
        f"{rel_script} record_run call should declare experiment_id={experiment_id!r}; "
        "manifest aggregation depends on this stable id"
    )


@pytest.mark.parametrize(
    "rel_script",
    [
        "scripts/build_compatibility_tables.py",
        "scripts/run_compatibility_diagnostics.py",
        "scripts/train_compat_reranker.py",
    ],
)
def test_script_module_imports_cleanly(rel_script: str) -> None:
    """Importing the module must not crash; all top-level statements parse."""
    spec = importlib.util.spec_from_file_location(
        f"smoke_{Path(rel_script).stem}", REPO_ROOT / rel_script
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)
