from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.utils import manifest as manifest_mod
from src.utils.manifest import RunHandle, manifest_path, record_run


@pytest.fixture
def tmp_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "results" / "run_manifest.csv"
    monkeypatch.setenv("RUN_MANIFEST_PATH", str(path))
    return path


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="") as fh:
        return list(csv.DictReader(fh))


def test_record_run_appends_subsequent_rows_without_overwrite(tmp_manifest: Path) -> None:
    with record_run(experiment_id="appender", seed=1):
        pass
    with record_run(experiment_id="appender", seed=2):
        pass

    rows = _read_rows(tmp_manifest)
    assert len(rows) == 2
    seeds = {r["seed"] for r in rows}
    assert seeds == {"1", "2"}


def test_record_run_with_multiple_outputs_writes_one_row_per_output(
    tmp_manifest: Path, tmp_path: Path
) -> None:
    o1 = tmp_path / "a.csv"
    o2 = tmp_path / "b.csv"
    o1.write_text("x\n1\n")
    o2.write_text("x\n2\n")

    with record_run(
        experiment_id="multi_out",
        seed=42,
        output_paths=[o1, o2],
    ):
        pass

    rows = _read_rows(tmp_manifest)
    assert len(rows) == 2
    paths = {r["output_path"] for r in rows}
    assert paths == {str(o1), str(o2)}
    csums = {r["output_checksum"] for r in rows}
    assert len(csums) == 2 and "" not in csums


def test_record_run_input_artifact_checksum_is_stable_across_calls(
    tmp_manifest: Path, tmp_path: Path
) -> None:
    art_dir = tmp_path / "artifacts" / "demo"
    art_dir.mkdir(parents=True)
    (art_dir / "a.npy").write_bytes(b"\x00\x01\x02")
    (art_dir / "b.npy").write_bytes(b"\x03\x04\x05")

    with record_run(experiment_id="hash_stable", seed=42, input_artifacts=[art_dir]):
        pass
    with record_run(experiment_id="hash_stable", seed=43, input_artifacts=[art_dir]):
        pass

    rows = _read_rows(tmp_manifest)
    assert len(rows) == 2
    csums = {r["input_artifact_checksum"] for r in rows}
    assert len(csums) == 1 and "" not in csums


def test_record_run_concurrent_threads_produce_two_rows(tmp_manifest: Path) -> None:
    def _do(i: int) -> None:
        with record_run(experiment_id="concurrent", seed=i):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_do, [10, 11]))

    rows = _read_rows(tmp_manifest)
    assert len(rows) == 2
    assert {r["seed"] for r in rows} == {"10", "11"}
    with tmp_manifest.open("r", newline="") as fh:
        header_count = sum(1 for line in fh if line.startswith("run_id,"))
    assert header_count == 1


def test_partial_runtime_status_when_seed_missing(tmp_manifest: Path) -> None:
    with record_run(experiment_id="seedless"):
        pass
    rows = _read_rows(tmp_manifest)
    assert rows[0]["manifest_status"] == "partial_runtime"
    assert rows[0]["seed"] == ""


def test_manifest_path_honours_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "custom.csv"
    monkeypatch.setenv("RUN_MANIFEST_PATH", str(p))
    assert manifest_path() == p
    monkeypatch.delenv("RUN_MANIFEST_PATH", raising=False)
    assert manifest_path() == manifest_mod.REPO_ROOT / "results" / "run_manifest.csv"


def test_run_handle_add_note_concatenates_with_separator() -> None:
    handle = RunHandle(
        experiment_id="x",
        config_path="",
        seed="42",
        output_paths=[],
        input_artifacts=[],
        data_split_checksum="",
        start_time="",
        git_commit="",
        command="",
        host="",
        device="",
    )
    handle.add_note("first")
    handle.add_note("second")
    handle.add_note("")
    assert handle.notes == "first; second"
