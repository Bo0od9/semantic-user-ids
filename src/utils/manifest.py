"""Append a run manifest row to ``results/run_manifest.csv``."""

from __future__ import annotations

import csv
import datetime as _dt
import fcntl
import hashlib
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA: tuple[str, ...] = (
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

REQUIRED_FOR_FULL: tuple[str, ...] = (
    "git_commit",
    "command",
    "seed",
    "start_time",
    "end_time",
    "host",
)


def manifest_path() -> Path:
    """Resolve manifest path; honours ``RUN_MANIFEST_PATH`` env override."""
    env = os.environ.get("RUN_MANIFEST_PATH")
    if env:
        return Path(env)
    return REPO_ROOT / "results" / "run_manifest.csv"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return ""


def _detect_device() -> str:
    try:
        import torch
    except ImportError:
        return ""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def _aggregate_checksum(paths: Sequence[Path]) -> str:
    if not paths:
        return ""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p).encode())
        h.update(b"\0")
        h.update(_sha256_path(p).encode())
        h.update(b"\0")
    return h.hexdigest()


def _utcnow_isoformat() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _classify_status(row: dict[str, str]) -> str:
    return "full" if all(row.get(k) for k in REQUIRED_FOR_FULL) else "partial_runtime"


def _make_run_id(row: dict[str, str]) -> str:
    seed = row.get("seed") or "noseed"
    commit = (row.get("git_commit") or "nocommit")[:8]
    ts = (row.get("start_time") or "").replace(":", "").replace("-", "").replace("+", "")[:15]
    suffix = (row.get("output_checksum") or "noout")[:8]
    return f"{row['experiment_id']}::{seed}::{commit}::{ts}::{suffix}"


def _append_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path = manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            fh.seek(0, os.SEEK_END)
            need_header = fh.tell() == 0
            writer = csv.DictWriter(fh, fieldnames=list(SCHEMA))
            if need_header:
                writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in SCHEMA})
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@dataclass
class RunHandle:
    """Mutable handle for an active record_run session."""

    experiment_id: str
    config_path: str
    seed: str
    output_paths: list[Path]
    input_artifacts: list[Path]
    data_split_checksum: str
    start_time: str
    git_commit: str
    command: str
    host: str
    device: str
    n_users: str = ""
    notes: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    def add_note(self, text: str) -> None:
        if not text:
            return
        self.notes = f"{self.notes}; {text}" if self.notes else text

    def set_n_users(self, n: int) -> None:
        self.n_users = str(int(n))

    def add_output(self, path: str | Path) -> None:
        self.output_paths.append(Path(path))


@contextmanager
def record_run(
    experiment_id: str,
    *,
    config_path: str = "",
    seed: int | str | None = None,
    output_paths: Sequence[str | Path] | None = None,
    input_artifacts: Sequence[str | Path] | None = None,
    data_split_checksum: str = "",
    notes: str = "",
) -> Iterator[RunHandle]:
    handle = RunHandle(
        experiment_id=experiment_id,
        config_path=config_path,
        seed="" if seed is None else str(seed),
        output_paths=[Path(p) for p in (output_paths or [])],
        input_artifacts=[Path(p) for p in (input_artifacts or [])],
        data_split_checksum=data_split_checksum,
        start_time=_utcnow_isoformat(),
        git_commit=_git_commit(),
        command=" ".join(sys.argv),
        host=socket.gethostname(),
        device=_detect_device(),
        notes=notes,
    )
    failed: BaseException | None = None
    try:
        yield handle
    except BaseException as exc:
        failed = exc
        raise
    finally:
        end_time = _utcnow_isoformat()
        if failed is not None:
            handle.add_note(f"failed: {type(failed).__name__}: {failed}")
        input_checksum = _aggregate_checksum(handle.input_artifacts)
        rows: list[dict[str, str]] = []
        targets: list[Path | None] = (
            [None] if not handle.output_paths else list(handle.output_paths)
        )
        for out in targets:
            out_path_str = "" if out is None else str(out)
            out_checksum = _sha256_path(out) if out is not None and Path(out).exists() else ""
            row: dict[str, str] = {
                "experiment_id": handle.experiment_id,
                "git_commit": handle.git_commit,
                "command": handle.command,
                "config_path": handle.config_path,
                "seed": handle.seed,
                "data_split_checksum": handle.data_split_checksum,
                "input_artifact_checksum": input_checksum,
                "output_path": out_path_str,
                "output_checksum": out_checksum,
                "start_time": handle.start_time,
                "end_time": end_time,
                "host": handle.host,
                "device": handle.device,
                "n_users": handle.n_users,
                "notes": handle.notes,
            }
            row["manifest_status"] = _classify_status(row)
            row["run_id"] = _make_run_id(row)
            rows.append(row)
        _append_rows(rows)
