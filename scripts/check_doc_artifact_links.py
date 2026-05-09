"""Verify that file paths referenced in docs/*.md actually exist in the repo."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

SKIP_DOCS = {
    "fix_instruction.md",
    "experiment_plan_revised.md",
    "semantic_user_id_next_work_plan.md",
    "ablation_execution_strategy.md",
    "preregistration_sprint1.md",
    "preregistration_sprint3.md",
    "preregistration_sprint4.md",
    "preregistration_sprint5.md",
    "preregistration_sprint6.md",
    "preregistration_sprint7.md",
    "old_plan_gap_closure.md",
    "semantic_ids_progress_review.md",
    "progress.md",
    "experiment_results.md",
    "validation_report.md",
    "validation_run_log_2026-05-04.md",
    "validation_run_log_2026-05-07.md",
    "stage1_4_pooling_choice.md",
    "stage2_retrieval_experiments.md",
    "stage3_findings.md",
    "stage3_joint_findings.md",
    "stage3_positive_signal_plan.md",
    "stage3_unfrozen_findings.md",
    "yambda_benchmark_reuse.md",
}

SUPERSEDED_MARKERS = (
    "superseded by",
    "Superseded by",
    "SUPERSEDED",
)

PREFIXES = (
    "results/",
    "artifacts/",
    "scripts/",
    "saved/",
    "configs/",
    "src/",
    "tests/",
    "reports/",
    "docs/",
    "notebooks/",
)

ARCHIVE_IGNORE_PREFIXES = (
    "saved/",
    "artifacts/",
    "data/processed/",
    "outputs/",
    "multirun/",
    "wandb/",
)

PENDING_ARTEFACT_PATHS: frozenset[str] = frozenset()

PATH_RE = re.compile(
    r"(?<![\w./-])("
    + "|".join(re.escape(p) for p in PREFIXES)
    + r")([A-Za-z0-9_./-]+)"
)


def _looks_like_template(token: str) -> bool:
    return any(c in token for c in "*?{}<>")


def _strip_trailing_punct(token: str) -> str:
    return token.rstrip(".,;:)\"'`")


TEMPLATE_TRAILERS = (
    "_seed", "/seed", "_K", "_D", "_M", "_m", "/sprint",
    "_42", "_43", "_44",
)


def _path_or_glob_exists(raw: str) -> bool:
    """True if ``raw`` exists, or any sibling with the same prefix exists."""
    target = REPO_ROOT / raw
    if target.exists():
        return True
    parent = target.parent
    if not parent.is_dir():
        return False
    prefix = target.name
    if not prefix:
        return False
    for sibling in parent.iterdir():
        if sibling.name.startswith(prefix):
            return True
    return False


def scan_markdown(
    path: Path,
    ignore_prefixes: tuple[str, ...] = (),
) -> list[tuple[int, str]]:
    """Return [(line_no, missing_path), ...] for ``path``."""
    missing: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in PATH_RE.finditer(line):
            raw = _strip_trailing_punct(match.group(0))
            if _looks_like_template(raw):
                continue
            if ignore_prefixes and raw.startswith(ignore_prefixes):
                continue
            if raw in PENDING_ARTEFACT_PATHS:
                continue
            if _path_or_glob_exists(raw):
                continue
            key = (lineno, raw)
            if key in seen:
                continue
            seen.add(key)
            missing.append(key)
    return missing


def _is_superseded(path: Path) -> bool:
    """Detect explicit superseded markers in the first ~10 lines."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            head = [next(fh, "") for _ in range(10)]
    except OSError:
        return False
    blob = "".join(head)
    return any(m in blob for m in SUPERSEDED_MARKERS)


def main() -> int:
    if not DOCS.is_dir():
        print(f"ERROR: docs/ directory not found at {DOCS}", file=sys.stderr)
        return 2
    args = sys.argv[1:]
    archive_mode = ("--aggregate-archive" in args) or ("--archive-mode" in args)
    strict_full = ("--strict-full-workspace" in args) or ("--strict" in args)
    ignore_prefixes: tuple[str, ...] = ARCHIVE_IGNORE_PREFIXES if archive_mode else ()
    strict = strict_full or archive_mode
    all_md = sorted(DOCS.rglob("*.md"))
    skipped_explicit: list[Path] = []
    skipped_superseded: list[Path] = []
    md_files: list[Path] = []
    for p in all_md:
        rel_parts = p.relative_to(DOCS).parts
        if rel_parts and rel_parts[0] in {"instructions", "archive", "papers"}:
            skipped_explicit.append(p)
            continue
        if p.name in SKIP_DOCS:
            skipped_explicit.append(p)
        elif _is_superseded(p):
            skipped_superseded.append(p)
        else:
            md_files.append(p)
    total_missing = 0
    file_missing_count = 0
    for md in md_files:
        miss = scan_markdown(md, ignore_prefixes=ignore_prefixes)
        if miss:
            file_missing_count += 1
            total_missing += len(miss)
            rel = md.relative_to(REPO_ROOT)
            print(f"\n{rel} ({len(miss)} missing):")
            for lineno, raw in miss:
                print(f"  line {lineno}: {raw}")
    print(
        f"\nSummary: scanned {len(md_files)} files"
        f" (skipped {len(skipped_explicit)} explicit, {len(skipped_superseded)} superseded);"
        f" {file_missing_count} files have missing paths; {total_missing} missing total."
    )
    if archive_mode:
        print(f"  (aggregate-archive mode: ignored prefixes={ARCHIVE_IGNORE_PREFIXES})")
    if total_missing == 0:
        return 0
    return 1 if strict else 0


if __name__ == "__main__":
    sys.exit(main())
