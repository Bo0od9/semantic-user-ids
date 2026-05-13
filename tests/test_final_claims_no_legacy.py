from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_NAMES = [
    "stats_sasrec_compat_reranker_legacy_first_available.csv",
    "compat_candidate_generation_stats.csv",
    "stats_segment_semantic_methods.csv",
    "compat_candidate_generation.csv",
    "compat_candidate_generation_full.csv",
    "compat_candidate_generation_seenfix.csv",
]

LEGACY_MARKERS = (
    "legacy",
    "historical",
    "archive",
    "superseded",
    "not for thesis",
    "first-available",
    "first_available",
    "mixed-policy",
    "mixed policy",
    "deprecated",
)

ACTIVE_DOCS = [
    "docs/final_experiment_summary.md",
    "docs/final_validation_report.md",
    "docs/final_eval_protocols.md",
    "docs/final_claims_for_thesis.md",
    "docs/segment_tail_diversity_findings_final.md",
    "docs/flat_pq_hierarchy_findings_final.md",
    "docs/sprint3_findings_final.md",
    "docs/sasrec_compat_reranker_findings.md",
    "docs/code_budget_protocol.md",
    "docs/statistical_testing_protocol.md",
]


def _has_marker_in_context(lines: list[str], idx: int, lookback: int = 6) -> bool:
    """Check if a legacy marker is present on the current line, in the previous"""
    start = max(0, idx - lookback)
    window = "\n".join(lines[start : idx + 1]).lower()
    if any(marker in window for marker in LEGACY_MARKERS):
        return True
    for j in range(idx, -1, -1):
        stripped = lines[j].lstrip()
        if stripped.startswith("#"):
            if any(marker in stripped.lower() for marker in LEGACY_MARKERS):
                return True
            break
    return False


def _scan(doc_path: Path) -> list[tuple[int, str, str]]:
    """Return (line_no, forbidden_name, line_text) for un-marked legacy mentions."""
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    violations: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        for name in FORBIDDEN_NAMES:
            if name in line:
                if not _has_marker_in_context(lines, i):
                    violations.append((i + 1, name, line.strip()))
    return violations


@pytest.mark.parametrize("rel_path", ACTIVE_DOCS)
def test_no_unmarked_legacy_in_active_doc(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    if not path.exists():
        pytest.skip(f"{rel_path} not present in this checkout")
    violations = _scan(path)
    assert not violations, (
        f"{rel_path} cites legacy filenames without a legacy marker:\n"
        + "\n".join(f"  L{i}: {name!r} in {line!r}" for i, name, line in violations)
    )
