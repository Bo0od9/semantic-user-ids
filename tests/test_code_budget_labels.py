from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _stats_sprint7_path() -> Path:
    return REPO_ROOT / "results" / "stats_sprint7.csv"


def test_stats_sprint7_k4096_rows_carry_not_matched_label() -> None:
    """Rows about K4096 baseline must mark themselves as NOT matched in the"""
    path = _stats_sprint7_path()
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not present in this checkout")
    df = pd.read_csv(path)
    assert "code_budget_type" in df.columns, "code_budget_type column missing"
    mask = df["id"].astype(str).str.contains("H_S7_1") & df["code_budget_type"].astype(str).str.contains("K4096")
    rows = df[mask]
    assert len(rows) > 0, (
        "no K4096 rows found in stats_sprint7.csv for the H_S7_1 family — "
        "metadata wiring may have regressed"
    )
    for _, row in rows.iterrows():
        budget = str(row["code_budget_type"])
        assert "NOT_matched" in budget or "higher_resolution" in budget, (
            f"K4096 row missing NOT_matched/higher_resolution label: {row['id']!r} -> {budget!r}"
        )


FORBIDDEN_PHRASES = [
    r"K4096\s+matched",
    r"K=?\s*4096.*\bmatched\s+budget",
    r"closest.*bit.*K=?\s*4096",
    r"closest.*K=?\s*4096.*bit",
    r"HSK\s+always",
    r"hierarchy\s+always",
]


def _grep_lines(path: Path, patterns: list[re.Pattern[str]]) -> list[tuple[int, str, str]]:
    hits: list[tuple[int, str, str]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        for pat in patterns:
            if pat.search(line):
                hits.append((i, pat.pattern, line.strip()))
    return hits


def test_code_budget_protocol_has_no_overclaiming_phrases() -> None:
    path = REPO_ROOT / "docs" / "code_budget_protocol.md"
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not present in this checkout")
    patterns = [re.compile(p, re.IGNORECASE) for p in FORBIDDEN_PHRASES]
    hits = _grep_lines(path, patterns)
    if not hits:
        return
    negations = ("not ", "not_", "non-matched", "non_matched", " не ", " никогда ", " never ")
    unresolved = [
        h for h in hits if not any(neg in h[2].lower() for neg in negations)
    ]
    assert not unresolved, (
        "code_budget_protocol.md contains overclaiming wording without negation:\n"
        + "\n".join(f"  L{i}: pattern {pat!r} in {line!r}" for i, pat, line in unresolved)
    )
