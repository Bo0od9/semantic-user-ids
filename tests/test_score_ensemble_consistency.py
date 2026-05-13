from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SUPERSEDED_DOCS = [
    "docs/positive_score_ensemble.md",
    "docs/positive_collaborative_semantic_ids.md",
]

HEAD_LINES = 12

MARKER_TOKENS = ("SUPERSEDED", "HISTORICAL", "DEPRECATED")


@pytest.mark.parametrize("rel_path", SUPERSEDED_DOCS)
def test_doc_has_superseded_marker(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    if not path.exists():
        pytest.skip(f"{rel_path} not present in this checkout")
    head = path.read_text(encoding="utf-8").splitlines()[:HEAD_LINES]
    blob = "\n".join(head)
    assert any(tok in blob for tok in MARKER_TOKENS), (
        f"{rel_path} is missing a SUPERSEDED/HISTORICAL/DEPRECATED marker in "
        f"the first {HEAD_LINES} lines — score-ensemble numbers there are stale "
        "and must not be cited as thesis claims."
    )
