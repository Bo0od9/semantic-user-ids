from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = REPO_ROOT / "configs" / "preregistration" / "sprint_revalidated_score_ensemble.yaml"
STATS_PATH = REPO_ROOT / "results" / "stats_score_ensemble_revalidated.csv"

EXPECTED_PRIMARY_NAMES = (
    "SE_prefix2_vs_baseline",
    "SE_prefix3_vs_baseline",
    "SE_adaptive_vs_baseline",
    "SE_prefix2_vs_permuted",
    "SE_prefix3_vs_permuted",
    "SE_adaptive_vs_permuted",
    "SE_prefix2_vs_random_hash",
    "SE_prefix3_vs_random_hash",
    "SE_adaptive_vs_random_hash",
)
EXPECTED_SECONDARY_NAMES = (
    "SE_prefix2_vs_permuted_sharedλ",
    "SE_prefix3_vs_permuted_sharedλ",
    "SE_adaptive_vs_permuted_sharedλ",
    "SE_prefix2_vs_random_hash_sharedλ",
    "SE_prefix3_vs_random_hash_sharedλ",
    "SE_adaptive_vs_random_hash_sharedλ",
)


@pytest.fixture(scope="module")
def prereg() -> dict:
    assert PREREG_PATH.exists(), f"missing pre-registration: {PREREG_PATH}"
    with PREREG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_prereg_yaml_schema(prereg: dict) -> None:
    assert prereg["sprint_id"] == "sprint_revalidated_score_ensemble"
    assert prereg["version"] == "1.0.0"
    assert prereg["seeds"] == [42, 43, 44]
    assert prereg["top_k"] == 10
    assert prereg["statistics"]["family_size_local"] == 9
    assert prereg["statistics"]["test"] == "wilcoxon_signed_rank"
    assert prereg["statistics"]["alternative"] == "greater"
    assert prereg["statistics"]["correction"] == "holm"
    assert "random_hash_user" in prereg["code_variants"]
    assert "permuted_uidstable" in prereg["code_variants"]
    assert "real" in prereg["code_variants"]
    assert prereg["gate_thresholds"] == [0]
    assert prereg["lambda_selection"] == "per_arm_val_best_ndcg10"
    assert prereg["secondary_lambda_selection"] == "shared_lambda_best_real"


def test_prereg_hypotheses(prereg: dict) -> None:
    hyps = prereg["hypotheses"]
    assert len(hyps) == 9, f"expected 9 hypotheses, got {len(hyps)}"
    ids = [h["id"] for h in hyps]
    assert ids == [f"SE{i}" for i in range(1, 10)]
    for h in hyps:
        assert h["direction"] == "greater"
        assert float(h["threshold"]) == 0.003
        assert h["variant"] in (
            "hsk_prefix2_distinct",
            "hsk_prefix3_distinct",
            "hsk_adaptive_prefix",
        )
        assert h["contrast"] in ("vs_baseline", "vs_permuted", "vs_random_hash")


@pytest.fixture(scope="module")
def stats_df() -> pd.DataFrame | None:
    if not STATS_PATH.exists():
        return None
    return pd.read_csv(STATS_PATH)


def test_stats_csv_present_if_rerun_complete(stats_df: pd.DataFrame | None) -> None:
    if stats_df is None:
        pytest.skip(
            f"{STATS_PATH.relative_to(REPO_ROOT)} not present yet; "
            "run scripts/stats_score_ensemble_revalidated.py after the "
            "random_hash_user sweep."
        )
    assert len(stats_df) > 0, "stats CSV is empty"


def test_stats_primary_family_rows(stats_df: pd.DataFrame | None) -> None:
    if stats_df is None:
        pytest.skip("stats CSV not present yet")
    primary = stats_df[stats_df["family"] == "primary_per_arm"]
    assert len(primary) == 9, (
        f"primary_per_arm family must have 9 rows, got {len(primary)}"
    )
    assert set(primary["name"]) == set(EXPECTED_PRIMARY_NAMES)
    assert (primary["family_size_local"] == 9).all()
    assert primary["decision"].isin({"PASS", "NEGATIVE"}).all()
    assert "DEFERRED_AWAITING_RUN" not in set(primary["decision"])
    assert (primary["n_paired"] >= 1000).all()


def test_stats_secondary_family_rows(stats_df: pd.DataFrame | None) -> None:
    if stats_df is None:
        pytest.skip("stats CSV not present yet")
    secondary = stats_df[stats_df["family"] == "secondary_shared_lambda"]
    if len(secondary) == 0:
        pytest.skip("secondary_shared_lambda rows absent; nothing to validate")
    assert len(secondary) == 6, (
        f"secondary_shared_lambda family must have 6 rows (incl. DEFERRED), "
        f"got {len(secondary)}"
    )
    assert set(secondary["name"]) == set(EXPECTED_SECONDARY_NAMES)
    assert secondary["decision"].isin({"DESCRIPTIVE"}).all()
    assert "DEFERRED_AWAITING_RUN" not in set(secondary["decision"])


def test_stats_metadata_constants(stats_df: pd.DataFrame | None) -> None:
    if stats_df is None:
        pytest.skip("stats CSV not present yet")
    assert (stats_df["sprint_id"] == "sprint_revalidated_score_ensemble").all()
    assert (stats_df["cohort_type"] == "full_8428").all()
    assert (stats_df["ranking_mode"] == "score_level_ensemble").all()
    assert (stats_df["eval_protocol"] == "P_SE_full_score_ensemble").all()
