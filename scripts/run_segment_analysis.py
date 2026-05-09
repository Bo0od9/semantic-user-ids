"""Segment, tail and diversity analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

from src.data.paths import (  # noqa: E402
    PROCESSED_DIR,
    RESULTS_DIR,
    SAVED_DIR,
)
from src.semantic_stats.segments import (  # noqa: E402
    QuartileEdges,
    assign_segment,
    history_length,
    load_hsk_item_codes_lvl1,
    load_hsk_user_codes,
    mainstreamness,
    repeatness,
    semantic_stability_lvl1,
    tailness,
    taste_entropy,
)
from src.stats.paired import paired_family_report, paired_report  # noqa: E402
from src.utils.manifest import record_run  # noqa: E402

PREREG_YAML = REPO_ROOT / "configs" / "preregistration" / "sprint4.yaml"
HSK_USER_CODES_ROOT = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
HSK_ITEM_CODES_ROOT = REPO_ROOT / "artifacts" / "item_codes"
EFFI_ROOT = SAVED_DIR / "efficiency_frontier"




def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_frozen_artifacts(prereg: dict) -> None:
    """Assert that every frozen-artifact SHA256 matches runtime checksum."""
    artifacts: dict[str, str] = prereg["frozen_artifacts"]
    paths = {
        "splits_metadata": REPO_ROOT / "data" / "splits_metadata.json",
        "train_parquet": REPO_ROOT / "data" / "processed" / "train.parquet",
        "test_parquet": REPO_ROOT / "data" / "processed" / "test.parquet",
        "hsk_user_train_user_ids": HSK_USER_CODES_ROOT
        / "hskmeans_B16-8-8_m5_seed42"
        / "train_user_ids.npy",
        "hsk_user_test_user_ids": HSK_USER_CODES_ROOT
        / "hskmeans_B16-8-8_m5_seed42"
        / "test_user_ids.npy",
        "hsk_item_ids": HSK_ITEM_CODES_ROOT / "hsk_content_B16-8-8_m5_seed42" / "item_ids.npy",
    }
    for seed in (42, 43, 44):
        paths[f"hsk_user_train_codes_seed{seed}"] = (
            HSK_USER_CODES_ROOT / f"hskmeans_B16-8-8_m5_seed{seed}" / "train_codes.npy"
        )
        paths[f"hsk_user_test_codes_seed{seed}"] = (
            HSK_USER_CODES_ROOT / f"hskmeans_B16-8-8_m5_seed{seed}" / "test_codes.npy"
        )
        paths[f"hsk_item_codes_seed{seed}"] = (
            HSK_ITEM_CODES_ROOT / f"hsk_content_B16-8-8_m5_seed{seed}" / "item_codes.npy"
        )
        paths[f"effi_per_user_seed{seed}"] = (
            EFFI_ROOT / f"seed{seed}" / "per_user.parquet"
        )
        paths[f"effi_summary_seed{seed}"] = (
            EFFI_ROOT / f"seed{seed}" / "summary.csv"
        )
        paths[f"catboost_compat_real_seed{seed}"] = (
            SAVED_DIR
            / f"catboost_compat_compat_strong_compat_real_seed{seed}"
            / "per_user_at10.npz"
        )
        paths[f"catboost_compat_stats_only_seed{seed}"] = (
            SAVED_DIR / f"catboost_compat_stats_only_seed{seed}" / "per_user_at10.npz"
        )
        for ctrl in (
            "compat_permuted_user",
            "compat_permuted_item",
            "compat_random_hash_user",
            "compat_random_hash_item",
        ):
            paths[f"catboost_{ctrl}_seed{seed}"] = (
                SAVED_DIR
                / f"catboost_compat_compat_strong_{ctrl}_seed{seed}"
                / "per_user_at10.npz"
            )

    mismatches: list[str] = []
    for key, path in paths.items():
        if not path.exists():
            mismatches.append(f"  MISSING: {key} → {path}")
            continue
        actual = _sha256(path)
        expected = artifacts.get(key)
        if expected is None:
            continue
        if actual != expected:
            mismatches.append(
                f"  MISMATCH: {key}\n    expected: {expected}\n    actual:   {actual}"
            )
    if mismatches:
        raise SystemExit(
            "frozen artifact mismatch (Sprint 4 pre-registration check failed):\n"
            + "\n".join(mismatches)
        )
    print("Frozen artifact SHA256 verification passed.")




def _load_npz_per_user(slug: str, seeds: Sequence[int]) -> pd.Series:
    """Load NPZ per-user NDCG@10 across seeds, return uid → mean ndcg."""
    frames = []
    for s in seeds:
        path = SAVED_DIR / slug.format(seed=s) / "per_user_at10.npz"
        d = np.load(path)
        frames.append(
            pd.DataFrame(
                {
                    "uid": d["user_ids"].astype(np.int64),
                    "ndcg": d["ndcg"].astype(np.float64),
                    "recall": d["recall"].astype(np.float64),
                    "seed": s,
                }
            )
        )
    full = pd.concat(frames, ignore_index=True)
    return full


def _per_uid_mean_npz(npz_full: pd.DataFrame, metric: str) -> pd.Series:
    """Mean across seeds per uid → indexed Series."""
    out = npz_full.groupby("uid")[metric].mean()
    out.name = metric
    out.index.name = "uid"
    return out.sort_index()


def _load_parquet_full(seeds: Sequence[int]) -> pl.DataFrame:
    """Concat efficiency_frontier per_user.parquet across seeds."""
    frames: list[pl.DataFrame] = []
    for s in seeds:
        path = EFFI_ROOT / f"seed{s}" / "per_user.parquet"
        frames.append(pl.read_parquet(path).with_columns(pl.lit(s).alias("seed")))
    return pl.concat(frames, how="diagonal_relaxed")


def _per_uid_mean_pl(
    df: pl.DataFrame, generator: str, M: int, split: str, metric: str
) -> pd.Series:
    """Filter parquet by (generator, M, split), mean across seeds per uid."""
    sub = (
        df.filter(
            (pl.col("generator") == generator)
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )
        .group_by("uid")
        .agg(pl.col(metric).mean().alias(metric))
        .sort("uid")
    )
    s = pd.Series(sub[metric].to_numpy(), index=sub["uid"].to_numpy(), name=metric)
    s.index.name = "uid"
    return s




@dataclass(frozen=True)
class SegmentAssignment:
    """Per-uid segment labels for all dimensions used in Sprint 4."""

    by_uid: pd.DataFrame
    descriptive: pd.DataFrame


def _build_segments(prereg: dict, seed_for_codes: int = 42) -> SegmentAssignment:
    """Compute uid → segment label for all 7 dimensions."""
    train = pl.read_parquet(REPO_ROOT / "data" / "processed" / "train.parquet")

    splits_meta = json.loads((REPO_ROOT / "data" / "splits_metadata.json").read_text())
    hl_bounds = splits_meta["subgroup_boundaries"]["by_history_length"]["boundaries"]
    hl_labels = ("low_history", "mid_history", "high_history")
    hl_vals = history_length(train)
    hl_seg = assign_segment(hl_vals, edges=tuple(hl_bounds), labels=hl_labels)

    ms_bounds = prereg["segments"]["by_mainstreamness"]["boundaries"]
    ms_labels = tuple(prereg["segments"]["by_mainstreamness"]["group_labels"])
    ms_vals = mainstreamness(train)
    ms_seg = assign_segment(ms_vals, edges=tuple(ms_bounds), labels=ms_labels)

    codes = load_hsk_user_codes(seed_for_codes, HSK_USER_CODES_ROOT)
    train_codes, train_uids = codes["train"]
    test_codes, test_uids = codes["test"]
    sem_stab = semantic_stability_lvl1(train_codes, test_codes, train_uids, test_uids)
    sem_seg = pd.Series(
        np.where(sem_stab.to_numpy(), "semantic_stability_stable", "semantic_stability_unstable"),
        index=sem_stab.index,
        name="semantic_stability_segment",
    )
    sem_seg.index.name = "uid"

    pop_bounds = prereg["segments"]["by_item_popularity"]["boundaries"]
    pop_q25, pop_q75 = pop_bounds
    distinct_pop = (
        train.group_by("item_id")
        .agg(pl.col("uid").n_unique().alias("distinct_pop"))
        .sort("item_id")
    )
    item_id_arr = distinct_pop["item_id"].to_numpy()
    distinct_pop_arr = distinct_pop["distinct_pop"].to_numpy()
    is_tail_item = pd.Series(
        distinct_pop_arr <= pop_q25, index=item_id_arr, name="is_tail"
    )
    is_tail_item.index.name = "item_id"

    tn_bounds = prereg["segments"]["by_tailness"]["boundaries"]
    tn_labels = tuple(prereg["segments"]["by_tailness"]["group_labels"])
    tn_vals = tailness(train, is_tail_item)
    tn_seg = assign_segment(tn_vals, edges=tuple(tn_bounds), labels=tn_labels)

    te_bounds = prereg["segments"]["by_taste_entropy"]["boundaries"]
    te_labels = tuple(prereg["segments"]["by_taste_entropy"]["group_labels"])
    item_codes_lvl1 = load_hsk_item_codes_lvl1(seed_for_codes, HSK_ITEM_CODES_ROOT)
    te_vals = taste_entropy(train, item_codes_lvl1)
    te_seg = assign_segment(te_vals, edges=tuple(te_bounds), labels=te_labels)

    rp_bounds = prereg["segments"]["by_repeatness"]["boundaries"]
    rp_labels = tuple(prereg["segments"]["by_repeatness"]["group_labels"])
    rp_vals = repeatness(train)
    rp_seg = assign_segment(rp_vals, edges=tuple(rp_bounds), labels=rp_labels)

    base_uids = sorted(set(hl_vals.index.astype(np.int64).tolist()))
    by_uid = pd.DataFrame(index=pd.Index(base_uids, name="uid"))
    by_uid["history_length"] = hl_vals.reindex(by_uid.index)
    by_uid["history_length_segment"] = hl_seg.reindex(by_uid.index)
    by_uid["mainstreamness"] = ms_vals.reindex(by_uid.index)
    by_uid["mainstreamness_segment"] = ms_seg.reindex(by_uid.index)
    by_uid["semantic_stability_segment"] = sem_seg.reindex(by_uid.index)
    by_uid["tailness"] = tn_vals.reindex(by_uid.index)
    by_uid["tailness_segment"] = tn_seg.reindex(by_uid.index)
    by_uid["taste_entropy"] = te_vals.reindex(by_uid.index)
    by_uid["taste_entropy_segment"] = te_seg.reindex(by_uid.index)
    by_uid["repeatness"] = rp_vals.reindex(by_uid.index)
    by_uid["repeatness_segment"] = rp_seg.reindex(by_uid.index)

    desc_rows: list[dict] = []
    seg_dim_to_var = {
        "history_length_segment": "history_length",
        "mainstreamness_segment": "mainstreamness",
        "tailness_segment": "tailness",
        "taste_entropy_segment": "taste_entropy",
        "repeatness_segment": "repeatness",
    }
    for seg_col, var_col in seg_dim_to_var.items():
        for label, sub in by_uid.groupby(seg_col):
            desc_rows.append(
                {
                    "dimension": seg_col,
                    "label": label,
                    "n_users": len(sub),
                    f"{var_col}_mean": float(sub[var_col].mean()),
                    f"{var_col}_std": float(sub[var_col].std()),
                }
            )
    for label, sub in by_uid.groupby("semantic_stability_segment"):
        desc_rows.append(
            {
                "dimension": "semantic_stability_segment",
                "label": label,
                "n_users": int(sub["semantic_stability_segment"].notna().sum()),
            }
        )
    descriptive = pd.DataFrame(desc_rows)

    return SegmentAssignment(by_uid=by_uid, descriptive=descriptive)




@dataclass
class CellSpec:
    """One cell in primary or exploratory family."""

    name: str
    method_pair: str
    segment_dim: str
    segment_label: str | None
    metric: str
    family: str


PRIMARY_CELLS: list[CellSpec] = [
    CellSpec("H4a_seg_reranker_low_history", "R1", "history_length_segment", "low_history", "ndcg", "primary"),
    CellSpec("H4b_seg_reranker_mainstreamness_low", "R1", "mainstreamness_segment", "mainstreamness_low", "ndcg", "primary"),
    CellSpec("H4c_seg_reranker_unstable", "R1", "semantic_stability_segment", "semantic_stability_unstable", "ndcg", "primary"),
    CellSpec("H4d_seg_candgen_low_history", "R2", "history_length_segment", "low_history", "ndcg", "primary"),
    CellSpec("H4e_seg_candgen_mainstreamness_low", "R2", "mainstreamness_segment", "mainstreamness_low", "ndcg", "primary"),
    CellSpec("H4f_seg_candgen_unstable", "R2", "semantic_stability_segment", "semantic_stability_unstable", "ndcg", "primary"),
]

EXPLORATORY_SEGMENTS: list[tuple[str, str]] = [
    ("history_length_segment", "mid_history"),
    ("history_length_segment", "high_history"),
    ("mainstreamness_segment", "mainstreamness_mid"),
    ("mainstreamness_segment", "mainstreamness_high"),
    ("semantic_stability_segment", "semantic_stability_stable"),
    ("tailness_segment", "tailness_low"),
    ("tailness_segment", "tailness_mid"),
    ("tailness_segment", "tailness_high"),
    ("taste_entropy_segment", "taste_entropy_low"),
    ("taste_entropy_segment", "taste_entropy_mid"),
    ("taste_entropy_segment", "taste_entropy_high"),
    ("repeatness_segment", "repeatness_low"),
    ("repeatness_segment", "repeatness_mid"),
    ("repeatness_segment", "repeatness_high"),
]


def _build_paired_arrays_r1(
    seeds: Sequence[int],
    segments: pd.DataFrame,
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Load R1 NPZ arrays for compat_real and stats_only across seeds."""
    real = _load_npz_per_user(
        "catboost_compat_compat_strong_compat_real_seed{seed}", seeds
    )
    base = _load_npz_per_user(
        "catboost_compat_stats_only_seed{seed}", seeds
    )
    out: dict[str, tuple[pd.Series, pd.Series]] = {}
    for metric in ("ndcg", "recall"):
        a = _per_uid_mean_npz(real, metric)
        b = _per_uid_mean_npz(base, metric)
        common = a.index.intersection(b.index)
        out[metric] = (a.loc[common], b.loc[common])
    return out


def _build_paired_arrays_r2_r3(
    df_full: pl.DataFrame,
    M: int,
    split: str,
) -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Build R2 (compat vs global_pop) and R3 (compat vs hsk_prefix3)."""
    out: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {"R2": {}, "R3": {}}
    for metric_col, metric_short in (("ndcg@10", "ndcg"), ("recall@10", "recall")):
        compat = _per_uid_mean_pl(
            df_full, "compat_prefix_pop_real", M, split, metric_col
        )
        gp = _per_uid_mean_pl(df_full, "global_pop", M, split, metric_col)
        hsk = _per_uid_mean_pl(
            df_full, "hsk_prefix3_distinct_real", M, split, metric_col
        )
        common_r2 = compat.index.intersection(gp.index)
        common_r3 = compat.index.intersection(hsk.index)
        out["R2"][metric_short] = (compat.loc[common_r2], gp.loc[common_r2])
        out["R3"][metric_short] = (compat.loc[common_r3], hsk.loc[common_r3])
    return out


def _segment_mask(
    segments: pd.DataFrame,
    dim: str,
    label: str | None,
    uids: pd.Index,
) -> np.ndarray:
    """Boolean mask aligned with ``uids`` that selects users in segment ``label``."""
    if label is None:
        return np.ones(len(uids), dtype=bool)
    seg_col = segments[dim].reindex(uids)
    return (seg_col == label).fillna(False).to_numpy(dtype=bool)


def _evaluate_cell(
    cell: CellSpec,
    arrays: dict[str, tuple[pd.Series, pd.Series]],
    segments: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply segment mask, return (a_arr, b_arr, n)."""
    a_full, b_full = arrays[cell.metric]
    mask = _segment_mask(segments, cell.segment_dim, cell.segment_label, a_full.index)
    a = a_full.to_numpy()[mask]
    b = b_full.to_numpy()[mask]
    return a, b, int(mask.sum())


def _per_seed_signs(
    method_pair: str,
    cell: CellSpec,
    *,
    seeds: Sequence[int],
    segments: pd.DataFrame,
    npz_real: pd.DataFrame | None = None,
    npz_base: pd.DataFrame | None = None,
    parquet_full: pl.DataFrame | None = None,
    M: int = 1000,
    split: str = "test",
) -> tuple[int, list[float]]:
    """Compute sign of mean delta per seed (3 seeds) for a cell."""
    deltas: list[float] = []
    metric_col_pq = "ndcg@10" if cell.metric == "ndcg" else "recall@10"

    for s in seeds:
        if method_pair == "R1":
            assert npz_real is not None and npz_base is not None
            a_seed = npz_real[npz_real["seed"] == s].set_index("uid")[cell.metric]
            b_seed = npz_base[npz_base["seed"] == s].set_index("uid")[cell.metric]
        elif method_pair in ("R2", "R3"):
            assert parquet_full is not None
            sub = parquet_full.filter(
                (pl.col("seed") == s)
                & (pl.col("M") == M)
                & (pl.col("split") == split)
            )
            tgt_gen = "compat_prefix_pop_real"
            base_gen = "global_pop" if method_pair == "R2" else "hsk_prefix3_distinct_real"
            a_pl = (
                sub.filter(pl.col("generator") == tgt_gen)
                .select(["uid", metric_col_pq])
                .sort("uid")
            )
            b_pl = (
                sub.filter(pl.col("generator") == base_gen)
                .select(["uid", metric_col_pq])
                .sort("uid")
            )
            a_seed = pd.Series(
                a_pl[metric_col_pq].to_numpy(),
                index=a_pl["uid"].to_numpy(),
            )
            b_seed = pd.Series(
                b_pl[metric_col_pq].to_numpy(),
                index=b_pl["uid"].to_numpy(),
            )
        else:
            raise ValueError(f"Unknown method_pair: {method_pair}")
        common = a_seed.index.intersection(b_seed.index)
        a_seed = a_seed.loc[common]
        b_seed = b_seed.loc[common]
        mask = _segment_mask(segments, cell.segment_dim, cell.segment_label, a_seed.index)
        delta = float((a_seed.to_numpy()[mask] - b_seed.to_numpy()[mask]).mean()) if mask.sum() > 0 else 0.0
        deltas.append(delta)
    n_pos = sum(1 for d in deltas if d > 0)
    return n_pos, deltas




def _h5a_paired_bootstrap(
    seeds: Sequence[int],
    M: int = 1000,
    split: str = "test",
    n_bootstrap: int = 10_000,
) -> dict:
    """Compute Δ item_coverage@10 (compat - global_pop) per seed; paired bootstrap."""
    deltas = []
    cov_compat = []
    cov_gp = []
    for s in seeds:
        df = pl.read_csv(EFFI_ROOT / f"seed{s}" / "summary.csv")
        c = df.filter(
            (pl.col("generator") == "compat_prefix_pop_real")
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )["rerank_coverage@10"][0]
        g = df.filter(
            (pl.col("generator") == "global_pop")
            & (pl.col("M") == M)
            & (pl.col("split") == split)
        )["rerank_coverage@10"][0]
        cov_compat.append(float(c))
        cov_gp.append(float(g))
        deltas.append(float(c) - float(g))
    deltas_arr = np.array(deltas)
    n = len(deltas_arr)
    rng = np.random.default_rng(0)
    means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[i] = deltas_arr[idx].mean()
    ci_lo = float(np.quantile(means, 0.025))
    ci_hi = float(np.quantile(means, 0.975))
    n_positive = int((deltas_arr > 0).sum())
    return {
        "deltas_per_seed": deltas,
        "compat_per_seed": cov_compat,
        "global_pop_per_seed": cov_gp,
        "mean_delta": float(deltas_arr.mean()),
        "n_positive_seeds": n_positive,
        "sign_3of3": n_positive == n,
        "bootstrap_ci_lo": ci_lo,
        "bootstrap_ci_hi": ci_hi,
    }




def _compute_descriptive_grid(
    arrays_r1: dict,
    arrays_r2_r3: dict,
    segments: pd.DataFrame,
    seeds: Sequence[int],
    npz_real_full: pd.DataFrame,
    npz_base_full: pd.DataFrame,
    parquet_full: pl.DataFrame,
    *,
    M: int = 1000,
    split: str = "test",
) -> pd.DataFrame:
    """Long-form descriptive table: method × segment × metric × seed."""
    rows = []
    seg_dims = [
        ("history_length_segment", ["low_history", "mid_history", "high_history"]),
        ("mainstreamness_segment", ["mainstreamness_low", "mainstreamness_mid", "mainstreamness_high"]),
        ("semantic_stability_segment", ["semantic_stability_stable", "semantic_stability_unstable"]),
        ("tailness_segment", ["tailness_low", "tailness_mid", "tailness_high"]),
        ("taste_entropy_segment", ["taste_entropy_low", "taste_entropy_mid", "taste_entropy_high"]),
        ("repeatness_segment", ["repeatness_low", "repeatness_mid", "repeatness_high"]),
    ]

    for method_pair_name, method_pair in (
        ("R1_compat_reranker", "R1"),
        ("R2_compat_candgen", "R2"),
        ("R3_compat_vs_hsk_prefix3", "R3"),
    ):
        for metric_short, metric_pq in (("ndcg", "ndcg@10"), ("recall", "recall@10")):
            for seg_dim, labels in seg_dims:
                for label in labels:
                    for seed in seeds:
                        if method_pair == "R1":
                            a_seed = (
                                npz_real_full[npz_real_full["seed"] == seed]
                                .set_index("uid")[metric_short]
                            )
                            b_seed = (
                                npz_base_full[npz_base_full["seed"] == seed]
                                .set_index("uid")[metric_short]
                            )
                        else:
                            sub = parquet_full.filter(
                                (pl.col("seed") == seed)
                                & (pl.col("M") == M)
                                & (pl.col("split") == split)
                            )
                            tgt = "compat_prefix_pop_real"
                            base = "global_pop" if method_pair == "R2" else "hsk_prefix3_distinct_real"
                            a_pl = sub.filter(pl.col("generator") == tgt).sort("uid")
                            b_pl = sub.filter(pl.col("generator") == base).sort("uid")
                            a_seed = pd.Series(
                                a_pl[metric_pq].to_numpy(),
                                index=a_pl["uid"].to_numpy(),
                            )
                            b_seed = pd.Series(
                                b_pl[metric_pq].to_numpy(),
                                index=b_pl["uid"].to_numpy(),
                            )
                        common = a_seed.index.intersection(b_seed.index)
                        if len(common) == 0:
                            continue
                        a_seed = a_seed.loc[common]
                        b_seed = b_seed.loc[common]
                        mask = _segment_mask(segments, seg_dim, label, a_seed.index)
                        n = int(mask.sum())
                        if n == 0:
                            continue
                        a_vals = a_seed.to_numpy()[mask]
                        b_vals = b_seed.to_numpy()[mask]
                        delta = float((a_vals - b_vals).mean())
                        rows.append(
                            {
                                "method_pair": method_pair_name,
                                "metric": metric_short,
                                "segment_dimension": seg_dim,
                                "segment_label": label,
                                "seed": seed,
                                "n_users": n,
                                "mean_treatment": float(a_vals.mean()),
                                "mean_baseline": float(b_vals.mean()),
                                "mean_delta": delta,
                            }
                        )
    return pd.DataFrame(rows)


def _evaluate_h4_family(
    arrays_r1: dict,
    arrays_r2: dict,
    segments: pd.DataFrame,
    *,
    seeds: Sequence[int],
    npz_real_full: pd.DataFrame,
    npz_base_full: pd.DataFrame,
    parquet_full: pl.DataFrame,
) -> pd.DataFrame:
    """Run paired_family_report for primary 6 H4 cells (Holm-7 with H5a)."""
    triples_primary = []
    diag = []
    for cell in PRIMARY_CELLS:
        if cell.method_pair == "R1":
            a, b, n = _evaluate_cell(cell, arrays_r1, segments)
        elif cell.method_pair == "R2":
            a, b, n = _evaluate_cell(cell, arrays_r2, segments)
        else:
            raise ValueError(cell.method_pair)
        if n == 0:
            print(f"[skip] {cell.name}: empty segment ({cell.segment_label})")
            continue
        n_pos, deltas = _per_seed_signs(
            cell.method_pair, cell,
            seeds=seeds,
            segments=segments,
            npz_real=npz_real_full,
            npz_base=npz_base_full,
            parquet_full=parquet_full,
        )
        triples_primary.append((cell.name, a, b))
        diag.append(
            {
                "name": cell.name,
                "n_paired": n,
                "sign_n_positive_seeds": n_pos,
                "delta_seed42": deltas[0],
                "delta_seed43": deltas[1],
                "delta_seed44": deltas[2],
            }
        )
    return triples_primary, diag


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=("test", "val"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--M", type=int, default=1000)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--quick", action="store_true",
                        help="Use n_bootstrap=1000 for diagnostic.")
    args = parser.parse_args(argv)

    if args.quick:
        args.n_bootstrap = 1000

    prereg = yaml.safe_load(PREREG_YAML.read_text())
    print(f"Pre-registration loaded: {PREREG_YAML.name} v{prereg['version']}")
    _verify_frozen_artifacts(prereg)

    print("Building segments...")
    seg = _build_segments(prereg, seed_for_codes=42)
    seg.descriptive.to_csv(RESULTS_DIR / "segment_definitions.csv", index=False)
    print(f"  {len(seg.by_uid)} users assigned to segments.")

    print("Loading R1 (compat reranker NPZ × 3 seeds)...")
    npz_real_full = _load_npz_per_user(
        "catboost_compat_compat_strong_compat_real_seed{seed}", args.seeds
    )
    npz_base_full = _load_npz_per_user(
        "catboost_compat_stats_only_seed{seed}", args.seeds
    )
    arrays_r1 = _build_paired_arrays_r1(args.seeds, seg.by_uid)

    print("Loading R2/R3 (efficiency frontier parquet × 3 seeds)...")
    parquet_full = _load_parquet_full(args.seeds)
    arrays_r2_r3 = _build_paired_arrays_r2_r3(parquet_full, args.M, args.split)
    arrays_r2 = arrays_r2_r3["R2"]
    arrays_r3 = arrays_r2_r3["R3"]

    print("Computing descriptive grid (this is the expensive step)...")
    desc = _compute_descriptive_grid(
        arrays_r1, arrays_r2_r3, seg.by_uid,
        seeds=args.seeds,
        npz_real_full=npz_real_full,
        npz_base_full=npz_base_full,
        parquet_full=parquet_full,
        M=args.M, split=args.split,
    )
    desc.to_csv(RESULTS_DIR / "segment_semantic_methods.csv", index=False)
    print(f"  {len(desc)} descriptive rows.")

    print("Evaluating primary H4 family...")
    triples_primary, h4_diag = _evaluate_h4_family(
        arrays_r1, arrays_r2, seg.by_uid,
        seeds=args.seeds,
        npz_real_full=npz_real_full,
        npz_base_full=npz_base_full,
        parquet_full=parquet_full,
    )

    a_full, _ = arrays_r1["ndcg"]
    sanity_triple = ("NEGATIVE_CONTROL_compat_real_vs_compat_real",
                     a_full.to_numpy(), a_full.to_numpy())

    print("Computing H5a cohort-level item_coverage@10 bootstrap...")
    h5a = _h5a_paired_bootstrap(
        seeds=args.seeds, M=args.M, split=args.split,
        n_bootstrap=args.n_bootstrap,
    )

    primary_only = paired_family_report(
        [t for t in triples_primary],
        correction="holm",
        n_bootstrap=args.n_bootstrap,
    )
    primary_only["p_adj_holm_prereg16"] = np.minimum(primary_only["p_raw"] * 16.0, 1.0)
    primary_only.rename(columns={"p_adj": "p_adj_holm7"}, inplace=True)

    diag_df = pd.DataFrame(h4_diag).set_index("name")
    primary_only = primary_only.set_index("name").join(diag_df, how="left").reset_index()
    primary_only["family"] = "primary_h4"

    sanity_df = paired_family_report(
        [sanity_triple], correction="holm", n_bootstrap=100,
    )
    sanity_df["family"] = "sanity_negative_control"

    rng = np.random.default_rng(0)
    a_full_arr, b_full_arr = arrays_r1["ndcg"]
    perm_segments = seg.by_uid.copy()
    orig_seg = np.asarray(perm_segments["history_length_segment"].to_numpy())
    rng.shuffle(orig_seg)
    perm_segments["history_length_segment"] = orig_seg
    h4a_cell = PRIMARY_CELLS[0]
    a_p, b_p, n_p = _evaluate_cell(h4a_cell, arrays_r1, perm_segments)
    if n_p > 0:
        perm_df = paired_family_report(
            [("PERMUTED_SEGMENT_h4a_low_history", a_p, b_p)],
            correction="holm",
            n_bootstrap=1000,
        )
        perm_df["family"] = "sanity_permuted_segment_h4a"
    else:
        perm_df = pd.DataFrame()

    print("Computing exploratory family...")
    exploratory_triples = []
    for method_pair_name, method_pair, arrays in (
        ("R1_compat_reranker", "R1", arrays_r1),
        ("R2_compat_candgen", "R2", arrays_r2),
        ("R3_compat_vs_hsk_prefix3", "R3", arrays_r3),
    ):
        for seg_dim, label in EXPLORATORY_SEGMENTS:
            cell = CellSpec(
                name=f"EXP_{method_pair}_{label}_ndcg",
                method_pair=method_pair,
                segment_dim=seg_dim,
                segment_label=label,
                metric="ndcg",
                family="exploratory",
            )
            try:
                a, b, n = _evaluate_cell(cell, arrays, seg.by_uid)
            except KeyError:
                continue
            if n < 30:
                continue
            exploratory_triples.append((cell.name, a, b))
    expl_df = paired_family_report(
        exploratory_triples,
        correction="holm",
        n_bootstrap=max(args.n_bootstrap // 5, 1000),
    )
    expl_df["family"] = "exploratory"
    expl_df["p_adj_holm7"] = np.nan
    expl_df["p_adj_holm_prereg16"] = np.nan

    all_stats = pd.concat(
        [primary_only, sanity_df, perm_df, expl_df],
        ignore_index=True,
    )
    all_stats.to_csv(RESULTS_DIR / "stats_segment_semantic_methods.csv", index=False)
    print(f"  Stats rows: {len(all_stats)} (primary={len(primary_only)}, "
          f"exploratory={len(expl_df)}).")

    print("Aggregating cohort-level diversity_coverage...")
    div_rows = []
    for s in args.seeds:
        df = pl.read_csv(EFFI_ROOT / f"seed{s}" / "summary.csv")
        for gen in ("compat_prefix_pop_real", "global_pop", "hsk_prefix3_distinct_real", "continuous_knn"):
            row = df.filter(
                (pl.col("generator") == gen)
                & (pl.col("M") == args.M)
                & (pl.col("split") == args.split)
            )
            if len(row) == 0:
                continue
            div_rows.append(
                {
                    "seed": s,
                    "generator": gen,
                    "M": args.M,
                    "split": args.split,
                    "rerank_ndcg10": float(row["rerank_ndcg@10"][0]),
                    "rerank_coverage10": float(row["rerank_coverage@10"][0]),
                    "long_tail_recall10": float(row["long_tail_recall@10"][0]),
                    "novelty10": float(row["novelty@10"][0]),
                    "intra_list_diversity10": float(row["intra_list_diversity@10"][0]),
                    "gini10": float(row["gini@10"][0]),
                }
            )
    div_df = pd.DataFrame(div_rows)
    div_df.to_csv(RESULTS_DIR / "diversity_coverage.csv", index=False)
    h5a_summary = {
        "name": "H5a_cohort_item_coverage",
        "method_pair": "R2_compat_candgen",
        "metric": "rerank_coverage@10",
        "mean_delta": h5a["mean_delta"],
        "delta_seed42": h5a["deltas_per_seed"][0],
        "delta_seed43": h5a["deltas_per_seed"][1],
        "delta_seed44": h5a["deltas_per_seed"][2],
        "compat_seed42": h5a["compat_per_seed"][0],
        "compat_seed43": h5a["compat_per_seed"][1],
        "compat_seed44": h5a["compat_per_seed"][2],
        "global_pop_seed42": h5a["global_pop_per_seed"][0],
        "global_pop_seed43": h5a["global_pop_per_seed"][1],
        "global_pop_seed44": h5a["global_pop_per_seed"][2],
        "n_positive_seeds": h5a["n_positive_seeds"],
        "sign_3of3": h5a["sign_3of3"],
        "bootstrap_ci_lo": h5a["bootstrap_ci_lo"],
        "bootstrap_ci_hi": h5a["bootstrap_ci_hi"],
        "delta_threshold": prereg["decision_rules"]["H5a_cohort_item_coverage"]["delta_threshold_absolute"],
        "pass": (
            h5a["mean_delta"] >= prereg["decision_rules"]["H5a_cohort_item_coverage"]["delta_threshold_absolute"]
            and h5a["sign_3of3"]
            and h5a["bootstrap_ci_lo"] > 0.0
        ),
    }
    pd.DataFrame([h5a_summary]).to_csv(
        RESULTS_DIR / "h5a_cohort_summary.csv", index=False
    )

    print("\n=== PRIMARY DECISIONS ===")
    for _, row in primary_only.iterrows():
        if pd.isna(row.get("sign_n_positive_seeds")):
            continue
        n_pos = int(row["sign_n_positive_seeds"])
        delta = row["mean_delta"]
        n = int(row["n"])
        h_id = row["name"]
        rule = prereg["decision_rules"].get(h_id, {})
        thresh = rule.get("delta_threshold_absolute", 0.005)
        n_min = rule.get("n_paired_min", 100)
        decision = "PASS"
        if n < n_min:
            decision = "INCONCLUSIVE_underpowered"
        elif delta < thresh:
            decision = "NEGATIVE_delta_below_threshold"
        elif row["p_adj_holm7"] >= 0.05:
            decision = "NEGATIVE_p_adj_holm7"
        elif n_pos < 3:
            decision = f"NEGATIVE_sign_inconsistent_{n_pos}of3"
        print(f"  {h_id:48s}: n={n:5d}, Δ={delta:+.5f}, "
              f"p_holm7={row['p_adj_holm7']:.3e}, sign={n_pos}/3 → {decision}")

    print(f"\n  H5a_cohort_item_coverage: Δ={h5a['mean_delta']:+.5f}, "
          f"sign={h5a['n_positive_seeds']}/3, "
          f"CI=({h5a['bootstrap_ci_lo']:+.5f}, {h5a['bootstrap_ci_hi']:+.5f}) "
          f"→ {'PASS' if h5a_summary['pass'] else 'NEGATIVE'}")

    print("Recording manifest row...")
    output_paths = [
        str(RESULTS_DIR / "segment_definitions.csv"),
        str(RESULTS_DIR / "segment_semantic_methods.csv"),
        str(RESULTS_DIR / "stats_segment_semantic_methods.csv"),
        str(RESULTS_DIR / "diversity_coverage.csv"),
        str(RESULTS_DIR / "h5a_cohort_summary.csv"),
    ]
    input_artifacts = [
        str(REPO_ROOT / "data" / "splits_metadata.json"),
        str(REPO_ROOT / "data" / "processed" / "train.parquet"),
    ] + [str(EFFI_ROOT / f"seed{s}" / "per_user.parquet") for s in args.seeds]
    with record_run(
        experiment_id="sprint4_segment_analysis",
        config_path=str(PREREG_YAML),
        seed=args.seeds[0],
        output_paths=output_paths,
        input_artifacts=input_artifacts,
    ) as run:
        run.set_n_users(int(len(seg.by_uid)))
        n_pass = sum(
            1
            for _, row in primary_only.iterrows()
            if not pd.isna(row.get("sign_n_positive_seeds"))
            and row["p_adj_holm7"] < 0.05
            and row["mean_delta"] >= 0.005
            and int(row["sign_n_positive_seeds"]) == 3
        )
        run.add_note(
            f"sprint4 H4 primary: {n_pass}/6 PASS; H5a: {'PASS' if h5a_summary['pass'] else 'NEGATIVE'}"
        )
    print("Done.")


if __name__ == "__main__":
    main()
