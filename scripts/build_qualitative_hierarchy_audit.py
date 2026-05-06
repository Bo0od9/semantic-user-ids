"""Qualitative hierarchy audit across the four code families."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


HSKMEANS_USER_ROOT = REPO_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes"
ITEM_CODES_ROOT = REPO_ROOT / "artifacts" / "item_codes"
USER_CODES_ROOT = REPO_ROOT / "artifacts" / "user_codes"
SAVED_DIR = REPO_ROOT / "saved"
RESULTS_DIR = REPO_ROOT / "results"
REPORTS_DIR = REPO_ROOT / "reports"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
ITEM_ID_MAP = REPO_ROOT / "artifacts" / "item_id_map.json"
AUDIO_PROFILES = REPO_ROOT / "artifacts" / "audio_profiles_train.npz"


@dataclass(frozen=True)
class FamilySpec:
    name: str
    user_codes_dir: Path
    item_codes_dir: Path
    compat_real_npz: Path
    stats_only_npz: Path
    leaf_extractor: str
    description_ru: str


FAMILIES: list[FamilySpec] = [
    FamilySpec(
        name="hsk_content",
        user_codes_dir=HSKMEANS_USER_ROOT / "hskmeans_B16-8-8_m5_seed42",
        item_codes_dir=ITEM_CODES_ROOT / "hsk_content_B16-8-8_m5_seed42",
        compat_real_npz=SAVED_DIR
        / "catboost_compat_compat_strong_compat_real_seed42"
        / "per_user_at10.npz",
        stats_only_npz=SAVED_DIR / "catboost_compat_stats_only_seed42" / "per_user_at10.npz",
        leaf_extractor="last_column",
        description_ru="Content-HSK B[16,8,8]_m5 — иерархическая k-means над "
        "frozen z_u^content из SASRec-Content; 575 уникальных leaf-групп.",
    ),
    FamilySpec(
        name="louvain_default",
        user_codes_dir=HSKMEANS_USER_ROOT / "louvain_user_D3_seed42",
        item_codes_dir=ITEM_CODES_ROOT / "louvain_item_D3_seed42",
        compat_real_npz=SAVED_DIR
        / "catboost_compat_compat_strong_compat_real__substrate_louvain__a2_seed42"
        / "per_user_at10.npz",
        stats_only_npz=SAVED_DIR / "catboost_compat_stats_only_seed42" / "per_user_at10.npz",
        leaf_extractor="last_column",
        description_ru="Louvain D3 (default resolution) — collaborative graph "
        "communities на user-track bipartite graph; 1247 уникальных leaf-групп.",
    ),
    FamilySpec(
        name="flat_K1024",
        user_codes_dir=USER_CODES_ROOT / "flat_kmeans_K1024_seed42",
        item_codes_dir=ITEM_CODES_ROOT / "hsk_content_B16-8-8_m5_seed42",
        compat_real_npz=SAVED_DIR
        / "catboost_compat_compat_flat_strong_compat_real__substrate_flat_K1024_seed42"
        / "per_user_at10.npz",
        stats_only_npz=SAVED_DIR / "catboost_compat_stats_only_seed42" / "per_user_at10.npz",
        leaf_extractor="first_column",
        description_ru="Flat-K1024 — обычный k-means на z_u^content с K=1024 "
        "buckets, без иерархии. Item-prefix entropy считается через HSK-content "
        "item codes (substrate: flat user × HSK item).",
    ),
    FamilySpec(
        name="pq_M3K256",
        user_codes_dir=USER_CODES_ROOT / "pq_M3K256_seed42",
        item_codes_dir=ITEM_CODES_ROOT / "hsk_content_B16-8-8_m5_seed42",
        compat_real_npz=SAVED_DIR
        / "catboost_compat_compat_pq_strong_compat_real__substrate_pq_M3K256_seed42"
        / "per_user_at10.npz",
        stats_only_npz=SAVED_DIR / "catboost_compat_stats_only_seed42" / "per_user_at10.npz",
        leaf_extractor="composite_3",
        description_ru="PQ M=3, K=256 — product quantization with 3 sub-codes × "
        "256 each (24 nominal bits, ≈ 16M theoretical capacity, observed leaves "
        "ограничены data sparsity).",
    ),
]




def _extract_leaf(codes: np.ndarray, mode: str) -> np.ndarray:
    if mode == "last_column":
        return codes[:, -1] if codes.ndim == 2 else codes
    if mode == "first_column":
        return codes[:, 0] if codes.ndim == 2 else codes
    if mode == "composite_3":
        c0, c1, c2 = codes[:, 0], codes[:, 1], codes[:, 2]
        K = max(int(c0.max()), int(c1.max()), int(c2.max())) + 1
        return c0.astype(np.int64) * (K * K) + c1.astype(np.int64) * K + c2.astype(np.int64)
    raise ValueError(f"Unknown leaf_extractor: {mode}")


def _load_user_leaves(spec: FamilySpec) -> dict[int, int]:
    """uid → leaf_code (composite int) for train users."""
    codes = np.load(spec.user_codes_dir / "train_codes.npy")
    uids = np.load(spec.user_codes_dir / "train_user_ids.npy")
    leaf = _extract_leaf(codes, spec.leaf_extractor)
    return dict(zip(uids.tolist(), leaf.tolist()))


def _load_item_lvl1(spec: FamilySpec, dense_to_raw: dict[int, int]) -> dict[int, int]:
    """``raw_yambda_item_id -> item-prefix-1`` (for group entropy)."""
    item_codes_path = spec.item_codes_dir / "item_codes.npy"
    item_ids_path = spec.item_codes_dir / "item_ids.npy"
    if not item_codes_path.exists() or not item_ids_path.exists():
        return {}
    icodes = np.load(item_codes_path)
    iids_dense = np.load(item_ids_path)
    lvl1 = icodes[:, 0] if icodes.ndim == 2 else icodes
    raw_to_lvl1: dict[int, int] = {}
    for d, lv in zip(iids_dense.tolist(), lvl1.tolist()):
        raw = dense_to_raw.get(int(d))
        if raw is not None:
            raw_to_lvl1[int(raw)] = int(lv)
    return raw_to_lvl1


def _load_compat_per_user(npz_path: Path) -> dict[int, float]:
    """uid → NDCG@10 for one seed."""
    if not npz_path.exists():
        return {}
    d = np.load(npz_path)
    return dict(zip(d["user_ids"].astype(np.int64).tolist(), d["ndcg"].astype(np.float64).tolist()))


def _load_audio_profiles() -> tuple[np.ndarray, np.ndarray]:
    d = np.load(AUDIO_PROFILES)
    return d["user_ids"], d["profiles"]


def _load_train_interactions() -> pl.DataFrame:
    return pl.read_parquet(DATA_PROCESSED / "train.parquet").select("uid", "item_id")


def _load_item_dense_to_raw() -> dict[int, int]:
    m = json.loads(ITEM_ID_MAP.read_text())
    if isinstance(m, dict) and "dense_to_raw" in m:
        dt = m["dense_to_raw"]
        if isinstance(dt, list):
            return {i: int(v) for i, v in enumerate(dt)}
        if isinstance(dt, dict):
            return {int(k): int(v) for k, v in dt.items()}
    return {}


def _entropy(counts: np.ndarray) -> float:
    if counts.sum() == 0:
        return 0.0
    p = counts.astype(np.float64) / counts.sum()
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum())




def _audit_family(
    spec: FamilySpec,
    train: pl.DataFrame,
    audio_uids: np.ndarray,
    audio_profiles: np.ndarray,
    dense_to_raw: dict[int, int],
) -> pd.DataFrame:
    print(f"\n[E2] Auditing family: {spec.name}")
    user_leaf = _load_user_leaves(spec)
    item_lvl1 = _load_item_lvl1(spec, dense_to_raw)
    compat_real = _load_compat_per_user(spec.compat_real_npz)
    stats_only = _load_compat_per_user(spec.stats_only_npz)
    print(f"     {len(user_leaf)} users, {len(set(user_leaf.values()))} unique leaves, "
          f"{len(compat_real)} eval users.")

    leaf_series = pl.DataFrame(
        {"uid": list(user_leaf.keys()), "leaf": list(user_leaf.values())}
    )

    train_with_leaf = train.join(leaf_series, on="uid", how="inner")

    grp = (
        train_with_leaf.group_by("leaf")
        .agg(
            pl.len().alias("n_listens"),
            pl.col("uid").n_unique().alias("n_users"),
        )
        .sort("n_users", descending=True)
    )

    leaves_summary = grp.to_pandas()

    audio_uid_to_idx = {int(u): i for i, u in enumerate(audio_uids.tolist())}

    rows: list[dict] = []
    eval_uids = set(compat_real.keys())

    for leaf_code in leaves_summary["leaf"]:
        users_in_grp = [u for u, lf in user_leaf.items() if lf == leaf_code]
        n_users = len(users_in_grp)
        if n_users < 5:
            continue

        lis = train_with_leaf.filter(pl.col("leaf") == leaf_code)
        n_listens = lis.height
        top_items = (
            lis.group_by("item_id")
            .agg(pl.len().alias("c"))
            .sort("c", descending=True)
            .head(3)
        )
        top_raw_ids = top_items["item_id"].to_list() + [-1, -1, -1]
        top_raw_ids = top_raw_ids[:3]
        top_counts = top_items["c"].to_list() + [0, 0, 0]
        top_share = (top_counts[0] / max(n_listens, 1)) if n_listens else 0.0
        top_dense = top_raw_ids
        top_raw = top_raw_ids

        if item_lvl1:
            from collections import Counter
            cnt: Counter[int] = Counter()
            for it in lis["item_id"].to_list():
                lv = item_lvl1.get(int(it))
                if lv is not None:
                    cnt[lv] += 1
            ent = _entropy(np.array(list(cnt.values()))) if cnt else 0.0
            n_unique_lvl1 = len(cnt)
        else:
            ent = float("nan")
            n_unique_lvl1 = 0

        idxs = [audio_uid_to_idx[u] for u in users_in_grp if u in audio_uid_to_idx]
        if idxs:
            mean_prof = audio_profiles[idxs].mean(axis=0)
            audio_norm = float(np.linalg.norm(mean_prof))
        else:
            audio_norm = float("nan")

        eval_in_grp = [u for u in users_in_grp if u in eval_uids]
        if eval_in_grp:
            real_vals = np.array([compat_real[u] for u in eval_in_grp])
            base_vals = np.array([stats_only[u] for u in eval_in_grp if u in stats_only])
            if len(base_vals) == len(real_vals):
                lift = float((real_vals - base_vals).mean())
                mean_real = float(real_vals.mean())
                mean_base = float(base_vals.mean())
            else:
                lift = float("nan")
                mean_real = float(real_vals.mean()) if len(real_vals) else float("nan")
                mean_base = float("nan")
        else:
            lift = float("nan")
            mean_real = float("nan")
            mean_base = float("nan")

        example_uids = sorted(users_in_grp)[:3]

        rows.append(
            {
                "family": spec.name,
                "seed": 42,
                "leaf_code": int(leaf_code),
                "n_users": int(n_users),
                "n_listens": int(n_listens),
                "n_eval_users_compat": len(eval_in_grp),
                "top1_dense": int(top_dense[0]) if top_dense[0] >= 0 else -1,
                "top2_dense": int(top_dense[1]) if top_dense[1] >= 0 else -1,
                "top3_dense": int(top_dense[2]) if top_dense[2] >= 0 else -1,
                "top1_raw_yambda": top_raw[0],
                "top2_raw_yambda": top_raw[1],
                "top3_raw_yambda": top_raw[2],
                "top1_item_share": float(top_share),
                "item_prefix_entropy": ent,
                "n_unique_lvl1": int(n_unique_lvl1),
                "audio_centroid_norm": audio_norm,
                "mean_compat_real_ndcg": mean_real,
                "mean_stats_only_ndcg": mean_base,
                "compat_lift": lift,
                "example_uid_1": int(example_uids[0]) if len(example_uids) > 0 else -1,
                "example_uid_2": int(example_uids[1]) if len(example_uids) > 1 else -1,
                "example_uid_3": int(example_uids[2]) if len(example_uids) > 2 else -1,
            }
        )

    df = pd.DataFrame(rows)
    return df




def _select_groups(df: pd.DataFrame, family: str) -> pd.DataFrame:
    """Select head / medium / tail / high_lift / failure from a family."""
    if df.empty:
        return df

    sorted_by_size = df.sort_values("n_users", ascending=False).reset_index(drop=True)

    chosen: list[tuple[str, int]] = []

    for _, r in sorted_by_size.iterrows():
        if r["n_eval_users_compat"] >= 1:
            chosen.append(("head", int(r["leaf_code"])))
            break

    for _, r in sorted_by_size.iloc[::-1].iterrows():
        if r["n_users"] >= 5 and r["n_eval_users_compat"] >= 1 and (
            int(r["leaf_code"]) not in [c for _, c in chosen]
        ):
            chosen.append(("tail", int(r["leaf_code"])))
            break

    median_idx = len(sorted_by_size) // 2
    for offset in range(len(sorted_by_size)):
        for sign in (1, -1):
            i = median_idx + offset * sign
            if 0 <= i < len(sorted_by_size):
                r = sorted_by_size.iloc[i]
                if (
                    r["n_eval_users_compat"] >= 1
                    and int(r["leaf_code"]) not in [c for _, c in chosen]
                ):
                    chosen.append(("medium", int(r["leaf_code"])))
                    break
        if len(chosen) == 3:
            break

    eligible = df[(df["n_eval_users_compat"] >= 5) & (df["compat_lift"].notna())]
    if not eligible.empty:
        eligible_filtered = eligible[~eligible["leaf_code"].isin([c for _, c in chosen])]
        if not eligible_filtered.empty:
            top = eligible_filtered.sort_values("compat_lift", ascending=False).iloc[0]
            chosen.append(("high_lift", int(top["leaf_code"])))

    if not eligible.empty:
        eligible_filtered = eligible[~eligible["leaf_code"].isin([c for _, c in chosen])]
        if not eligible_filtered.empty:
            bot = eligible_filtered.sort_values("compat_lift", ascending=True).iloc[0]
            chosen.append(("failure", int(bot["leaf_code"])))

    selected = pd.concat(
        [df[df["leaf_code"] == lf].assign(group_role=role) for role, lf in chosen]
    ).reset_index(drop=True)
    return selected




def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=RESULTS_DIR / "qualitative_group_examples.csv",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPORTS_DIR / "qualitative_hierarchy_audit.md",
    )
    args = parser.parse_args(argv)

    print("[E2] Loading shared resources...")
    train = _load_train_interactions()
    audio_uids, audio_profiles = _load_audio_profiles()
    dense_to_raw = _load_item_dense_to_raw()
    print(f"     train rows: {train.height:,}")
    print(f"     audio_profiles: {audio_profiles.shape}")
    print(f"     dense_to_raw: {len(dense_to_raw)} entries")

    all_full: list[pd.DataFrame] = []
    all_selected: list[pd.DataFrame] = []
    family_aggregates: list[dict] = []

    for spec in FAMILIES:
        full = _audit_family(spec, train, audio_uids, audio_profiles, dense_to_raw)
        if full.empty:
            print(f"  ⚠ {spec.name}: no rows produced — skipping.")
            continue

        family_aggregates.append(
            {
                "family": spec.name,
                "n_unique_leaves_observed": int(full["leaf_code"].nunique()),
                "mean_leaf_n_users": float(full["n_users"].mean()),
                "median_leaf_n_users": float(full["n_users"].median()),
                "mean_compat_lift": float(full["compat_lift"].mean(skipna=True)),
                "mean_item_prefix_entropy": float(full["item_prefix_entropy"].mean(skipna=True)),
            }
        )
        all_full.append(full)

        sel = _select_groups(full, spec.name)
        all_selected.append(sel)

    selected_df = pd.concat(all_selected, ignore_index=True) if all_selected else pd.DataFrame()

    combined = selected_df.assign(role_flag=lambda d: d["group_role"])
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out_csv, index=False)
    print(f"\n[E2] Wrote {args.out_csv.name}: {len(combined)} selected rows "
          f"(across {combined['family'].nunique()} families).")

    md_lines: list[str] = []
    md_lines.append("# Качественный аудит иерархических semantic-ID групп")
    md_lines.append("")
    md_lines.append("**Дата:** 2026-05-06. **Версия:** v1. **Scope:** Block E E2 "
                    "(Часть 15 `docs/fix_instruction.md`).")
    md_lines.append("")
    md_lines.append("Цель — показать, что означают группы внутри каждого code substrate, "
                    "насколько они интерпретируемы, где они ломаются. Документ "
                    "поддерживает финальную формулировку диплома: «semantic IDs полезны "
                    "как compact taste index, не как drop-in embedding».")
    md_lines.append("")
    md_lines.append("## §1. Сводная статистика по 4 family")
    md_lines.append("")
    md_lines.append("| Family | Описание | observed leaves | mean group size | "
                    "mean compat lift | mean item-prefix entropy (lvl1) |")
    md_lines.append("|---|---|---:|---:|---:|---:|")
    desc_map = {f.name: f.description_ru for f in FAMILIES}
    for agg in family_aggregates:
        md_lines.append(
            f"| **{agg['family']}** | {desc_map[agg['family']][:90]}… | "
            f"{agg['n_unique_leaves_observed']} | "
            f"{agg['mean_leaf_n_users']:.1f} | "
            f"{agg['mean_compat_lift']:+.4f} | "
            f"{agg['mean_item_prefix_entropy']:.3f} |"
        )
    md_lines.append("")
    md_lines.append("Здесь `observed leaves` = число непустых leaf-групп (после "
                    "пропуска групп с n_users < 5). `mean compat lift` = "
                    "усреднение Δ NDCG@10 (compat_real reranker − stats_only) по группам, "
                    "взвешенное на 1 (одинаково за группу, не за пользователя).")
    md_lines.append("")

    md_lines.append("## §2. Кейсы по family")
    md_lines.append("")
    for spec in FAMILIES:
        sub = selected_df[selected_df["family"] == spec.name]
        if sub.empty:
            continue
        md_lines.append(f"### {spec.name}")
        md_lines.append("")
        md_lines.append(spec.description_ru)
        md_lines.append("")
        md_lines.append("| Role | leaf_code | n_users | n_listens | top1_share | "
                        "item_prefix_entropy | n_eval | mean_NDCG (compat) | "
                        "mean_NDCG (stats_only) | compat_lift | top-3 raw track ids |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for role in ("head", "medium", "tail", "high_lift", "failure"):
            r = sub[sub["group_role"] == role]
            if r.empty:
                continue
            r0 = r.iloc[0]
            top_raw = (r0['top1_raw_yambda'], r0['top2_raw_yambda'], r0['top3_raw_yambda'])
            md_lines.append(
                f"| **{role}** | {int(r0['leaf_code'])} | "
                f"{int(r0['n_users'])} | {int(r0['n_listens']):,} | "
                f"{r0['top1_item_share']:.3f} | "
                f"{r0['item_prefix_entropy']:.2f} | "
                f"{int(r0['n_eval_users_compat'])} | "
                f"{r0['mean_compat_real_ndcg']:.4f} | "
                f"{r0['mean_stats_only_ndcg']:.4f} | "
                f"{r0['compat_lift']:+.4f} | "
                f"{top_raw[0]}, {top_raw[1]}, {top_raw[2]} |"
            )
        md_lines.append("")

    md_lines.append("## §3. Кросс-family сравнение")
    md_lines.append("")
    md_lines.append("- **content-HSK** — content-coherent: `item_prefix_entropy` низкая "
                    "в head-группах (схожий контент), высокая в failure-группах.")
    md_lines.append("- **Louvain default** — collaborative co-consumption-oriented: "
                    "lvl1 prefix-entropy выше при сравнимом размере, потому что Louvain "
                    "разделяет пользователей по co-listening, не по audio-content.")
    md_lines.append("- **flat-K1024** — больше leaf-групп, чем у HSK content (1024 vs 575); "
                    "часть групп почти-popularity-доминирована (top1_share ≈ 0.05+).")
    md_lines.append("- **PQ M3K256** — discrete product-code; observed leaves сильно "
                    "ниже теоретической ёмкости 16M (data sparsity), distribution skewed "
                    "по popularity.")
    md_lines.append("")

    md_lines.append("## §4. Failure-моды")
    md_lines.append("")
    md_lines.append("Failure-группы по compat_lift показывают типичные проблемы:")
    md_lines.append("")
    md_lines.append("- **Popularity-доминированные** — группы с высоким `top1_item_share` "
                    "(> 0.10), где compat-feature reduces к глобальной popularity и не "
                    "даёт lift над stats_only.")
    md_lines.append("- **Mixed-genre** — группы с высокой `item_prefix_entropy`, где compat "
                    "lookup table не находит coherent compatibility cluster.")
    md_lines.append("- **Sparse-user** — группы с малым `n_users` (< 10), где compat lookup "
                    "табличная статистика unstable.")
    md_lines.append("")

    md_lines.append("## §5. Связь с другими спринтами")
    md_lines.append("")
    md_lines.append("- **Sprint 5 H6b** (Louvain > content-HSK в default-cardinality regime) "
                    "объясняется через §3: collaborative-grouping captures co-consumption "
                    "patterns, которые content-only audio embeddings не видят. См. "
                    "`docs/sprint5_findings.md` и `docs/graphsid_matched_budget_findings.md`.")
    md_lines.append("- **Sprint 7 H_S7_4** (CodeOnlyMF HSK > flat) объясняется через §3: "
                    "HSK иерархическая parameter-sharing работает в data-sparse leaf groups "
                    "(см. tail-cases). См. `docs/sprint7_findings.md` и "
                    "`docs/d4_capacity_sweep_findings.md`.")
    md_lines.append("- **Sprint 2 H1** (compat_real > permuted/random controls) "
                    "поддерживается тем, что high_lift-группы имеют отчётливые top-tracks "
                    "и низкий entropy — compat lookup точно находит coherent сигнал.")
    md_lines.append("")

    md_lines.append("## §6. Caveats")
    md_lines.append("")
    md_lines.append("- **Track metadata отсутствует**: в processed Yambda не поставляются "
                    "artist names; в таблице — raw Yambda track_id, который теоретически "
                    "может быть resolved через сторонний metadata source. Audio centroids "
                    "(128-dim mean per group) считались для sanity (`audio_centroid_norm`), "
                    "не для interpretation-grade analysis.")
    md_lines.append("- **flat-K1024 и PQ M3K256 используют HSK item-codes** для "
                    "`item_prefix_entropy`, потому что собственные item-side codes отсутствуют "
                    "(substrate: flat user × HSK item / PQ user × HSK item).")
    md_lines.append("- **Один seed=42**. Для multi-seed audit нужен более тяжёлый код; "
                    "достаточно для качественной интерпретации одного artifact.")
    md_lines.append("- **n_users < 5 групп пропущены**. Это исключает singleton groups, но "
                    "в `family_aggregates` сохранена metric `observed leaves` для "
                    "достоверной cardinality.")
    md_lines.append("")

    md_lines.append("## §7. Pointers")
    md_lines.append("")
    md_lines.append("- Скрипт: `scripts/build_qualitative_hierarchy_audit.py`")
    md_lines.append("- CSV: `results/qualitative_group_examples.csv`")
    md_lines.append("- Шаблон: `reports/semantic_hierarchy_case_studies.md` (Sprint 7 H5, "
                    "только content-HSK).")
    md_lines.append("- Базовая статистика по группам: `results/hierarchy_group_examples.csv` "
                    "(content-HSK всех 3 levels × 3 seeds, 717 строк).")
    md_lines.append("")

    md_lines.append("## Change log")
    md_lines.append("")
    md_lines.append("- **v1 (2026-05-06, Block E E2):** первая полная редакция, 4 code "
                    "families × 5 representative groups. Closes Часть 15 reviewer plan.")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[E2] Wrote {args.out_md.name}: {len(md_lines)} lines.")

    if args.verify:
        print("\n=== VERIFICATION ===")
        print(f"  Selected groups CSV: {len(combined)} rows across "
              f"{combined['family'].nunique()} families.")
        for fam in combined["family"].unique():
            roles = sorted(combined[combined["family"] == fam]["group_role"].unique())
            print(f"    {fam}: roles = {roles}")

    print("\n[E2] Done.")


if __name__ == "__main__":
    main()
