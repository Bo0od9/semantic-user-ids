"""User segment definitions for segment / tail / diversity analysis."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import polars as pl




def history_length(train: pl.DataFrame) -> pd.Series:
    """``count(items) per uid`` over the train interactions table."""
    out = train.group_by("uid").agg(pl.len().alias("history_length"))
    s = pd.Series(
        out["history_length"].to_numpy(),
        index=out["uid"].to_numpy(),
        name="history_length",
    )
    s.index.name = "uid"
    return s.sort_index()


def _distinct_pop(train: pl.DataFrame) -> pd.Series:
    """``distinct user count per item_id`` over the train table."""
    out = train.group_by("item_id").agg(pl.col("uid").n_unique().alias("distinct_pop"))
    return pd.Series(
        out["distinct_pop"].to_numpy(),
        index=out["item_id"].to_numpy(),
        name="distinct_pop",
    ).sort_index()


def mainstreamness(train: pl.DataFrame, distinct_pop: pd.Series | None = None) -> pd.Series:
    """``mean log10(distinct_pop[item] + 1)`` over train history events per uid."""
    if distinct_pop is None:
        distinct_pop = _distinct_pop(train)
    pop_df = pl.DataFrame(
        {
            "item_id": distinct_pop.index.to_numpy(),
            "distinct_pop": distinct_pop.to_numpy(),
        }
    )
    joined = train.join(pop_df, on="item_id", how="left").with_columns(
        (pl.col("distinct_pop").fill_null(0) + 1).log10().alias("log_pop")
    )
    out = joined.group_by("uid").agg(pl.col("log_pop").mean().alias("mainstreamness"))
    return pd.Series(
        out["mainstreamness"].to_numpy(),
        index=out["uid"].to_numpy(),
        name="mainstreamness",
    ).sort_index()


def tailness(
    train: pl.DataFrame,
    is_tail_item: Mapping[int, bool] | pd.Series,
) -> pd.Series:
    """Fraction of train listen events on tail items per uid."""
    if isinstance(is_tail_item, pd.Series):
        item_ids = is_tail_item.index.to_numpy()
        flags = is_tail_item.to_numpy().astype(bool)
    else:
        item_ids = np.asarray(list(is_tail_item.keys()))
        flags = np.asarray(list(is_tail_item.values())).astype(bool)
    tail_df = pl.DataFrame({"item_id": item_ids, "is_tail": flags})
    joined = train.join(tail_df, on="item_id", how="left").with_columns(
        pl.col("is_tail").fill_null(False).cast(pl.Float64).alias("tail_f")
    )
    out = joined.group_by("uid").agg(pl.col("tail_f").mean().alias("tailness"))
    return pd.Series(
        out["tailness"].to_numpy(),
        index=out["uid"].to_numpy(),
        name="tailness",
    ).sort_index()


def repeatness(train: pl.DataFrame) -> pd.Series:
    """``1 - n_distinct_items / n_listens`` per uid."""
    out = train.group_by("uid").agg(
        [
            pl.len().alias("n_listens"),
            pl.col("item_id").n_unique().alias("n_distinct"),
        ]
    ).with_columns(
        (1.0 - pl.col("n_distinct").cast(pl.Float64) / pl.col("n_listens")).alias("repeatness")
    )
    return pd.Series(
        out["repeatness"].to_numpy(),
        index=out["uid"].to_numpy(),
        name="repeatness",
    ).sort_index()


def taste_entropy(
    train: pl.DataFrame,
    item_codes_lvl1: Mapping[int, int] | pd.Series,
) -> pd.Series:
    """Shannon entropy (bits) over level-1 item codes in distinct train history."""
    if isinstance(item_codes_lvl1, pd.Series):
        item_ids = item_codes_lvl1.index.to_numpy()
        codes = item_codes_lvl1.to_numpy().astype(np.int64)
    else:
        item_ids = np.asarray(list(item_codes_lvl1.keys()))
        codes = np.asarray(list(item_codes_lvl1.values()), dtype=np.int64)
    code_df = pl.DataFrame({"item_id": item_ids, "code_lvl1": codes})
    distinct = train.unique(subset=["uid", "item_id"]).join(code_df, on="item_id", how="inner")
    counts = distinct.group_by(["uid", "code_lvl1"]).len().rename({"len": "c"})

    rows: list[tuple[int, float]] = []
    for uid, sub in counts.group_by("uid", maintain_order=False):
        c = sub["c"].to_numpy().astype(np.float64)
        total = c.sum()
        if total <= 0:
            ent = 0.0
        else:
            p = c / total
            ent = float(-(p * np.log2(p + 1e-12)).sum())
        if isinstance(uid, tuple):
            uid = uid[0]
        rows.append((int(uid), ent))

    if not rows:
        return pd.Series(dtype=np.float64, name="taste_entropy")
    uids = np.array([r[0] for r in rows])
    ents = np.array([r[1] for r in rows])
    return pd.Series(ents, index=uids, name="taste_entropy").sort_index()


def semantic_stability_lvl1(
    train_codes: np.ndarray,
    test_codes: np.ndarray,
    train_user_ids: np.ndarray,
    test_user_ids: np.ndarray,
) -> pd.Series:
    """Binary level-1 HSK code agreement between train and test user codes."""
    train_codes = np.asarray(train_codes)
    test_codes = np.asarray(test_codes)
    train_user_ids = np.asarray(train_user_ids).astype(np.int64)
    test_user_ids = np.asarray(test_user_ids).astype(np.int64)
    if train_codes.ndim != 2 or test_codes.ndim != 2:
        raise ValueError("Codes arrays must be 2D (n_users, D).")
    if train_codes.shape[0] != train_user_ids.shape[0]:
        raise ValueError("train_codes/train_user_ids length mismatch")
    if test_codes.shape[0] != test_user_ids.shape[0]:
        raise ValueError("test_codes/test_user_ids length mismatch")

    train_lvl1 = pd.Series(train_codes[:, 0], index=train_user_ids, name="train_lvl1")
    test_lvl1 = pd.Series(test_codes[:, 0], index=test_user_ids, name="test_lvl1")
    common = train_lvl1.index.intersection(test_lvl1.index)
    if len(common) == 0:
        raise ValueError("train_user_ids and test_user_ids do not overlap.")
    train_lvl1 = train_lvl1.loc[common]
    test_lvl1 = test_lvl1.loc[common]

    if train_lvl1.nunique() < 2:
        raise ValueError("train_codes level-1 has < 2 distinct values; tokenizer collapsed.")
    if test_lvl1.nunique() < 2:
        raise ValueError("test_codes level-1 has < 2 distinct values; tokenizer collapsed.")

    out = (train_lvl1 == test_lvl1)
    out.name = "semantic_stability_stable"
    out.index.name = "uid"
    return out.sort_index()




@dataclass(frozen=True)
class QuartileEdges:
    """Frozen quartile boundaries and labels for a single segment dimension."""

    name: str
    q25: float
    q75: float
    labels: tuple[str, str, str]
    sizes_train: dict[str, int]

    def assign(self, values: pd.Series) -> pd.Series:
        return assign_segment(values, edges=(self.q25, self.q75), labels=self.labels)


def freeze_quartile_edges(
    values: pd.Series,
    name: str,
    labels: Sequence[str] = ("low", "mid", "high"),
    percentiles: Sequence[float] = (0.25, 0.75),
) -> QuartileEdges:
    """Compute and freeze quartile boundaries from ``values``."""
    if len(labels) != 3:
        raise ValueError("Expected exactly 3 labels (low, mid, high).")
    if len(percentiles) != 2:
        raise ValueError("Expected exactly 2 percentiles (q25, q75).")
    arr = np.asarray(values.to_numpy(), dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    q25, q75 = np.quantile(arr, list(percentiles))
    counts = {
        labels[0]: int((arr < q25).sum()),
        labels[1]: int(((arr >= q25) & (arr < q75)).sum()),
        labels[2]: int((arr >= q75).sum()),
    }
    return QuartileEdges(
        name=name,
        q25=float(q25),
        q75=float(q75),
        labels=tuple(labels),
        sizes_train=counts,
    )


def assign_segment(
    values: pd.Series,
    edges: tuple[float, float],
    labels: Sequence[str],
) -> pd.Series:
    """Bucket ``values`` into 3 labels using ``(q25, q75)`` boundaries."""
    if len(labels) != 3:
        raise ValueError("Expected 3 labels (low, mid, high).")
    q25, q75 = edges
    out = np.full(len(values), labels[1], dtype=object)
    arr = values.to_numpy()
    out[arr < q25] = labels[0]
    out[arr >= q75] = labels[2]
    s = pd.Series(out, index=values.index, name=values.name + "_segment")
    s.index.name = values.index.name or "uid"
    return s




def load_hsk_user_codes(seed: int, codes_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load HSK user codes for the given seed."""
    base = codes_root / f"hskmeans_B16-8-8_m5_seed{seed}"
    if not base.is_dir():
        raise FileNotFoundError(f"HSK codes directory missing: {base}")
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "test"):
        codes = np.load(base / f"{split}_codes.npy")
        uids = np.load(base / f"{split}_user_ids.npy")
        out[split] = (codes, uids)
    return out


def load_hsk_item_codes_lvl1(seed: int, codes_root: Path) -> pd.Series:
    """Load level-1 HSK item codes for ``taste_entropy``."""
    base = codes_root / f"hsk_content_B16-8-8_m5_seed{seed}"
    if not base.is_dir():
        raise FileNotFoundError(f"HSK item codes directory missing: {base}")
    codes = np.load(base / "item_codes.npy")
    item_ids = np.load(base / "item_ids.npy")
    return pd.Series(codes[:, 0].astype(np.int64), index=item_ids, name="code_lvl1")


__all__ = [
    "QuartileEdges",
    "assign_segment",
    "freeze_quartile_edges",
    "history_length",
    "load_hsk_item_codes_lvl1",
    "load_hsk_user_codes",
    "mainstreamness",
    "repeatness",
    "semantic_stability_lvl1",
    "taste_entropy",
    "tailness",
]
