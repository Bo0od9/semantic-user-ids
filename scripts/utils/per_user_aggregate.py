"""Per-user aggregation utility for paired significance testing."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def aggregate_per_user_means(
    df: pd.DataFrame,
    cols: Iterable[str] = ("recall@10", "ndcg@10"),
    uid_index_level: str = "uid",
) -> pd.DataFrame:
    """Average ``cols`` across seeds, return DataFrame indexed by uid."""
    cols = list(cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from input df: {missing}")
    if isinstance(df.index, pd.MultiIndex):
        if uid_index_level not in df.index.names:
            raise ValueError(
                f"MultiIndex must contain level {uid_index_level!r}; "
                f"got names={df.index.names}"
            )
        return df[cols].groupby(level=uid_index_level).mean()
    if df.index.name not in (uid_index_level, None):
        raise ValueError(
            f"flat index must be named {uid_index_level!r} or None; "
            f"got {df.index.name!r}"
        )
    out = df[cols].copy()
    out.index = out.index.rename(uid_index_level)
    return out.groupby(level=uid_index_level).mean()
