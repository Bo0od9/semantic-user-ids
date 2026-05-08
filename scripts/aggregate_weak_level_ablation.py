"""Aggregate weak-MF code-level ablation runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.utils.aggregator import aggregate_seeds  # noqa: E402

ARCHS = ["bprmf", "fpmc"]
VARIANTS = ["real", "permuted_uidstable"]
HSK_LEVELS = [1, 2, 3]
RQ_LEVELS = [1, 2, 3, 4]


def _hsk_template(arch: str, level: int, variant: str) -> str:
    if level == 3:
        return f"weak_{arch}_learnable_{variant}_seed{{seed}}"
    return f"weak_{arch}_hsk_lvl{level}_{variant}_seed{{seed}}"


def _rqvae_template(arch: str, level: int, variant: str) -> str:
    if level == 4:
        return f"weak_rqvae_{arch}_learnable_{variant}_seed{{seed}}"
    return f"weak_rqvae_{arch}_lvl{level}_{variant}_seed{{seed}}"


def _collect(template: str, name: str, seeds: list[int]) -> pd.DataFrame | None:
    dirs = [SAVED_DIR / template.format(seed=s) for s in seeds]
    have = [d for d in dirs if (d / "metrics.json").exists()]
    if len(have) < len(dirs):
        missing = [d.name for d in dirs if d not in have]
        print(f"[warn] {name}: missing {missing}")
    if not have:
        return None
    return aggregate_seeds(have, model_name=name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--output", type=Path, default=RESULTS_DIR / "weak_level_ablation.csv")
    args = ap.parse_args()

    rows: list[dict[str, object]] = []
    sources = [
        ("hsk", HSK_LEVELS, _hsk_template),
        ("rqvae", RQ_LEVELS, _rqvae_template),
    ]
    for source, levels, tmpl_fn in sources:
        for arch in ARCHS:
            for level in levels:
                for variant in VARIANTS:
                    template = tmpl_fn(arch, level, variant)
                    name = f"{arch} {source} lvl{level} {variant}"
                    agg = _collect(template, name, args.seeds)
                    if agg is None or agg.empty:
                        continue
                    row = agg.iloc[0].to_dict()
                    row["arch"] = arch
                    row["source"] = source
                    row["level"] = level
                    row["variant"] = variant
                    rows.append(row)

    if not rows:
        print("nothing aggregated")
        return

    df = pd.DataFrame(rows)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")

    pretty_cols = [
        "arch", "source", "level", "variant",
        "test/ndcg/10_mean", "test/ndcg/10_std",
        "test/recall/10_mean",
        "test/coverage/100_mean",
        "n_runs",
    ]
    present = [c for c in pretty_cols if c in df.columns]
    df_sorted = df.sort_values(["source", "arch", "level", "variant"])
    print(df_sorted[present].to_string(index=False))


if __name__ == "__main__":
    main()
