"""Aggregate fusion runs into per-experiment and summary CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.paths import RESULTS_DIR, SAVED_DIR  # noqa: E402
from src.utils.aggregator import aggregate_seeds, write_results_csv  # noqa: E402


def _collect_variant(
    run_slug_template: str,
    display_name: str,
    seeds: list[int],
) -> pd.DataFrame:
    """``run_slug_template`` contains ``{seed}``; expands and filters existing runs."""
    run_dirs = [SAVED_DIR / run_slug_template.format(seed=s) for s in seeds]
    existing = [d for d in run_dirs if (d / "metrics.json").exists()]
    missing = [d for d in run_dirs if not (d / "metrics.json").exists()]
    if missing:
        print(f"[warn] {display_name}: missing {[d.name for d in missing]}")
    if not existing:
        return pd.DataFrame()
    return aggregate_seeds(existing, model_name=display_name)


VARIANTS_3_1 = [
    ("fusion_3_1_real_seed{seed}",       "Fusion-3.1 learnable (real)",     "results/exp_3_1_real.csv"),
    ("fusion_3_1_permuted_seed{seed}",   "Fusion-3.1 learnable (permuted)", "results/exp_3_1_permuted.csv"),
    ("fusion_3_1_pca_k12_seed{seed}",    "Fusion-3.1 PCA k=12 (control)",   "results/exp_3_1_pca.csv"),
]

VARIANTS_3_2 = [
    ("fusion_3_2_seed{seed}",                 "Fusion-3.2 frozen RQ-VAE z_q",        "results/exp_3_2.csv"),
    ("fusion_3_2_joint_seed{seed}",           "Fusion-3.2 joint RQ-VAE z_q",         "results/exp_3_2_joint.csv"),
    ("fusion_3_2_residual_seed{seed}",        "Fusion-3.2 residual RQ-VAE z_q",      "results/exp_3_2_residual.csv"),
    ("rqvae_joint_unfrozen_seed{seed}",       "Joint unfrozen λ=1.0 (backbone+codes)", "results/exp_joint_unfrozen.csv"),
    ("rqvae_joint_unfrozen_lr0_1_seed{seed}", "Joint unfrozen λ=0.1 (backbone+codes)", "results/exp_joint_unfrozen_lr01.csv"),
    ("rqvae_joint_unfrozen_lr10_0_seed{seed}","Joint unfrozen λ=10.0 (backbone+codes)","results/exp_joint_unfrozen_lr10.csv"),
    ("sasrec_id_ft_seed{seed}",               "SASRec-ID fine-tune (no codes)",        "results/exp_sasrec_id_ft.csv"),
]

VARIANTS_WD_FIX = [
    ("fusion_3_1_codewd0_real_seed{seed}",      "Fusion-3.1 codewd0 (real)",      "results/exp_3_1_wd_fix_real.csv"),
    ("fusion_3_1_codewd0_permuted_seed{seed}",  "Fusion-3.1 codewd0 (permuted)",  "results/exp_3_1_wd_fix_permuted.csv"),
    ("fusion_3_1_codewd1e-2_real_seed{seed}",   "Fusion-3.1 codewd1e-2 (real)",   "results/exp_3_1_wd_fix_legacy.csv"),
]

VARIANTS_FUSION_MODES = [
    ("fusion_3_1_film_real_seed{seed}",      "Fusion-3.1 film (real)",      "results/exp_3_1_modes_film_real.csv"),
    ("fusion_3_1_film_permuted_seed{seed}",  "Fusion-3.1 film (permuted)",  "results/exp_3_1_modes_film_permuted.csv"),
    ("fusion_3_1_gated_real_seed{seed}",     "Fusion-3.1 gated (real)",     "results/exp_3_1_modes_gated_real.csv"),
    ("fusion_3_1_gated_permuted_seed{seed}", "Fusion-3.1 gated (permuted)", "results/exp_3_1_modes_gated_permuted.csv"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--include-sasrec",
        action="store_true",
        help="Include SASRec-ID baseline rows in the combined summary CSV.",
    )
    parser.add_argument(
        "--wd-fix-runs",
        action="store_true",
        help=(
            "Aggregate Sprint Fusion-WD-Fix runs (fusion_3_1_codewd0_* и "
            "fusion_3_1_codewd1e-2_*) вместо Sprint 1 §3.1 / §3.2. "
            "Combined output → results/exp_3_1_wd_fix.csv (НЕ перезаписывает "
            "Sprint 1 baseline results/exp_3_1.csv)."
        ),
    )
    parser.add_argument(
        "--modes-runs",
        action="store_true",
        help=(
            "Aggregate Sprint Fusion-Modes runs (fusion_3_1_film_* и "
            "fusion_3_1_gated_*) вместо Sprint 1 §3.1 / §3.2 или Sprint "
            "Fusion-WD-Fix. Combined output → results/exp_3_1_modes.csv "
            "(НЕ перезаписывает Sprint 1 / WD-Fix CSV)."
        ),
    )
    args = parser.parse_args()

    if args.wd_fix_runs:
        wd_frames: list[pd.DataFrame] = []
        for slug, name, out_path in VARIANTS_WD_FIX:
            frame = _collect_variant(slug, name, args.seeds)
            if frame.empty:
                continue
            write_results_csv(RESULTS_DIR / Path(out_path).name, [frame])
            wd_frames.append(frame)

        sasrec_frame = pd.DataFrame()
        if args.include_sasrec:
            sasrec_frame = _collect_variant(
                "sasrec_id_seed{seed}", "SASRec-ID (baseline)", args.seeds
            )

        frames = list(wd_frames)
        if not sasrec_frame.empty:
            frames = [sasrec_frame, *frames]

        if not frames:
            print("no Sprint Fusion-WD-Fix runs to aggregate")
            return

        combined_path = RESULTS_DIR / "exp_3_1_wd_fix.csv"
        write_results_csv(combined_path, frames)
        print(f"wrote {combined_path}")

        df = pd.read_csv(combined_path)
        cols = [
            "model", "n_runs",
            "test/recall/10_mean", "test/recall/10_std",
            "test/ndcg/10_mean",   "test/ndcg/10_std",
            "test/hitrate/10_mean",
            "test/recall/100_mean",
            "test/coverage/100_mean",
        ]
        present = [c for c in cols if c in df.columns]
        print(df[present].to_string(index=False))
        return

    if args.modes_runs:
        modes_frames: list[pd.DataFrame] = []
        for slug, name, out_path in VARIANTS_FUSION_MODES:
            frame = _collect_variant(slug, name, args.seeds)
            if frame.empty:
                continue
            write_results_csv(RESULTS_DIR / Path(out_path).name, [frame])
            modes_frames.append(frame)

        sasrec_frame = pd.DataFrame()
        if args.include_sasrec:
            sasrec_frame = _collect_variant(
                "sasrec_id_seed{seed}", "SASRec-ID (baseline)", args.seeds
            )

        frames = list(modes_frames)
        if not sasrec_frame.empty:
            frames = [sasrec_frame, *frames]

        if not frames:
            print("no Sprint Fusion-Modes runs to aggregate")
            return

        combined_path = RESULTS_DIR / "exp_3_1_modes.csv"
        write_results_csv(combined_path, frames)
        print(f"wrote {combined_path}")

        df = pd.read_csv(combined_path)
        cols = [
            "model", "n_runs",
            "test/recall/10_mean", "test/recall/10_std",
            "test/ndcg/10_mean",   "test/ndcg/10_std",
            "test/hitrate/10_mean",
            "test/recall/100_mean",
            "test/coverage/100_mean",
        ]
        present = [c for c in cols if c in df.columns]
        print(df[present].to_string(index=False))
        return

    frames_3_1: list[pd.DataFrame] = []
    for slug, name, out_path in VARIANTS_3_1:
        frame = _collect_variant(slug, name, args.seeds)
        if frame.empty:
            continue
        write_results_csv(RESULTS_DIR / Path(out_path).name, [frame])
        frames_3_1.append(frame)

    frames_3_2: list[pd.DataFrame] = []
    for slug, name, out_path in VARIANTS_3_2:
        frame = _collect_variant(slug, name, args.seeds)
        if frame.empty:
            continue
        write_results_csv(RESULTS_DIR / Path(out_path).name, [frame])
        frames_3_2.append(frame)

    sasrec_frame = pd.DataFrame()
    if args.include_sasrec:
        sasrec_frame = _collect_variant(
            "sasrec_id_seed{seed}", "SASRec-ID (baseline)", args.seeds
        )

    frames = list(frames_3_1) + list(frames_3_2)
    if not sasrec_frame.empty:
        frames = [sasrec_frame, *frames]

    if not frames:
        print("no fusion runs to aggregate")
        return

    combined_path = RESULTS_DIR / "exp_3_1.csv"
    write_results_csv(combined_path, frames)
    print(f"wrote {combined_path}")

    df = pd.read_csv(combined_path)
    cols = [
        "model", "n_runs",
        "test/recall/10_mean", "test/recall/10_std",
        "test/ndcg/10_mean",   "test/ndcg/10_std",
        "test/hitrate/10_mean",
        "test/recall/100_mean",
        "test/coverage/100_mean",
    ]
    present = [c for c in cols if c in df.columns]
    print(df[present].to_string(index=False))


if __name__ == "__main__":
    main()
