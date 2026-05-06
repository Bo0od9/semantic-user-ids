"""Summary diagnostics for code bit-budgets."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_CODES_DIRS = [
    PROJECT_ROOT / "artifacts" / "user_codes",
    PROJECT_ROOT / "research" / "hskmeans" / "artifacts" / "user_codes",
]
ITEM_CODES_DIRS = [
    PROJECT_ROOT / "artifacts" / "item_codes",
    PROJECT_ROOT / "research" / "hskmeans" / "artifacts" / "item_codes",
]
DEFAULT_OUT = PROJECT_ROOT / "results" / "code_budget_diagnostics.csv"


@dataclass
class CodeFamilyMeta:
    code_family: str
    substrate: str
    seed: int
    depth: int
    branching: list[int]
    nominal_leaf_capacity: int
    token_vocab_total: int
    nominal_bits: int
    nodes_per_level: list[int] = field(default_factory=list)


SEED_RE = re.compile(r"_seed(\d+)$")


BUDGET_MATCH_GROUP: dict[str, str] = {
    "content_HSK_B32-16-8_m3": "graphsid_high_cardinality",
    "louvain_D3": "graphsid_high_cardinality",
    "content_HSK_B16-8-8": "graphsid_low_cardinality",
    "louvain_D3_res0p75": "graphsid_low_cardinality",
}


def parse_seed(name: str) -> int | None:
    m = SEED_RE.search(name)
    return int(m.group(1)) if m else None


def classify_user_dir(name: str) -> tuple[str, str] | None:
    """Return ``(code_family, substrate)`` or None if not classifiable."""
    if name.startswith("hskmeans_B32-16-8_m3"):
        return "HSK_content", "content_HSK_B32-16-8_m3"
    if name.startswith("hskmeans_B16-8-8"):
        return "HSK_content", "content_HSK_B16-8-8"
    if name.startswith("hsk_n2v_user_B16-8-8"):
        return "HSK_n2v", "n2v_HSK_B16-8-8"
    if name.startswith("louvain_user_D3_res0p75"):
        return "Louvain", "louvain_D3_res0p75"
    if name.startswith("louvain_user_D3"):
        return "Louvain", "louvain_D3"
    if name.startswith("flat_kmeans_K"):
        m = re.match(r"flat_kmeans_K(\d+)", name)
        if m:
            return "flat_kmeans", f"flat_kmeans_K{m.group(1)}"
    if name.startswith("pq_M3K256"):
        return "PQ", "pq_M3K256"
    if name.startswith("pca16_kmeans_K"):
        m = re.match(r"pca16_kmeans_K(\d+)", name)
        if m:
            return "PCA_kmeans", f"pca16_kmeans_K{m.group(1)}"
    if name.startswith("rqvae_") or name.startswith("tiger_"):
        return None
    return None


def classify_item_dir(name: str) -> tuple[str, str] | None:
    if name.startswith("hsk_content_B16-8-8"):
        return "HSK_content", "content_HSK_B16-8-8"
    if name.startswith("hsk_n2v_item_B16-8-8"):
        return "HSK_n2v", "n2v_HSK_B16-8-8"
    if name.startswith("louvain_item_D3"):
        return "Louvain", "louvain_D3"
    return None


def derive_meta_from_extraction(
    code_family: str,
    substrate: str,
    seed: int,
    extr: dict,
) -> CodeFamilyMeta:
    """Extract branching/depth/capacity/bits from extraction.json."""
    depth = int(extr.get("D", extr.get("depth", 1)))
    branching_raw = extr.get("branching")
    nodes_per_level: list[int] = extr.get("nodes_per_level", []) or []

    if isinstance(branching_raw, list) and branching_raw:
        branching = [int(b) for b in branching_raw]
    elif "K" in extr:
        K = int(extr["K"])
        if extr.get("tokenizer") == "pq" or extr.get("scheme") == "pq":
            M = int(extr.get("args", {}).get("M") or depth)
            branching = [K] * M
        else:
            branching = [K]
    elif nodes_per_level:
        branching = list(nodes_per_level)
    else:
        branching = [1]

    if code_family in {"HSK_content", "HSK_n2v"}:
        nominal_leaf_capacity = 1
        for b in branching:
            nominal_leaf_capacity *= b
        token_vocab_total = (
            sum(nodes_per_level) if nodes_per_level else nominal_leaf_capacity
        )
    elif code_family == "Louvain":
        nominal_leaf_capacity = int(
            nodes_per_level[-1] if nodes_per_level else branching[-1]
        )
        token_vocab_total = (
            sum(nodes_per_level) if nodes_per_level else nominal_leaf_capacity
        )
    elif code_family == "PQ":
        M = len(branching)
        nominal_leaf_capacity = branching[0] ** M
        token_vocab_total = M * branching[0]
    elif code_family in {"flat_kmeans", "PCA_kmeans"}:
        nominal_leaf_capacity = int(branching[0])
        token_vocab_total = int(branching[0])
    else:
        nominal_leaf_capacity = int(np.prod(branching))
        token_vocab_total = int(sum(branching))

    if "bit_budget" in extr:
        nominal_bits = int(extr["bit_budget"])
    else:
        nominal_bits = sum(int(math.ceil(math.log2(max(b, 2)))) for b in branching)

    return CodeFamilyMeta(
        code_family=code_family,
        substrate=substrate,
        seed=seed,
        depth=depth,
        branching=branching,
        nominal_leaf_capacity=nominal_leaf_capacity,
        token_vocab_total=token_vocab_total,
        nominal_bits=nominal_bits,
        nodes_per_level=nodes_per_level,
    )


def load_codes(dir_path: Path, kind: str) -> np.ndarray | None:
    """Return a 2D ``(n, D)`` codes array. For users — ``train_codes.npy``."""
    if kind == "user":
        f = dir_path / "train_codes.npy"
    else:
        f = dir_path / "item_codes.npy"
    if not f.exists():
        return None
    arr = np.load(f)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def compute_observed(codes: np.ndarray) -> dict:
    """Compute ``observed_leaf_groups`` and ``level{1,2,3}_groups``."""
    n_rows, depth = codes.shape
    if n_rows == 0:
        return {
            "observed_leaf_groups": 0,
            "level1_groups": 0,
            "level2_groups": 0,
            "level3_groups": 0,
            "n_rows": 0,
        }
    full_paths = np.unique(codes, axis=0)
    observed_leaf_groups = int(full_paths.shape[0])

    def _level_unique(level_idx: int) -> int:
        if depth <= level_idx:
            return 0
        return int(np.unique(codes[:, : level_idx + 1], axis=0).shape[0])

    return {
        "observed_leaf_groups": observed_leaf_groups,
        "level1_groups": _level_unique(0),
        "level2_groups": _level_unique(1),
        "level3_groups": _level_unique(2),
        "n_rows": n_rows,
    }


def compute_trainable_params(meta: CodeFamilyMeta, emb_dim: int) -> int:
    """Embedding-table parameters in a downstream model such as CodeOnlyMF."""
    family = meta.code_family
    if family in {"HSK_content", "HSK_n2v", "Louvain"}:
        if meta.nodes_per_level:
            return int(sum(meta.nodes_per_level)) * emb_dim
        return int(np.prod(meta.branching)) * emb_dim
    if family == "PQ":
        M = len(meta.branching)
        K = meta.branching[0]
        return M * K * emb_dim
    if family in {"flat_kmeans", "PCA_kmeans"}:
        return int(meta.branching[0]) * emb_dim
    return int(np.prod(meta.branching)) * emb_dim


def _effective_bits(observed: int) -> int:
    if observed <= 0:
        return 0
    return int(math.ceil(math.log2(max(observed, 2))))


def collect_sided(
    base_dirs: list[Path],
    classifier,
    side: str,
) -> dict[tuple[str, str, int], dict]:
    """Return ``dict[(code_family, substrate, seed)] -> side-specific payload``."""
    out: dict[tuple[str, str, int], dict] = {}
    for base in base_dirs:
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            cls = classifier(child.name)
            if cls is None:
                continue
            seed = parse_seed(child.name)
            if seed is None:
                continue
            extr_path = child / "extraction.json"
            if not extr_path.exists():
                continue
            try:
                extr = json.loads(extr_path.read_text())
            except json.JSONDecodeError:
                continue
            meta = derive_meta_from_extraction(cls[0], cls[1], seed, extr)
            codes = load_codes(child, side)
            if codes is None:
                continue
            obs = compute_observed(codes)
            key = (meta.code_family, meta.substrate, meta.seed)
            out[key] = {
                "meta": meta,
                "observed_leaf_groups": obs["observed_leaf_groups"],
                "level1_groups": obs["level1_groups"],
                "level2_groups": obs["level2_groups"],
                "level3_groups": obs["level3_groups"],
                "n_entities": obs["n_rows"],
                "source_dir": str(child.relative_to(PROJECT_ROOT)),
            }
    return out


def build_wide_rows() -> list[dict]:
    user_data = collect_sided(USER_CODES_DIRS, classify_user_dir, "user")
    item_data = collect_sided(ITEM_CODES_DIRS, classify_item_dir, "item")

    all_keys = sorted(set(user_data) | set(item_data))
    rows: list[dict] = []
    for key in all_keys:
        code_family, substrate, seed = key
        u = user_data.get(key)
        i = item_data.get(key)
        primary = u if u is not None else i
        assert primary is not None
        meta = primary["meta"]
        rows.append(
            {
                "code_family": code_family,
                "substrate": substrate,
                "config_name": f"{substrate}_seed{seed}",
                "seed": seed,
                "depth": meta.depth,
                "branching": "-".join(str(b) for b in meta.branching),
                "nominal_leaf_capacity": meta.nominal_leaf_capacity,
                "nominal_bits": meta.nominal_bits,
                "token_vocab_total": meta.token_vocab_total,
                "observed_user_leaf_groups": (
                    u["observed_leaf_groups"] if u else None
                ),
                "observed_item_leaf_groups": (
                    i["observed_leaf_groups"] if i else None
                ),
                "level1_groups": primary["level1_groups"],
                "level2_groups": primary["level2_groups"],
                "level3_groups": primary["level3_groups"],
                "effective_bits_observed": _effective_bits(
                    primary["observed_leaf_groups"]
                ),
                "n_users": u["n_entities"] if u else None,
                "n_items": i["n_entities"] if i else None,
                "trainable_params_emb_dim_16": compute_trainable_params(meta, 16),
                "trainable_params_emb_dim_32": compute_trainable_params(meta, 32),
                "budget_match_group": BUDGET_MATCH_GROUP.get(substrate, ""),
                "source_user_dir": u["source_dir"] if u else "",
                "source_item_dir": i["source_dir"] if i else "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output CSV path (default: {DEFAULT_OUT.relative_to(PROJECT_ROOT)})",
    )
    args = parser.parse_args()

    rows = build_wide_rows()
    if not rows:
        raise SystemExit("No code artefacts found — check artifacts/ and research/hskmeans/artifacts/.")

    df = pl.DataFrame(rows).sort(["code_family", "substrate", "seed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out)
    print(f"Wrote {df.height} rows to {args.out}")
    print(df.select(
        ["code_family", "substrate", "seed",
         "observed_user_leaf_groups", "observed_item_leaf_groups",
         "nominal_leaf_capacity", "nominal_bits", "budget_match_group"]
    ))


if __name__ == "__main__":
    main()
