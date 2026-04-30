"""Readiness diagnostics for D4 K256 semantic user IDs."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_RUN = "sasrec_content_seed42_mean"
SEEDS = (42, 43, 44)
D = 4
K = 256
RESULTS_DIR = REPO_ROOT / "research" / "rkmeans" / "results"
OUT_JSON = RESULTS_DIR / "semantic_id_readiness.json"
OUT_MD = RESULTS_DIR / "semantic_id_readiness.md"
OUT_INTEGRITY = RESULTS_DIR / "semantic_id_readiness_integrity.csv"
OUT_GEOMETRY = RESULTS_DIR / "semantic_id_readiness_geometry.csv"
OUT_PREFIX = RESULTS_DIR / "semantic_id_readiness_prefix.csv"
OUT_STABILITY = RESULTS_DIR / "semantic_id_readiness_stability.csv"


@dataclass(frozen=True)
class Candidate:
    name: str
    run_template: str
    saved_dir: Path
    codes_dir: Path

    def run_name(self, seed: int) -> str:
        return self.run_template.format(seed=seed)


CANDIDATES = (
    Candidate(
        name="rqvae",
        run_template="rqvae_D4_K256_seed{seed}",
        saved_dir=REPO_ROOT / "saved",
        codes_dir=REPO_ROOT / "artifacts" / "user_codes",
    ),
    Candidate(
        name="rkmeans",
        run_template="rkmeans_D4_K256_seed{seed}",
        saved_dir=REPO_ROOT / "research" / "rkmeans" / "saved",
        codes_dir=REPO_ROOT / "research" / "rkmeans" / "artifacts" / "user_codes",
    ),
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_source_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    base = REPO_ROOT / "artifacts" / "user_vectors" / SOURCE_RUN
    vecs = np.load(base / f"{split}_vecs.npy").astype(np.float32, copy=False)
    user_ids = np.load(base / f"{split}_user_ids.npy").astype(np.int64, copy=False)
    return vecs, user_ids


def load_codes(candidate: Candidate, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    run_dir = candidate.codes_dir / candidate.run_name(seed)
    codes = np.load(run_dir / f"{split}_codes.npy").astype(np.int64, copy=False)
    user_ids = np.load(run_dir / f"{split}_user_ids.npy").astype(np.int64, copy=False)
    return codes, user_ids


def normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def prefix_key(row: np.ndarray, k: int) -> tuple[int, ...]:
    return tuple(int(v) for v in row[:k])


def build_groups(codes: np.ndarray, k: int) -> dict[tuple[int, ...], np.ndarray]:
    groups: dict[tuple[int, ...], list[int]] = {}
    for i in range(codes.shape[0]):
        groups.setdefault(prefix_key(codes[i], k), []).append(i)
    return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}


def sample_excluding(
    rng: np.random.Generator,
    n: int,
    size: int,
    exclude: int | None,
) -> np.ndarray:
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    max_size = n - (1 if exclude is not None else 0)
    if size >= max_size:
        out = np.arange(n, dtype=np.int64)
        if exclude is not None:
            out = out[out != exclude]
        return out

    chosen: set[int] = set()
    while len(chosen) < size:
        batch = rng.integers(0, n, size=max(size * 2, 16))
        for x in batch.tolist():
            if exclude is not None and x == exclude:
                continue
            chosen.add(int(x))
            if len(chosen) == size:
                break
    return np.fromiter(chosen, dtype=np.int64, count=size)


def true_top_neighbors(
    query_vecs: np.ndarray,
    train_vecs: np.ndarray,
    query_ids: np.ndarray,
    train_ids: np.ndarray,
    k: int,
) -> np.ndarray:
    q = normalize(query_vecs)
    t = normalize(train_vecs)
    sims = q @ t.T
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_ids)}
    for row, uid in enumerate(query_ids):
        self_idx = train_uid_to_idx.get(int(uid))
        if self_idx is not None:
            sims[row, self_idx] = -np.inf
    part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(part.shape[0])[:, None]
    order = np.argsort(-sims[rows, part], axis=1, kind="stable")
    return part[rows, order].astype(np.int64)


def artifact_integrity_rows() -> list[dict]:
    rows: list[dict] = []
    source_cache = {split: load_source_split(split) for split in ("train", "val", "test")}
    for candidate in CANDIDATES:
        for seed in SEEDS:
            run_name = candidate.run_name(seed)
            analysis_path = candidate.saved_dir / run_name / "analysis.json"
            extraction_path = candidate.codes_dir / run_name / "extraction.json"
            extraction = load_json(extraction_path)
            for split, (_vecs, source_ids) in source_cache.items():
                codes, code_ids = load_codes(candidate, seed, split)
                min_code = int(codes.min()) if codes.size else -1
                max_code = int(codes.max()) if codes.size else -1
                ok = (
                    analysis_path.exists()
                    and codes.ndim == 2
                    and codes.shape[1] == D
                    and codes.shape[0] == source_ids.shape[0]
                    and np.array_equal(code_ids, source_ids)
                    and min_code >= 0
                    and max_code < K
                    and str(extraction.get("source_run")) == SOURCE_RUN
                )
                rows.append(
                    {
                        "tokenizer": candidate.name,
                        "seed": seed,
                        "split": split,
                        "n_users": int(codes.shape[0]),
                        "D": int(codes.shape[1]),
                        "min_code": min_code,
                        "max_code": max_code,
                        "source_run": extraction.get("source_run"),
                        "analysis_exists": analysis_path.exists(),
                        "user_ids_aligned": np.array_equal(code_ids, source_ids),
                        "ok": ok,
                    }
                )
    return rows


def geometry_rows() -> list[dict]:
    rows: list[dict] = []
    for candidate in CANDIDATES:
        for seed in SEEDS:
            run_name = candidate.run_name(seed)
            analysis = load_json(candidate.saved_dir / run_name / "analysis.json")
            for split, body in analysis["splits"].items():
                rec = body["reconstruction"]
                neigh = body.get("neighbor_overlap", {})
                coll = body["collisions"]
                contrib = body["level_contributions"]
                rows.append(
                    {
                        "tokenizer": candidate.name,
                        "seed": seed,
                        "split": split,
                        "recon_mse": rec["recon_mse"],
                        "mean_cos_z_zq": rec["mean_cos_z_zq"],
                        "neighbor_overlap_10": neigh.get("overlap@10", math.nan),
                        "neighbor_overlap_50": neigh.get("overlap@50", math.nan),
                        "unique_ratio": coll["unique_ratio"],
                        "collision_rate": coll["collision_rate"],
                        "energy_captured_ratio": contrib["energy_captured_ratio"],
                    }
                )
    return rows


def prefix_semantic_rows() -> list[dict]:
    rows: list[dict] = []
    train_vecs, train_ids = load_source_split("train")
    train_norm = normalize(train_vecs)
    top_neighbors_cache = {
        split: true_top_neighbors(
            query_vecs=load_source_split(split)[0],
            train_vecs=train_vecs,
            query_ids=load_source_split(split)[1],
            train_ids=train_ids,
            k=50,
        )
        for split in ("val", "test")
    }
    train_uid_to_idx = {int(uid): i for i, uid in enumerate(train_ids)}

    for candidate in CANDIDATES:
        for seed in SEEDS:
            train_codes, train_code_ids = load_codes(candidate, seed, "train")
            assert np.array_equal(train_code_ids, train_ids)
            for split in ("val", "test"):
                query_vecs, query_ids = load_source_split(split)
                query_norm = normalize(query_vecs)
                query_codes, query_code_ids = load_codes(candidate, seed, split)
                assert np.array_equal(query_code_ids, query_ids)
                top50 = top_neighbors_cache[split]
                rng = np.random.default_rng(10_000 + seed * 17 + (0 if candidate.name == "rqvae" else 1))

                for k in range(1, D + 1):
                    groups = build_groups(train_codes, k)
                    non_empty = 0
                    group_sizes: list[int] = []
                    group_cos: list[float] = []
                    random_cos: list[float] = []
                    obs10: list[float] = []
                    exp10: list[float] = []
                    obs50: list[float] = []
                    exp50: list[float] = []

                    for i in range(query_codes.shape[0]):
                        q_uid = int(query_ids[i])
                        self_idx = train_uid_to_idx.get(q_uid)
                        group = groups.get(prefix_key(query_codes[i], k))
                        if group is None:
                            continue
                        if self_idx is not None:
                            group = group[group != self_idx]
                        g = int(group.shape[0])
                        if g == 0:
                            continue

                        non_empty += 1
                        group_sizes.append(g)
                        group_cos.append(float((train_norm[group] @ query_norm[i]).mean()))
                        rand_idx = sample_excluding(rng, train_norm.shape[0], g, self_idx)
                        random_cos.append(float((train_norm[rand_idx] @ query_norm[i]).mean()))

                        top10_set = set(top50[i, :10].tolist())
                        top50_set = set(top50[i, :50].tolist())
                        group_set = set(group.tolist())
                        eligible_n = train_norm.shape[0] - (1 if self_idx is not None else 0)
                        expected = g / max(eligible_n, 1)
                        obs10.append(len(group_set & top10_set) / 10.0)
                        exp10.append(expected)
                        obs50.append(len(group_set & top50_set) / 50.0)
                        exp50.append(expected)

                    n_query = int(query_codes.shape[0])
                    row = {
                        "tokenizer": candidate.name,
                        "seed": seed,
                        "split": split,
                        "prefix_k": k,
                        "coverage": non_empty / n_query,
                        "mean_group_size": float(np.mean(group_sizes)) if group_sizes else 0.0,
                        "median_group_size": float(np.median(group_sizes)) if group_sizes else 0.0,
                        "mean_group_cos": float(np.mean(group_cos)) if group_cos else math.nan,
                        "mean_random_cos": float(np.mean(random_cos)) if random_cos else math.nan,
                        "cos_delta": float(np.mean(group_cos) - np.mean(random_cos)) if group_cos else math.nan,
                        "top10_recall_in_prefix": float(np.mean(obs10)) if obs10 else 0.0,
                        "top10_random_expectation": float(np.mean(exp10)) if exp10 else 0.0,
                        "top10_lift": float(np.mean(obs10) / max(np.mean(exp10), 1e-12)) if obs10 else 0.0,
                        "top50_recall_in_prefix": float(np.mean(obs50)) if obs50 else 0.0,
                        "top50_random_expectation": float(np.mean(exp50)) if exp50 else 0.0,
                        "top50_lift": float(np.mean(obs50) / max(np.mean(exp50), 1e-12)) if obs50 else 0.0,
                    }
                    rows.append(row)
    return rows


def prefix_labels(codes: np.ndarray, k: int) -> np.ndarray:
    _, labels = np.unique(codes[:, :k], axis=0, return_inverse=True)
    return labels.astype(np.int64)


def stability_rows() -> list[dict]:
    rows: list[dict] = []
    for candidate in CANDIDATES:
        for split in ("train", "val", "test"):
            by_seed: dict[int, tuple[np.ndarray, np.ndarray]] = {
                seed: load_codes(candidate, seed, split) for seed in SEEDS
            }
            base_ids = by_seed[SEEDS[0]][1]
            for seed in SEEDS[1:]:
                assert np.array_equal(base_ids, by_seed[seed][1])
            for k in range(1, D + 1):
                for s1, s2 in combinations(SEEDS, 2):
                    labels1 = prefix_labels(by_seed[s1][0], k)
                    labels2 = prefix_labels(by_seed[s2][0], k)
                    rows.append(
                        {
                            "tokenizer": candidate.name,
                            "split": split,
                            "prefix_k": k,
                            "seed_a": s1,
                            "seed_b": s2,
                            "ari": adjusted_rand_score(labels1, labels2),
                            "nmi": normalized_mutual_info_score(labels1, labels2),
                        }
                    )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray([x for x in values if not math.isnan(float(x))], dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def aggregate(rows: list[dict], keys: tuple[str, ...], cols: tuple[str, ...]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for row in rows:
        buckets.setdefault(tuple(row[k] for k in keys), []).append(row)
    out: list[dict] = []
    for key, bucket in sorted(buckets.items()):
        rec = {k: v for k, v in zip(keys, key, strict=True)}
        rec["n"] = len(bucket)
        for col in cols:
            m, s = mean_std(float(r[col]) for r in bucket)
            rec[f"{col}_mean"] = m
            rec[f"{col}_std"] = s
        out.append(rec)
    return out


def fmt(x: float, digits: int = 4) -> str:
    if x is None or math.isnan(float(x)):
        return "nan"
    return f"{float(x):.{digits}f}"


def make_markdown(
    integrity: list[dict],
    geometry: list[dict],
    prefix: list[dict],
    stability: list[dict],
) -> str:
    geo = aggregate(
        [r for r in geometry if r["split"] in ("val", "test")],
        ("tokenizer", "split"),
        (
            "recon_mse",
            "mean_cos_z_zq",
            "neighbor_overlap_10",
            "neighbor_overlap_50",
            "collision_rate",
        ),
    )
    pref = aggregate(
        prefix,
        ("tokenizer", "split", "prefix_k"),
        (
            "coverage",
            "mean_group_size",
            "cos_delta",
            "top10_lift",
            "top50_lift",
        ),
    )
    stab = aggregate(
        stability,
        ("tokenizer", "split", "prefix_k"),
        ("ari", "nmi"),
    )

    lines: list[str] = []
    ok_count = sum(bool(r["ok"]) for r in integrity)
    lines.append("# Semantic ID readiness: D4 K256")
    lines.append("")
    lines.append(f"Source vectors: `{SOURCE_RUN}`.")
    lines.append(f"Integrity checks: {ok_count}/{len(integrity)} passed.")
    lines.append("")
    lines.append("## Geometry preservation")
    lines.append("")
    lines.append("| tokenizer | split | recon_mse | cos(z,zq) | overlap@10 | overlap@50 | collision |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in geo:
        lines.append(
            "| {tokenizer} | {split} | {recon} | {cos} | {ov10} | {ov50} | {coll} |".format(
                tokenizer=r["tokenizer"],
                split=r["split"],
                recon=fmt(r["recon_mse_mean"]),
                cos=fmt(r["mean_cos_z_zq_mean"]),
                ov10=fmt(r["neighbor_overlap_10_mean"]),
                ov50=fmt(r["neighbor_overlap_50_mean"]),
                coll=fmt(r["collision_rate_mean"]),
            )
        )
    lines.append("")
    lines.append("## Prefix semantic enrichment")
    lines.append("")
    lines.append(
        "Coverage is the fraction of query users with a non-empty train group after self exclusion. "
        "Lift compares true-neighbor capture with a random same-size prefix group."
    )
    lines.append("")
    lines.append("| tokenizer | split | k | coverage | mean group | cos delta | top10 lift | top50 lift |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in pref:
        if r["split"] not in ("val", "test"):
            continue
        lines.append(
            "| {tok} | {split} | {k} | {cov} | {gs} | {delta} | {l10} | {l50} |".format(
                tok=r["tokenizer"],
                split=r["split"],
                k=r["prefix_k"],
                cov=fmt(r["coverage_mean"]),
                gs=fmt(r["mean_group_size_mean"], 2),
                delta=fmt(r["cos_delta_mean"]),
                l10=fmt(r["top10_lift_mean"], 2),
                l50=fmt(r["top50_lift_mean"], 2),
            )
        )
    lines.append("")
    lines.append("## Prefix partition stability")
    lines.append("")
    lines.append("| tokenizer | split | k | ARI | NMI |")
    lines.append("|---|---|---:|---:|---:|")
    for r in stab:
        if r["split"] not in ("val", "test"):
            continue
        lines.append(
            "| {tok} | {split} | {k} | {ari} | {nmi} |".format(
                tok=r["tokenizer"],
                split=r["split"],
                k=r["prefix_k"],
                ari=fmt(r["ari_mean"]),
                nmi=fmt(r["nmi_mean"]),
            )
        )
    lines.append("")
    lines.append("## Diagnostic interpretation")
    lines.append("")
    lines.append(
        "* Good construction means high input-space cosine, non-trivial neighbor overlap, "
        "low full-code collisions, and prefix lift clearly above 1."
    )
    lines.append(
        "* Exact full-code equality across seeds is not required because codebook indices are permutation-variant; "
        "ARI/NMI are the permutation-invariant stability checks."
    )
    lines.append(
        "* These diagnostics certify the code construction stage, not downstream recommendation lift."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    integrity = artifact_integrity_rows()
    geometry = geometry_rows()
    prefix = prefix_semantic_rows()
    stability = stability_rows()

    write_csv(OUT_INTEGRITY, integrity)
    write_csv(OUT_GEOMETRY, geometry)
    write_csv(OUT_PREFIX, prefix)
    write_csv(OUT_STABILITY, stability)
    OUT_JSON.write_text(
        json.dumps(
            {
                "source_run": SOURCE_RUN,
                "D": D,
                "K": K,
                "integrity": integrity,
                "geometry": geometry,
                "prefix_semantics": prefix,
                "prefix_stability": stability,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    OUT_MD.write_text(make_markdown(integrity, geometry, prefix, stability), encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
