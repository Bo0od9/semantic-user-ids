"""Interactive Plotly visualization for HSKMeans semantic user clusters."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402
import torch  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from research.hskmeans.model import HSKMeansQuantizer  # noqa: E402
from src.data import USER_VECTORS_DIR  # noqa: E402


RESEARCH_ROOT = REPO_ROOT / "research" / "hskmeans"
SAVED_DIR = RESEARCH_ROOT / "saved"
USER_CODES_DIR = RESEARCH_ROOT / "artifacts" / "user_codes"
DEFAULT_RUN = "hskmeans_B16-8-8_m5_seed42"
DEFAULT_OUT = REPO_ROOT / "reports" / "hskmeans_clusters_visualization.html"
SPLITS = ("train", "val", "test")
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}


def _normalize_rows(x: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def _row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1.0e-12)
    return (a * b).sum(axis=1) / denom


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_model_and_meta(run: str) -> tuple[HSKMeansQuantizer, dict[str, Any]]:
    run_dir = SAVED_DIR / run
    state = torch.load(run_dir / "model_best.pth", map_location="cpu", weights_only=True)
    model = HSKMeansQuantizer(
        d=int(state["d"]),
        branching=[int(k) for k in state["branching"]],
        nodes_per_level=[int(n) for n in state["nodes_per_level"]],
    )
    model.load_state_dict(state["model_state_dict"])
    model.mark_fitted()
    model.eval()

    analysis = _load_json(run_dir / "analysis.json")
    meta = {
        "run": run,
        "run_dir": str(run_dir),
        "source_run": str(state["source_run"]),
        "D": int(state["D"]),
        "branching": [int(k) for k in state["branching"]],
        "nodes_per_level": [int(n) for n in state["nodes_per_level"]],
        "code_vocab_size": int(state["code_vocab_size"]),
        "min_cluster_size": int(state["min_cluster_size"]),
        "seed": int(state["seed"]),
        "analysis": analysis,
    }
    return model, meta


def load_split(run: str, source_run: str, split: str) -> dict[str, Any]:
    vecs = np.load(USER_VECTORS_DIR / source_run / f"{split}_vecs.npy").astype(np.float32)
    vec_uids = np.load(USER_VECTORS_DIR / source_run / f"{split}_user_ids.npy").astype(np.int64)
    codes_dir = USER_CODES_DIR / run
    codes = np.load(codes_dir / f"{split}_codes.npy").astype(np.int64)
    code_uids = np.load(codes_dir / f"{split}_user_ids.npy").astype(np.int64)
    assert np.array_equal(vec_uids, code_uids), f"user_id mismatch for split={split}"
    return {"split": split, "z": vecs, "uids": vec_uids, "codes": codes}


@torch.no_grad()
def reconstruct_codes(
    model: HSKMeansQuantizer,
    codes: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, codes.shape[0], batch_size):
        end = min(start + batch_size, codes.shape[0])
        c = torch.from_numpy(codes[start:end].astype(np.int64, copy=False))
        chunks.append(model.reconstruct(c).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def prefix_size_per_row(codes: np.ndarray, k: int) -> np.ndarray:
    groups: dict[tuple[int, ...], int] = defaultdict(int)
    keys = [tuple(int(x) for x in row[:k]) for row in codes]
    for key in keys:
        groups[key] += 1
    return np.array([groups[key] for key in keys], dtype=np.int64)


def combine_splits(
    model: HSKMeansQuantizer,
    split_data: list[dict[str, Any]],
) -> dict[str, Any]:
    z = np.concatenate([s["z"] for s in split_data], axis=0)
    codes = np.concatenate([s["codes"] for s in split_data], axis=0)
    uids = np.concatenate([s["uids"] for s in split_data], axis=0)
    split = np.concatenate(
        [np.array([s["split"]] * s["z"].shape[0], dtype=object) for s in split_data],
        axis=0,
    )
    zq = np.concatenate([reconstruct_codes(model, s["codes"]) for s in split_data], axis=0)
    cos_to_centroid = _row_cos(z, zq)
    D = codes.shape[1]
    sizes = {
        f"prefix_{k}_size": np.concatenate(
            [prefix_size_per_row(s["codes"], k) for s in split_data], axis=0
        )
        for k in range(1, D + 1)
    }
    return {
        "z": z,
        "codes": codes,
        "uids": uids,
        "split": split,
        "zq": zq,
        "cos_to_centroid": cos_to_centroid,
        **sizes,
    }


def hover_text(data: dict[str, Any]) -> list[str]:
    codes = data["codes"]
    D = codes.shape[1]
    leaf_key = f"prefix_{D}_size"
    text = []
    for i in range(codes.shape[0]):
        path = " / ".join(str(int(x)) for x in codes[i])
        text.append(
            f"user_id={int(data['uids'][i])}"
            f"<br>split={data['split'][i]}"
            f"<br>path={path}"
            f"<br>L1={int(codes[i, 0])}"
            f"<br>L2={int(codes[i, 1]) if D >= 2 else '-'}"
            f"<br>L{D}={int(codes[i, D - 1])}"
            f"<br>leaf_size={int(data[leaf_key][i])}"
            f"<br>cos_to_centroid={data['cos_to_centroid'][i]:.4f}"
        )
    return text


def figure_summary(meta: dict[str, Any]) -> go.Figure:
    analysis = meta["analysis"]
    rows = []
    for split in SPLITS:
        s = analysis["splits"][split]
        rec = s["reconstruction"]
        neigh = s["neighbor_overlap"]
        pdeep = s["prefix"][-1]
        cap10 = next(
            (
                r
                for r in s.get("prefix_neighbor_capture", [])
                if r["prefix_k"] == meta["D"] and r["neighbor_k"] == 10
            ),
            None,
        )
        rows.append(
            [
                split,
                f"{rec['recon_mse']:.4f}",
                f"{rec['mean_cos_z_zq']:.4f}",
                f"{neigh.get('overlap@10', float('nan')):.4f}"
                if "overlap@10" in neigh
                else "-",
                str(pdeep["n_groups"]),
                f"{pdeep['mean_group_size']:.1f}",
                f"{pdeep['pct_singletons']:.4f}",
                f"{cap10['mean_recall_at_k']:.4f}" if cap10 else "-",
                f"{cap10['lift']:.1f}" if cap10 else "-",
            ]
        )

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[
                        "split",
                        "recon MSE",
                        "mean cos",
                        "overlap@10",
                        "leaf groups",
                        "leaf mean size",
                        "leaf singleton %",
                        "prefix leaf recall@10",
                        "prefix leaf lift@10",
                    ],
                    fill_color="#2F3A4A",
                    font=dict(color="white"),
                    align="left",
                ),
                cells=dict(
                    values=list(map(list, zip(*rows, strict=True))),
                    align="left",
                    fill_color=[["#F7F9FC", "#FFFFFF"] * 2],
                    height=26,
                ),
            )
        ]
    )
    fig.update_layout(
        title=(
            f"Run summary: {meta['run']} | branching={meta['branching']} | "
            f"nodes={meta['nodes_per_level']} | min_cluster_size={meta['min_cluster_size']}"
        ),
        width=1150,
        height=330,
    )
    return fig


def figure_pca2d(train_z: np.ndarray, data: dict[str, Any], text: list[str]) -> go.Figure:
    pca = PCA(n_components=3, random_state=42)
    pca.fit(train_z)
    coords = pca.transform(data["z"])
    data["pca3"] = coords
    ev2 = 100.0 * float(pca.explained_variance_ratio_[:2].sum())

    color_modes: list[tuple[str, np.ndarray, str, str]] = [
        ("split", np.array([{"train": 0, "val": 1, "test": 2}[s] for s in data["split"]]), "Viridis", "split"),
        ("level 1 node", data["codes"][:, 0], "Turbo", "L1"),
        ("level 2 node", data["codes"][:, 1], "Turbo", "L2"),
        ("leaf node", data["codes"][:, -1], "Turbo", "leaf"),
        ("leaf size", data[f"prefix_{data['codes'].shape[1]}_size"], "Cividis", "leaf size"),
        ("cosine to centroid", data["cos_to_centroid"], "RdYlGn", "cos"),
    ]

    fig = go.Figure()
    for i, (name, color, scale, ctitle) in enumerate(color_modes):
        fig.add_trace(
            go.Scattergl(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                visible=(i == 1),
                marker=dict(
                    size=4,
                    opacity=0.72,
                    color=color,
                    colorscale=scale,
                    showscale=True,
                    colorbar=dict(title=ctitle),
                ),
                text=text,
                hovertemplate="%{text}<extra></extra>",
                name=name,
            )
        )

    buttons = []
    for i, (name, *_rest) in enumerate(color_modes):
        buttons.append(
            dict(
                label=name,
                method="update",
                args=[
                    {"visible": [j == i for j in range(len(color_modes))]},
                    {"title": f"PCA 2D users, color = {name}"},
                ],
            )
        )
    fig.update_layout(
        title=f"PCA 2D users, color = level 1 node (PC1+PC2={ev2:.1f}%)",
        xaxis_title="PC1",
        yaxis_title="PC2",
        width=1150,
        height=760,
        updatemenus=[
            dict(
                buttons=buttons,
                direction="right",
                type="buttons",
                x=0.5,
                y=1.08,
                xanchor="center",
                showactive=True,
            )
        ],
    )
    return fig


def figure_pca3d(data: dict[str, Any], text: list[str]) -> go.Figure:
    coords = data["pca3"]
    fig = go.Figure(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers",
            marker=dict(
                size=3,
                color=data["codes"][:, -1],
                colorscale="Turbo",
                opacity=0.72,
                colorbar=dict(title="leaf"),
            ),
            text=text,
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="PCA 3D users, color = leaf node",
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"),
        width=1150,
        height=760,
    )
    return fig


def _stratified_or_random_sample(
    codes: np.ndarray,
    max_points: int,
    seed: int,
) -> np.ndarray:
    n = codes.shape[0]
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    leaf = codes[:, -1]
    groups: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(leaf):
        groups[int(c)].append(i)
    selected: list[int] = []
    for idxs in groups.values():
        selected.append(int(rng.choice(idxs)))
    remaining = max_points - len(selected)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(n), np.array(selected, dtype=np.int64), assume_unique=False)
        selected.extend(rng.choice(pool, size=min(remaining, pool.shape[0]), replace=False).tolist())
    return np.array(selected[:max_points], dtype=np.int64)


def figure_tsne_train(
    train: dict[str, Any],
    model: HSKMeansQuantizer,
    max_points: int,
    seed: int,
) -> go.Figure:
    idx = _stratified_or_random_sample(train["codes"], max_points=max_points, seed=seed)
    z = train["z"][idx]
    codes = train["codes"][idx]
    zq = reconstruct_codes(model, codes)
    cos = _row_cos(z, zq)
    leaf_size = prefix_size_per_row(train["codes"], train["codes"].shape[1])[idx]
    uids = train["uids"][idx]

    perplexity = min(50, max(5, (z.shape[0] - 1) // 3))
    tsne = TSNE(
        n_components=2,
        random_state=seed,
        perplexity=perplexity,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(z)
    text = [
        f"user_id={int(uids[i])}<br>path={' / '.join(str(int(x)) for x in codes[i])}"
        f"<br>leaf_size={int(leaf_size[i])}<br>cos_to_centroid={cos[i]:.4f}"
        for i in range(codes.shape[0])
    ]
    color_modes = [
        ("level 1 node", codes[:, 0], "Turbo", "L1"),
        ("level 2 node", codes[:, 1], "Turbo", "L2"),
        ("leaf node", codes[:, -1], "Turbo", "leaf"),
        ("leaf size", leaf_size, "Cividis", "leaf size"),
        ("cosine to centroid", cos, "RdYlGn", "cos"),
    ]

    fig = go.Figure()
    for i, (name, color, scale, ctitle) in enumerate(color_modes):
        fig.add_trace(
            go.Scattergl(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                visible=(i == 0),
                marker=dict(
                    size=5,
                    opacity=0.78,
                    color=color,
                    colorscale=scale,
                    showscale=True,
                    colorbar=dict(title=ctitle),
                ),
                text=text,
                hovertemplate="%{text}<extra></extra>",
                name=name,
            )
        )
    buttons = [
        dict(
            label=name,
            method="update",
            args=[
                {"visible": [j == i for j in range(len(color_modes))]},
                {"title": f"t-SNE train users, color = {name}"},
            ],
        )
        for i, (name, *_rest) in enumerate(color_modes)
    ]
    fig.update_layout(
        title=(
            f"t-SNE train users, color = level 1 node "
            f"(n={z.shape[0]}, perplexity={perplexity}, KL={tsne.kl_divergence_:.3f})"
        ),
        xaxis_title="t-SNE 1",
        yaxis_title="t-SNE 2",
        width=1150,
        height=780,
        updatemenus=[
            dict(
                buttons=buttons,
                direction="right",
                type="buttons",
                x=0.5,
                y=1.08,
                xanchor="center",
                showactive=True,
            )
        ],
    )
    return fig


def hierarchy_nodes(codes: np.ndarray, max_depth: int) -> tuple[list[str], list[str], list[str], list[int]]:
    ids = ["root"]
    labels = ["all users"]
    parents = [""]
    values = [int(codes.shape[0])]
    for level in range(1, max_depth + 1):
        counts: dict[tuple[int, ...], int] = defaultdict(int)
        for row in codes[:, :level]:
            counts[tuple(int(x) for x in row)] += 1
        for key, size in sorted(counts.items()):
            node_id = "/".join(map(str, key))
            parent = "root" if level == 1 else "/".join(map(str, key[:-1]))
            ids.append(node_id)
            labels.append(f"L{level}={key[-1]}")
            parents.append(parent)
            values.append(int(size))
    return ids, labels, parents, values


def figure_sunburst(split_data: list[dict[str, Any]], D: int) -> go.Figure:
    fig = go.Figure()
    for i, s in enumerate(split_data):
        ids, labels, parents, values = hierarchy_nodes(s["codes"], D)
        fig.add_trace(
            go.Sunburst(
                ids=ids,
                labels=labels,
                parents=parents,
                values=values,
                branchvalues="total",
                visible=(i == 0),
                name=s["split"],
                hovertemplate="%{id}<br>%{value} users<extra></extra>",
            )
        )
    buttons = [
        dict(
            label=s["split"],
            method="update",
            args=[
                {"visible": [j == i for j in range(len(split_data))]},
                {"title": f"Hierarchy sunburst ({s['split']})"},
            ],
        )
        for i, s in enumerate(split_data)
    ]
    fig.update_layout(
        title=f"Hierarchy sunburst ({split_data[0]['split']})",
        width=1000,
        height=900,
        updatemenus=[dict(buttons=buttons, direction="right", x=0.5, y=1.05, xanchor="center")],
    )
    return fig


def figure_treemap(train: dict[str, Any], D: int) -> go.Figure:
    ids, labels, parents, values = hierarchy_nodes(train["codes"], D)
    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=D + 1,
            hovertemplate="%{id}<br>%{value} train users<extra></extra>",
        )
    )
    fig.update_layout(title="Train hierarchy treemap", width=1150, height=780)
    return fig


def _group_sizes(codes: np.ndarray, k: int) -> np.ndarray:
    counts: dict[tuple[int, ...], int] = defaultdict(int)
    for row in codes[:, :k]:
        counts[tuple(int(x) for x in row)] += 1
    return np.array(list(counts.values()), dtype=np.int64)


def figure_group_size_hist(split_data: list[dict[str, Any]], D: int) -> go.Figure:
    fig = make_subplots(rows=1, cols=D, subplot_titles=[f"prefix length {k}" for k in range(1, D + 1)])
    for col, k in enumerate(range(1, D + 1), start=1):
        for s in split_data:
            sizes = _group_sizes(s["codes"], k)
            fig.add_trace(
                go.Histogram(
                    x=sizes,
                    nbinsx=50,
                    opacity=0.55,
                    name=s["split"],
                    marker_color=SPLIT_COLORS[s["split"]],
                    legendgroup=s["split"],
                    showlegend=(col == 1),
                    hovertemplate="group size=%{x}<br>count=%{y}<extra></extra>",
                ),
                row=1,
                col=col,
            )
            fig.update_xaxes(title_text="users per group", type="log", row=1, col=col)
            fig.update_yaxes(title_text="# groups", type="log", row=1, col=col)
    fig.update_layout(
        title="Prefix group size distributions (log-log)",
        barmode="overlay",
        width=1150,
        height=440,
    )
    return fig


def figure_prefix_metrics(meta: dict[str, Any]) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Top-k neighbor recall inside same prefix", "Lift over random same-size group"],
    )
    for split in ("val", "test"):
        rows = meta["analysis"]["splits"][split]["prefix_neighbor_capture"]
        for neigh_k, dash in ((10, "solid"), (50, "dot")):
            xs = [r["prefix_k"] for r in rows if r["neighbor_k"] == neigh_k]
            recall = [r["mean_recall_at_k"] for r in rows if r["neighbor_k"] == neigh_k]
            lift = [r["lift"] for r in rows if r["neighbor_k"] == neigh_k]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=recall,
                    mode="lines+markers",
                    name=f"{split} recall@{neigh_k}",
                    line=dict(color=SPLIT_COLORS[split], dash=dash),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=lift,
                    mode="lines+markers",
                    name=f"{split} lift@{neigh_k}",
                    line=dict(color=SPLIT_COLORS[split], dash=dash),
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
    fig.update_xaxes(title_text="prefix length", dtick=1)
    fig.update_yaxes(title_text="recall", row=1, col=1)
    fig.update_yaxes(title_text="lift", type="log", row=1, col=2)
    fig.update_layout(title="Prefix neighbor capture diagnostics", width=1150, height=480)
    return fig


def sample_pair_cosines(
    z: np.ndarray,
    codes: np.ndarray,
    prefix_k: int | None,
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed + (prefix_k or 0))
    zn = _normalize_rows(z.astype(np.float64, copy=False))
    n = z.shape[0]
    if prefix_k is None:
        a = rng.integers(0, n, size=n_pairs)
        b = rng.integers(0, n, size=n_pairs)
        same = a == b
        while same.any():
            b[same] = rng.integers(0, n, size=int(same.sum()))
            same = a == b
        return (zn[a] * zn[b]).sum(axis=1)

    groups: list[np.ndarray] = []
    weights: list[int] = []
    by_key: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, row in enumerate(codes[:, :prefix_k]):
        by_key[tuple(int(x) for x in row)].append(i)
    for idxs in by_key.values():
        if len(idxs) >= 2:
            arr = np.array(idxs, dtype=np.int64)
            groups.append(arr)
            weights.append(len(arr) * (len(arr) - 1) // 2)
    probs = np.array(weights, dtype=np.float64)
    probs = probs / probs.sum()

    out = np.empty(n_pairs, dtype=np.float64)
    group_ids = rng.choice(len(groups), size=n_pairs, replace=True, p=probs)
    for j, gid in enumerate(group_ids):
        g = groups[int(gid)]
        a, b = rng.choice(g, size=2, replace=False)
        out[j] = float((zn[a] * zn[b]).sum())
    return out


def figure_pairwise_cos(train: dict[str, Any], n_pairs: int, seed: int) -> go.Figure:
    D = train["codes"].shape[1]
    fig = go.Figure()
    traces = [("random pairs", None, "#777777")]
    traces += [(f"same prefix L{k}", k, c) for k, c in zip(range(1, D + 1), ["#4C78A8", "#F58518", "#54A24B"], strict=True)]
    for name, k, color in traces:
        vals = sample_pair_cosines(train["z"], train["codes"], k, n_pairs=n_pairs, seed=seed)
        fig.add_trace(
            go.Violin(
                x=[name] * vals.shape[0],
                y=vals,
                name=name,
                marker_color=color,
                box_visible=True,
                meanline_visible=True,
                points=False,
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title=f"Train pairwise cosine distributions ({n_pairs} sampled pairs per group)",
        xaxis_title="pair type",
        yaxis_title="cosine(z_i, z_j)",
        width=1150,
        height=560,
        showlegend=False,
    )
    return fig


def leaf_cluster_stats(train: dict[str, Any], model: HSKMeansQuantizer) -> list[dict[str, Any]]:
    z = train["z"]
    zn = _normalize_rows(z.astype(np.float64, copy=False))
    codes = train["codes"]
    zq = reconstruct_codes(model, codes)
    zqn = _normalize_rows(zq.astype(np.float64, copy=False))
    cos = (zn * zqn).sum(axis=1)
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, row in enumerate(codes):
        groups[tuple(int(x) for x in row)].append(i)

    out: list[dict[str, Any]] = []
    for key, idxs_list in groups.items():
        idxs = np.array(idxs_list, dtype=np.int64)
        size = int(idxs.shape[0])
        if size >= 2:
            sum_vec = zn[idxs].sum(axis=0)
            pair_mean = (float(sum_vec @ sum_vec) - size) / (size * (size - 1))
        else:
            pair_mean = float("nan")
        local_cos = cos[idxs]
        closest = idxs[np.argsort(-local_cos)[:5]]
        out.append(
            {
                "path": key,
                "size": size,
                "l1": key[0],
                "mean_cos_to_centroid": float(local_cos.mean()),
                "min_cos_to_centroid": float(local_cos.min()),
                "pairwise_mean_cos": pair_mean,
                "representative_uids": [int(train["uids"][i]) for i in closest],
            }
        )
    return out


def figure_cluster_compactness(stats: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure(
        go.Scattergl(
            x=[s["size"] for s in stats],
            y=[s["mean_cos_to_centroid"] for s in stats],
            mode="markers",
            marker=dict(
                size=[max(5, min(24, 2.5 * math.sqrt(s["size"]))) for s in stats],
                color=[s["l1"] for s in stats],
                colorscale="Turbo",
                opacity=0.78,
                colorbar=dict(title="L1"),
            ),
            text=[
                f"path={' / '.join(map(str, s['path']))}"
                f"<br>size={s['size']}"
                f"<br>mean cos to centroid={s['mean_cos_to_centroid']:.4f}"
                f"<br>pairwise mean cos={s['pairwise_mean_cos']:.4f}"
                f"<br>representative uids={s['representative_uids']}"
                for s in stats
            ],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Leaf cluster compactness: size vs mean cosine to centroid",
        xaxis_title="leaf cluster size (train users)",
        yaxis_title="mean cosine to leaf centroid",
        xaxis_type="log",
        width=1150,
        height=620,
    )
    return fig


def figure_cluster_tables(stats: list[dict[str, Any]]) -> go.Figure:
    large = sorted(stats, key=lambda s: (-s["size"], -s["mean_cos_to_centroid"]))[:20]
    compact = sorted(
        [s for s in stats if s["size"] >= 10],
        key=lambda s: (-s["mean_cos_to_centroid"], -s["size"]),
    )[:20]

    def cols(rows: list[dict[str, Any]]) -> list[list[Any]]:
        return [
            [" / ".join(map(str, r["path"])) for r in rows],
            [r["size"] for r in rows],
            [f"{r['mean_cos_to_centroid']:.4f}" for r in rows],
            [f"{r['pairwise_mean_cos']:.4f}" for r in rows],
            [", ".join(map(str, r["representative_uids"])) for r in rows],
        ]

    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "table"}]],
        subplot_titles=["Largest leaf clusters", "Most compact leaf clusters with size >= 10"],
    )
    header = ["path", "size", "mean cos→centroid", "pairwise mean cos", "representative user_ids"]
    for row, rows in ((1, large), (2, compact)):
        fig.add_trace(
            go.Table(
                header=dict(values=header, fill_color="#2F3A4A", font=dict(color="white"), align="left"),
                cells=dict(values=cols(rows), align="left", height=25),
            ),
            row=row,
            col=1,
        )
    fig.update_layout(title="Cluster browser tables", width=1150, height=900)
    return fig


def figure_l1_heatmap(model: HSKMeansQuantizer) -> go.Figure:
    c = model._assign_centroids(0).cpu().numpy()
    sim = c @ c.T
    labels = [f"L1={i}" for i in range(c.shape[0])]
    fig = go.Figure(
        go.Heatmap(
            z=sim,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar=dict(title="cos"),
            hovertemplate="%{y} vs %{x}<br>cos=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Cosine similarity between level-1 spherical centroids",
        width=850,
        height=780,
    )
    return fig


def figure_seed_stability(run: str) -> go.Figure | None:
    path = SAVED_DIR / "seed_stability_hskmeans_B16-8-8_m5.json"
    if not path.exists():
        return None
    data = _load_json(path)
    splits = list(data["splits"].keys())
    D = data["splits"][splits[0]]["D"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Exact code match across seeds by level", "Mean cosine between z_q across seeds"],
    )
    for level in range(D):
        fig.add_trace(
            go.Bar(
                x=splits,
                y=[data["splits"][s]["per_level_match_rate"][level] for s in splits],
                name=f"L{level + 1}",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=splits,
            y=[data["splits"][s]["mean_cos_zq"] for s in splits],
            marker_color="#4C78A8",
            name="mean cos z_q",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="match rate", row=1, col=1)
    fig.update_yaxes(title_text="cosine", range=[0.95, 1.0], row=1, col=2)
    fig.update_layout(
        title=f"Seed stability diagnostics ({run} group)",
        barmode="group",
        width=1150,
        height=480,
    )
    return fig


def assemble_html(
    meta: dict[str, Any],
    sections: list[tuple[str, str, go.Figure]],
) -> str:
    head = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>HSKMeans clusters — {meta['run']}</title>
<style>
 body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        max-width: 1220px; margin: 2em auto; padding: 0 1em; color: #222; }}
 h1 {{ border-bottom: 2px solid #333; padding-bottom: 0.3em; }}
 h2 {{ margin-top: 2.2em; color: #444; }}
 .desc {{ background: #f6f8fa; padding: 0.8em 1em;
         border-left: 4px solid #4C78A8; margin-bottom: 1em; font-size: 0.95em; }}
 code {{ background: #eef; padding: 0 0.3em; border-radius: 3px; }}
</style>
</head>
<body>
<h1>HSKMeans semantic user clusters — {meta['run']}</h1>
<p>
Источник: <code>{meta['source_run']}</code>. Метод: top-down spherical k-means,
branching=<code>{meta['branching']}</code>, nodes_per_level=<code>{meta['nodes_per_level']}</code>,
min_cluster_size=<code>{meta['min_cluster_size']}</code>.
</p>
<p>
Интерпретация: коды являются путями в дереве semantic-prefix кластеров.
Реконструкция здесь вторична; главная диагностика — размеры prefix-групп,
neighbor capture и compactness.
</p>
"""
    parts = []
    for i, (title, desc, fig) in enumerate(sections):
        parts.append(
            f"<h2>{title}</h2>\n<div class=\"desc\">{desc}</div>\n"
            + pio.to_html(fig, include_plotlyjs=(True if i == 0 else False), full_html=False)
        )
    return head + "\n".join(parts) + "\n</body>\n</html>\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-tsne-points", type=int, default=9000)
    ap.add_argument("--pair-samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-tsne", action="store_true")
    args = ap.parse_args()

    model, meta = load_model_and_meta(args.run)
    split_data = [load_split(args.run, meta["source_run"], split) for split in SPLITS]
    train = split_data[0]
    combined = combine_splits(model, split_data)
    text = hover_text(combined)

    print(f"Loaded {args.run}: combined={combined['z'].shape}, D={meta['D']}")
    print("Building PCA figures...")
    fig_summary = figure_summary(meta)
    fig_pca2 = figure_pca2d(train["z"], combined, text)
    fig_pca3 = figure_pca3d(combined, text)

    fig_tsne = None
    if not args.skip_tsne:
        print("Running t-SNE for train split...")
        fig_tsne = figure_tsne_train(train, model, args.max_tsne_points, args.seed)

    print("Building hierarchy and metric figures...")
    fig_sun = figure_sunburst(split_data, meta["D"])
    fig_tree = figure_treemap(train, meta["D"])
    fig_hist = figure_group_size_hist(split_data, meta["D"])
    fig_prefix = figure_prefix_metrics(meta)
    fig_pairs = figure_pairwise_cos(train, args.pair_samples, args.seed)
    stats = leaf_cluster_stats(train, model)
    fig_compact = figure_cluster_compactness(stats)
    fig_tables = figure_cluster_tables(stats)
    fig_heatmap = figure_l1_heatmap(model)
    fig_stability = figure_seed_stability(args.run)

    sections: list[tuple[str, str, go.Figure]] = [
        (
            "A. Summary metrics",
            "Главные числа по split: reconstruction, leaf-группы и prefix-neighbor capture.",
            fig_summary,
        ),
        (
            "B. PCA 2D projection of users",
            "Все train/val/test пользователи в PCA train-space. Кнопки переключают раскраску: split, L1, L2, leaf, размер leaf-группы, близость к centroid.",
            fig_pca2,
        ),
        (
            "C. PCA 3D projection of users",
            "Та же PCA-база в 3D, цвет — leaf node. Полезно крутить вручную и искать смешивание leaf-кластеров.",
            fig_pca3,
        ),
    ]
    if fig_tsne is not None:
        sections.append(
            (
                "D. t-SNE train projection",
                "Нелинейная 2D-проекция train-векторов. Это не метрика качества, но хороший визуальный sanity check связности крупных кластеров.",
                fig_tsne,
            )
        )
    sections.extend(
        [
            (
                "E. Sunburst hierarchy",
                "Иерархия root → L1 → L2 → leaf. Кнопки переключают split.",
                fig_sun,
            ),
            (
                "F. Treemap hierarchy",
                "Площадь прямоугольника пропорциональна числу train-пользователей в узле.",
                fig_tree,
            ),
            (
                "G. Prefix group size distributions",
                "Распределения размеров групп для prefix length 1..D; логарифмические оси помогают увидеть tail и singleton-risk.",
                fig_hist,
            ),
            (
                "H. Prefix neighbor capture",
                "Доля top-k cosine-соседей, попавших в ту же prefix-группу, и lift относительно случайной группы того же размера.",
                fig_prefix,
            ),
            (
                "I. Pairwise cosine distributions",
                "Сравнение random pairs и пар внутри одинакового prefix. Если semantic ID работает, same-prefix распределения должны быть сдвинуты вправо.",
                fig_pairs,
            ),
            (
                "J. Leaf cluster compactness",
                "Каждая точка — leaf-кластер train. X — размер, Y — средний cosine пользователя к centroid, цвет — L1 parent.",
                fig_compact,
            ),
            (
                "K. Cluster browser tables",
                "Крупнейшие и наиболее компактные leaf-кластеры с representative user_ids.",
                fig_tables,
            ),
            (
                "L. Level-1 centroid similarity heatmap",
                "Cosine similarity между spherical centroids верхнего уровня. Показывает, какие крупные semantic regions близки друг к другу.",
                fig_heatmap,
            ),
        ]
    )
    if fig_stability is not None:
        sections.append(
            (
                "M. Seed stability",
                "Exact numeric code match по seed и cosine между реконструкциями z_q. Низкий exact match при высокой cosine-стабильности означает перестройку labels/partition при похожей геометрии.",
                fig_stability,
            )
        )

    html = assemble_html(meta, sections)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
