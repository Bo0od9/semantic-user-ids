"""Interactive HTML visualization of RQ-VAE codes for D4_K256 seed42."""

from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent.parent
RUN = "rqvae_D4_K256_seed42"
SRC = "sasrec_content_seed42_mean"
OUT = ROOT / "reports" / "stage2_codes_visualization.html"

LEVEL_COLORS = ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"]


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(ROOT / "artifacts/user_vectors" / SRC / "train_vecs.npy")
    codes = np.load(ROOT / "artifacts/user_codes" / RUN / "train_codes.npy")
    uids_z = np.load(ROOT / "artifacts/user_vectors" / SRC / "train_user_ids.npy")
    uids_c = np.load(ROOT / "artifacts/user_codes" / RUN / "train_user_ids.npy")
    assert np.array_equal(uids_z, uids_c), "user_ids misaligned between z and codes"

    ckpt = torch.load(
        ROOT / "saved" / RUN / "model_best.pth", map_location="cpu", weights_only=False
    )
    sd = ckpt["model_state_dict"]
    codebooks = np.stack(
        [sd[f"codebooks.{d}.codebook"].numpy() for d in range(4)]
    )
    return z, codes, codebooks


def section_b_codebook(codebooks: np.ndarray) -> go.Figure:
    D, K, dim = codebooks.shape
    flat = codebooks.reshape(-1, dim)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(flat)
    var_explained = pca.explained_variance_ratio_.sum() * 100

    fig = go.Figure()
    for d in range(D):
        sl = slice(d * K, (d + 1) * K)
        fig.add_trace(
            go.Scatter(
                x=coords[sl, 0],
                y=coords[sl, 1],
                mode="markers",
                name=f"level {d + 1} (c_{d + 1})",
                marker=dict(size=7, color=LEVEL_COLORS[d], opacity=0.65),
                text=[f"code={i}" for i in range(K)],
                hovertemplate="level %s<br>%%{text}<extra></extra>" % (d + 1),
            )
        )
    fig.update_layout(
        title=(
            f"B. Геометрия кодовой книги (PCA 2D, PC1+PC2 = {var_explained:.1f}% "
            f"дисперсии)"
        ),
        xaxis_title="PC1",
        yaxis_title="PC2",
        width=900,
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def section_c_users(z: np.ndarray, codes: np.ndarray) -> go.Figure:
    print(f"Running t-SNE on z_train {z.shape}...")
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=50,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(z)
    print(f"  t-SNE done: KL divergence = {tsne.kl_divergence_:.3f}")

    D = codes.shape[1]
    fig = go.Figure()
    for d in range(D):
        fig.add_trace(
            go.Scattergl(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                visible=(d == 0),
                marker=dict(
                    size=4,
                    color=codes[:, d],
                    colorscale="Turbo",
                    showscale=True,
                    colorbar=dict(title=f"c_{d + 1}"),
                    opacity=0.75,
                ),
                hovertemplate=f"c_{d + 1}=%{{marker.color}}<extra></extra>",
                name=f"c_{d + 1}",
            )
        )

    buttons = []
    for d in range(D):
        visibility = [i == d for i in range(D)]
        buttons.append(
            dict(
                label=f"c_{d + 1}",
                method="update",
                args=[
                    {"visible": visibility},
                    {
                        "title": (
                            f"C. Пользователи z_u^content (t-SNE 2D), "
                            f"раскраска по c_{d + 1}"
                        )
                    },
                ],
            )
        )

    fig.update_layout(
        title="C. Пользователи z_u^content (t-SNE 2D), раскраска по c_1",
        xaxis_title="t-SNE 1",
        yaxis_title="t-SNE 2",
        width=950,
        height=720,
        updatemenus=[
            dict(
                buttons=buttons,
                direction="right",
                showactive=True,
                x=0.5,
                y=1.08,
                xanchor="center",
                type="buttons",
            )
        ],
    )
    return fig


def section_d_sunburst(codes: np.ndarray, min_group: int = 5) -> go.Figure:
    cnt = Counter(map(tuple, codes[:, :2].tolist()))
    paths = [(c1, c2, n) for (c1, c2), n in cnt.items() if n >= min_group]

    c1_totals: Counter[int] = Counter()
    for c1, _, n in paths:
        c1_totals[c1] += n

    ids: list[str] = ["root"]
    parents: list[str] = [""]
    values: list[int] = [int(sum(c1_totals.values()))]
    labels: list[str] = [f"All users (≥{min_group} per c1c2 group)"]

    for c1, n in c1_totals.items():
        ids.append(f"c1={c1}")
        parents.append("root")
        values.append(int(n))
        labels.append(f"c1={c1}")

    for c1, c2, n in paths:
        ids.append(f"c1={c1}|c2={c2}")
        parents.append(f"c1={c1}")
        values.append(int(n))
        labels.append(f"c2={c2}")

    fig = go.Figure(
        go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            hovertemplate="%{label}<br>%{value} пользователей<extra></extra>",
        )
    )
    total_paths = len(cnt)
    shown = len(paths)
    fig.update_layout(
        title=(
            f"D.1. Иерархия c_1 → c_2 (Sunburst): показаны группы с ≥{min_group} "
            f"пользователей ({shown} из {total_paths} путей)"
        ),
        width=850,
        height=850,
    )
    return fig


def section_d_histograms(codes: np.ndarray) -> go.Figure:
    D = codes.shape[1]
    K = int(codes.max()) + 1

    titles = []
    for d in range(D):
        cnts = np.bincount(codes[:, d], minlength=K)
        used = int((cnts > 0).sum())
        p = cnts / cnts.sum()
        p = np.where(p > 0, p, 1.0)
        entropy = float(-np.sum((cnts / cnts.sum()) * np.log2(p)))
        titles.append(
            f"c_{d + 1}: used {used}/{K}, entropy={entropy:.2f} bits "
            f"(max={np.log2(K):.2f})"
        )

    fig = make_subplots(rows=2, cols=2, subplot_titles=titles)
    for d in range(D):
        r, c = d // 2 + 1, d % 2 + 1
        cnts = np.bincount(codes[:, d], minlength=K)
        sorted_cnts = np.sort(cnts)[::-1]
        fig.add_trace(
            go.Bar(
                x=list(range(K)),
                y=sorted_cnts.tolist(),
                marker_color=LEVEL_COLORS[d],
                hovertemplate="ранг=%{x}<br>пользователей=%{y}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.update_xaxes(title_text="ранг кода (по убыванию)", row=r, col=c)
        fig.update_yaxes(title_text="# пользователей", row=r, col=c)

    fig.update_layout(
        title="D.2. Использование кодов по уровням (отсортировано по убыванию)",
        width=950,
        height=650,
        showlegend=False,
    )
    return fig


def assemble_html(figs: list[tuple[str, str, go.Figure]]) -> str:
    head = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>RQ-VAE D4_K256 seed42 — визуализация кодов</title>
<style>
 body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        max-width: 1050px; margin: 2em auto; padding: 0 1em; color: #222; }
 h1 { border-bottom: 2px solid #333; padding-bottom: 0.3em; }
 h2 { margin-top: 2.5em; color: #444; }
 .desc { background: #f6f8fa; padding: 0.8em 1em;
         border-left: 4px solid #4DAF4A; margin-bottom: 1em; font-size: 0.95em; }
 code { background: #eef; padding: 0 0.3em; border-radius: 3px; }
</style>
</head>
<body>
<h1>RQ-VAE D4_K256 seed42 — визуализация кодов</h1>
<p>Канонические коды из <code>artifacts/user_codes/rqvae_D4_K256_seed42</code>,
источник непрерывных векторов — <code>sasrec_content_seed42_mean</code> (8815 train-пользователей).</p>
"""
    body_parts: list[str] = []
    include_js = "cdn"
    for i, (title, desc, fig) in enumerate(figs):
        html = pio.to_html(
            fig,
            include_plotlyjs=include_js if i == 0 else False,
            full_html=False,
        )
        body_parts.append(
            f'<h2>{title}</h2>\n<div class="desc">{desc}</div>\n{html}'
        )

    return head + "\n".join(body_parts) + "\n</body>\n</html>\n"


def main() -> None:
    z, codes, codebooks = load_data()
    print(f"z_train={z.shape}, codes={codes.shape}, codebooks={codebooks.shape}")

    fig_b = section_b_codebook(codebooks)
    fig_c = section_c_users(z, codes)
    fig_d_sun = section_d_sunburst(codes)
    fig_d_hist = section_d_histograms(codes)

    figs = [
        (
            "B. Геометрия кодовой книги (PCA 2D)",
            "1024 векторов (4 уровня × 256 кодов), спроецированные в 2D через PCA. "
            "Цвет — уровень иерархии; легенда кликабельна. "
            "Уровни RQ-VAE должны занимать разные области: первый уровень — крупные "
            "кластеры, последующие — residuals с меньшей нормой.",
            fig_b,
        ),
        (
            "C. Пользователи z_u^content (t-SNE 2D) с раскраской по кодам",
            "Непрерывные векторы 8815 train-пользователей, редуцированные t-SNE в 2D. "
            "Кнопки сверху переключают раскраску между уровнями c_1..c_4. "
            "Ожидание: c_1 даёт крупные связные области, c_4 почти случаен в 2D.",
            fig_c,
        ),
        (
            "D.1. Иерархия c_1 → c_2 (Sunburst)",
            "Распределение пользователей по двум верхним уровням. Показаны только пути "
            "с ≥ 5 пользователями. Размер сегмента пропорционален числу пользователей.",
            fig_d_sun,
        ),
        (
            "D.2. Использование кодов по уровням",
            "Сколько пользователей приписаны каждому коду на каждом уровне, "
            "отсортировано по убыванию. Энтропия в заголовке — в битах "
            "(максимум log2(256)=8). Падение к нулю справа = неиспользуемые коды.",
            fig_d_hist,
        ),
    ]

    html = assemble_html(figs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
