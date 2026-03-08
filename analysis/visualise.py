from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

PLOTS_DIR = Path(__file__).parent / "plots"


def _save(fig: plt.Figure, name: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_elbow(
    k_range: range,
    inertias: list[float],
    elbow_k: int,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = list(k_range)

    ax.plot(ks, inertias, "o-", color="#4c72b0", linewidth=2, markersize=6)
    ax.axvline(
        ks[elbow_k],
        color="#dd4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Elbow at k={ks[elbow_k]}",
    )
    ax.set_xlabel("Number of clusters (k)", fontsize=12)
    ax.set_ylabel("Inertia (within-cluster sum of squares)", fontsize=12)
    ax.set_title("Elbow Method — KMeans Inertia", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "elbow.png")


def plot_silhouette(k_range: range, scores: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = list(k_range)
    best_idx = int(np.argmax(scores))

    ax.plot(ks, scores, "o-", color="#55a868", linewidth=2, markersize=6)
    ax.axvline(
        ks[best_idx],
        color="#dd4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Best k={ks[best_idx]} ({scores[best_idx]:.4f})",
    )
    ax.set_xlabel("Number of clusters (k)", fontsize=12)
    ax.set_ylabel("Silhouette Score (higher = better)", fontsize=12)
    ax.set_title("Silhouette Analysis", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "silhouette.png")


def plot_davies_bouldin(k_range: range, scores: list[float]) -> None:
    """Davies-Bouldin index vs k — minimum = best k."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = list(k_range)
    best_idx = int(np.argmin(scores))

    ax.plot(ks, scores, "o-", color="#c44e52", linewidth=2, markersize=6)
    ax.axvline(
        ks[best_idx],
        color="#dd4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Best k={ks[best_idx]} ({scores[best_idx]:.4f})",
    )
    ax.set_xlabel("Number of clusters (k)", fontsize=12)
    ax.set_ylabel("Davies-Bouldin Index (lower = better)", fontsize=12)
    ax.set_title("Davies-Bouldin Index", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "davies_bouldin.png")


def plot_bic_aic(k_range: range, bics: list[float], aics: list[float]) -> None:
    """BIC and AIC vs k — minima indicate best k for GMM."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ks = list(k_range)
    best_bic = ks[int(np.argmin(bics))]
    best_aic = ks[int(np.argmin(aics))]

    ax.plot(ks, bics, "o-", color="#4c72b0", linewidth=2, markersize=6, label="BIC")
    ax.plot(ks, aics, "s--", color="#dd8800", linewidth=2, markersize=6, label="AIC")
    ax.axvline(
        best_bic,
        color="#4c72b0",
        linestyle=":",
        linewidth=1.5,
        label=f"Best BIC k={best_bic}",
    )
    ax.axvline(
        best_aic,
        color="#dd8800",
        linestyle=":",
        linewidth=1.5,
        label=f"Best AIC k={best_aic}",
    )
    ax.set_xlabel("Number of clusters (k)", fontsize=12)
    ax.set_ylabel("Score (lower = better)", fontsize=12)
    ax.set_title("BIC / AIC — Gaussian Mixture Model", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "bic_aic.png")


def plot_summary(
    k_range: range,
    inertias: list[float],
    silhouettes: list[float],
    db_scores: list[float],
    bics: list[float],
    aics: list[float],
    voted_k: int,
) -> None:
    ks = list(k_range)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Cluster Count Analysis — 20 Newsgroups\nConsensus: k = {voted_k}",
        fontsize=15,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], inertias, "Inertia", "Elbow Method", False, "#4c72b0"),
        (
            axes[0, 1],
            silhouettes,
            "Silhouette Score ↑",
            "Silhouette Analysis",
            True,
            "#55a868",
        ),
        (
            axes[1, 0],
            db_scores,
            "Davies-Bouldin ↓",
            "Davies-Bouldin Index",
            False,
            "#c44e52",
        ),
        (axes[1, 1], bics, "BIC ↓", "BIC (GMM)", False, "#8172b2"),
    ]

    for ax, vals, ylabel, title, higher_better, colour in panels:
        ax.plot(ks, vals, "o-", color=colour, linewidth=2, markersize=5)
        ax.axvline(
            voted_k,
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            label=f"k={voted_k}",
        )
        ax.set_xlabel("k")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    _save(fig, "summary.png")


def plot_tsne(
    X_2d: np.ndarray,
    labels: np.ndarray,
    k: int,
    title: str = "t-SNE",
    filename: str = "tsne.png",
) -> None:
    fig, ax = plt.subplots(figsize=(11, 8))
    colours = cm.tab20(np.linspace(0, 1, k))

    for cid in range(k):
        mask = labels == cid
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=8,
            alpha=0.6,
            color=colours[cid],
            label=f"C{cid}",
        )

    ax.set_title(title, fontsize=13)
    ax.legend(markerscale=2, fontsize=7, ncol=4, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    _save(fig, filename)


def plot_top_terms_heatmap(
    top_terms_per_cluster: dict[int, list[str]],
    k: int,
) -> None:
    all_terms = []
    seen = set()
    for terms in top_terms_per_cluster.values():
        for t in terms:
            if t not in seen:
                all_terms.append(t)
                seen.add(t)

    matrix = np.zeros((k, len(all_terms)))
    for cid, terms in top_terms_per_cluster.items():
        for t in terms:
            if t in seen:
                j = all_terms.index(t)
                matrix[cid, j] = 1.0

    fig, ax = plt.subplots(figsize=(max(12, len(all_terms) * 0.5), max(5, k * 0.4)))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(all_terms)))
    ax.set_xticklabels(all_terms, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"C{i}" for i in range(k)], fontsize=9)
    ax.set_title(f"Top Terms per Cluster (k={k})", fontsize=13)
    plt.tight_layout()
    _save(fig, "top_terms_heatmap.png")
