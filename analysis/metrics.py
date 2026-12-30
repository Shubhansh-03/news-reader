from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

def compute_inertia(
    X: np.ndarray, k_range: range, random_state: int = 42
) -> list[float]:
    inertias = []
    for k in k_range:
        km = MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            max_iter=100,
            random_state=random_state,
        )
        km.fit(X)
        inertias.append(km.inertia_)
        print(f"  k={k:>3}  inertia={km.inertia_:,.1f}")
    return inertias

def compute_silhouette(
    X: np.ndarray, k_range: range, random_state: int = 42, sample_size: int = 3000
) -> list[float]:
    scores = []
    for k in k_range:
        km = MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            max_iter=100,
            random_state=random_state,
        )
        labels = km.fit_predict(X)
        # Subsample for speed
        n = min(sample_size, X.shape[0])
        idx = np.random.default_rng(random_state).choice(X.shape[0], n, replace=False)
        score = silhouette_score(X[idx], labels[idx], metric="cosine")
        scores.append(score)
        print(f"  k={k:>3}  silhouette={score:.4f}")
    return scores


def compute_davies_bouldin(
    X: np.ndarray, k_range: range, random_state: int = 42
) -> list[float]:
    scores = []
    for k in k_range:
        km = MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            max_iter=100,
            random_state=random_state,
        )
        labels = km.fit_predict(X)
        score = davies_bouldin_score(
            X.toarray() if hasattr(X, "toarray") else X, labels
        )
        scores.append(score)
        print(f"  k={k:>3}  davies_bouldin={score:.4f}")
    return scores


def compute_bic_aic(
    X_dense: np.ndarray, k_range: range, random_state: int = 42
) -> tuple[list[float], list[float]]:
    bics, aics = [], []
    for k in k_range:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            max_iter=150,
            random_state=random_state,
            verbose=0,
        )
        gmm.fit(X_dense)
        bics.append(gmm.bic(X_dense))
        aics.append(gmm.aic(X_dense))
        print(f"  k={k:>3}  BIC={gmm.bic(X_dense):,.1f}  AIC={gmm.aic(X_dense):,.1f}")
    return bics, aics


def find_elbow(values: list[float]) -> int:
    n = len(values)
    coords = np.column_stack([np.arange(n), values])

    coords_norm = coords / (coords.max(axis=0) + 1e-10)

    # Line from first to last point
    line_vec = coords_norm[-1] - coords_norm[0]
    line_vec_norm = line_vec / (np.linalg.norm(line_vec) + 1e-10)

    # Perpendicular distance from each point to the line
    vecs = coords_norm - coords_norm[0]
    dists = np.abs(line_vec_norm[0] * vecs[:, 1] - line_vec_norm[1] * vecs[:, 0])

    return int(np.argmax(dists))
