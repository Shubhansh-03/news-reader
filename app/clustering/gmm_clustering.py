from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from app.core.config import settings, PROCESSED_DIR

# Reduce to this many dims before GMM.
# 64 retains ~90% of variance in MiniLM embeddings empirically;
N_PCA_COMPONENTS = 64


class FuzzyClustering:

    def __init__(
        self,
        n_clusters: int = settings.N_CLUSTERS,
        covariance_type: str = settings.CLUSTER_COVARIANCE_TYPE,
        max_iter: int = settings.CLUSTER_MAX_ITER,
        random_state: int = settings.CLUSTER_RANDOM_STATE,
    ) -> None:
        self.n_clusters = n_clusters
        self._pca = PCA(n_components=N_PCA_COMPONENTS, random_state=random_state)
        self._gmm = GaussianMixture(
            n_components=n_clusters,
            covariance_type=covariance_type,
            max_iter=max_iter,
            random_state=random_state,
            verbose=1,
        )
        self._fitted = False

    # ── Fit

    def fit(self, embeddings: np.ndarray) -> "FuzzyClustering":
        reduced = self._pca.fit_transform(embeddings)

        print(f"Fitting GMM: {self.n_clusters} components, covariance=diag ...")
        self._gmm.fit(reduced)
        self._fitted = True
        print(f"GMM converged: {self._gmm.converged_}")
        return self

    # ── Predict

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        self._check_fitted()
        reduced = self._pca.transform(embeddings)
        return self._gmm.predict_proba(reduced)

    def dominant_cluster(self, embeddings: np.ndarray) -> np.ndarray:
        return self.predict_proba(embeddings).argmax(axis=1)

    def entropy(self, probs: np.ndarray) -> np.ndarray:
        # Clip to avoid log(0)
        p = np.clip(probs, 1e-10, 1.0)
        return -(p * np.log(p)).sum(axis=1)

    # ── BIC/AIC sweep (used by scripts/run_clustering.py)

    def bic(self, embeddings: np.ndarray) -> float:
        self._check_fitted()
        reduced = self._pca.transform(embeddings)
        return self._gmm.bic(reduced)

    def aic(self, embeddings: np.ndarray) -> float:
        self._check_fitted()
        reduced = self._pca.transform(embeddings)
        return self._gmm.aic(reduced)


    def save(self) -> None:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path = Path(settings.CLUSTER_MODEL_PATH)
        with open(path, "wb") as f:
            pickle.dump(
                {"pca": self._pca, "gmm": self._gmm, "n_clusters": self.n_clusters}, f
            )
        print(f"Saved clustering model → {path}")

    def load(self) -> "FuzzyClustering":
        path = Path(settings.CLUSTER_MODEL_PATH)
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._pca = state["pca"]
        self._gmm = state["gmm"]
        self.n_clusters = state["n_clusters"]
        self._fitted = True
        print(f"Loaded GMM model: {self.n_clusters} clusters")
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model not fitted")


_clustering: FuzzyClustering | None = None


def get_clustering() -> FuzzyClustering:
    global _clustering
    if _clustering is None:
        _clustering = FuzzyClustering()
        _clustering.load()
    return _clustering
