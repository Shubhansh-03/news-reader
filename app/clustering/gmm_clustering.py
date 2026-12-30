from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from app.core.config import settings, PROCESSED_DIR

# Matryoshka representation dimension used for GMM clustering.
# Native MRL dimension slicing retains semantic hierarchy directly, eliminating external PCA.
N_MRL_COMPONENTS = settings.MRL_DIM


class FuzzyClustering:

    def __init__(
        self,
        n_clusters: int = settings.N_CLUSTERS,
        mrl_dim: int = N_MRL_COMPONENTS,
        covariance_type: str = settings.CLUSTER_COVARIANCE_TYPE,
        max_iter: int = settings.CLUSTER_MAX_ITER,
        random_state: int = settings.CLUSTER_RANDOM_STATE,
    ) -> None:
        self.n_clusters = n_clusters
        self.mrl_dim = mrl_dim
        self._gmm = GaussianMixture(
            n_components=n_clusters,
            covariance_type=covariance_type,
            max_iter=max_iter,
            random_state=random_state,
            verbose=1,
        )
        self._fitted = False

    def _to_mrl(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Extracts the leading MRL dimensions and normalizes.
        Eliminates the separate PCA step.
        """
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] > self.mrl_dim:
            sliced = embeddings[:, :self.mrl_dim]
            norms = np.linalg.norm(sliced, axis=1, keepdims=True)
            return (sliced / np.maximum(norms, 1e-12)).astype(np.float32)
        return embeddings.astype(np.float32)

    # ── Fit

    def fit(self, embeddings: np.ndarray) -> "FuzzyClustering":
        reduced = self._to_mrl(embeddings)

        print(
            f"Fitting GMM on MRL ({self.mrl_dim}D): {self.n_clusters} components, covariance=diag ..."
        )
        self._gmm.fit(reduced)
        self._fitted = True
        print(f"GMM converged: {self._gmm.converged_}")
        return self

    # ── Predict

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        self._check_fitted()
        reduced = self._to_mrl(embeddings)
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
        reduced = self._to_mrl(embeddings)
        return self._gmm.bic(reduced)

    def aic(self, embeddings: np.ndarray) -> float:
        self._check_fitted()
        reduced = self._to_mrl(embeddings)
        return self._gmm.aic(reduced)

    def save(self) -> None:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path = Path(settings.CLUSTER_MODEL_PATH)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "gmm": self._gmm,
                    "n_clusters": self.n_clusters,
                    "mrl_dim": self.mrl_dim,
                },
                f,
            )
        print(f"Saved clustering model → {path}")

    def load(self) -> "FuzzyClustering":
        path = Path(settings.CLUSTER_MODEL_PATH)
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._gmm = state["gmm"]
        self.n_clusters = state["n_clusters"]
        self.mrl_dim = state.get("mrl_dim", N_MRL_COMPONENTS)
        self._fitted = True
        print(f"Loaded GMM model: {self.n_clusters} clusters (MRL {self.mrl_dim}D)")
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
