from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.data_loader import load_and_preprocess, CATEGORIES
from app.core.config import settings
from analysis.metrics import (
    compute_inertia,
    compute_silhouette,
    compute_davies_bouldin,
    compute_bic_aic,
    find_elbow,
)
from analysis.visualise import (
    plot_elbow,
    plot_silhouette,
    plot_davies_bouldin,
    plot_bic_aic,
    plot_summary,
    plot_tsne,
    plot_top_terms_heatmap,
)

# ── Config ────────────────────────────────────────────────────────────────────
K_MIN = 5
K_MAX = 60
K_STEP = 1  # every integer — we want a fine-grained curve
PCA_COMPONENTS = 64  # same as main app; dense input for GMM
RANDOM_STATE = 42


def load_corpus() -> tuple[list[str], list[int], list[str]]:
    docs = load_and_preprocess()
    texts = [d["text"] for d in docs]
    labels = [d["label"] for d in docs]
    categories = [d["category"] for d in docs]
    print(
        f"Corpus loaded: {len(texts):,} documents, {len(set(labels))} true categories"
    )
    return texts, labels, categories


def build_tfidf(texts: list[str]):
    print("Building TF-IDF matrix...")
    vectorizer = TfidfVectorizer(
        strip_accents="unicode",
        stop_words="english",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,  # log(1+tf) — reduces impact of very frequent terms
        ngram_range=(1, 2),  # unigrams + bigrams capture phrases like "solar flare"
    )
    X_sparse = vectorizer.fit_transform(texts)

    print(f"Applying TruncatedSVD → {PCA_COMPONENTS}D ...")
    svd = TruncatedSVD(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
    normalizer = Normalizer(copy=False)
    lsa = make_pipeline(svd, normalizer)
    X_dense = lsa.fit_transform(X_sparse)
    explained = svd.explained_variance_ratio_.sum()
    print(f"LSA explains {explained:.1%} of variance")

    return X_sparse, X_dense, vectorizer, svd


def run_metric_sweep(X_sparse, X_dense: np.ndarray, k_range: range) -> dict:
    results = {}

    print(f"\n{'=' * 60}")
    print(f"METRIC SWEEP  k={k_range.start}..{k_range.stop - 1}")
    print(f"{'=' * 60}")

    print(f"\n[1/4] Inertia (Elbow Method)")
    results["inertias"] = compute_inertia(X_sparse, k_range, RANDOM_STATE)

    print(f"\n[2/4] Silhouette Score")
    results["silhouettes"] = compute_silhouette(X_dense, k_range, RANDOM_STATE)

    print(f"\n[3/4] Davies-Bouldin Index")
    results["db_scores"] = compute_davies_bouldin(X_dense, k_range, RANDOM_STATE)

    print(f"\n[4/4] BIC / AIC (GMM)")
    results["bics"], results["aics"] = compute_bic_aic(X_dense, k_range, RANDOM_STATE)

    return results


def vote_for_k(k_range: range, results: dict) -> tuple[int, dict]:
    ks = list(k_range)

    elbow_idx = find_elbow(results["inertias"])
    sil_idx = int(np.argmax(results["silhouettes"]))
    db_idx = int(np.argmin(results["db_scores"]))
    bic_idx = int(np.argmin(results["bics"]))
    aic_idx = int(np.argmin(results["aics"]))

    votes = {
        "elbow (inertia)": ks[elbow_idx],
        "silhouette": ks[sil_idx],
        "davies_bouldin": ks[db_idx],
        "bic (gmm)": ks[bic_idx],
        "aic (gmm)": ks[aic_idx],
    }

    count = Counter(votes.values())
    consensus_k = count.most_common(1)[0][0]

    return consensus_k, votes


def top_terms_per_cluster(
    X_sparse,
    labels: np.ndarray,
    vectorizer: TfidfVectorizer,
    k: int,
    n_terms: int = 12,
) -> dict[int, list[str]]:
    terms = vectorizer.get_feature_names_out()
    result = {}
    X_arr = X_sparse.toarray()

    for cid in range(k):
        mask = labels == cid
        if mask.sum() == 0:
            result[cid] = []
            continue
        mean_tfidf = X_arr[mask].mean(axis=0)
        top_idx = mean_tfidf.argsort()[::-1][:n_terms]
        result[cid] = [terms[i] for i in top_idx]

    return result


def analyse_clusters(
    documents: list[dict],
    km_labels: np.ndarray,
    gmm_probs: np.ndarray,
    top_terms: dict[int, list[str]],
    k: int,
) -> None:
    print(f"\n{'=' * 60}")
    print(f"CLUSTER REPORT  (k={k})")
    print(f"{'=' * 60}")

    cluster_docs: dict[int, list] = defaultdict(list)
    for doc, cid in zip(documents, km_labels):
        cluster_docs[cid].append(doc)

    for cid in range(k):
        docs = cluster_docs[cid]
        if not docs:
            continue
        cat_counts = Counter(d["category"] for d in docs)
        top_cats = cat_counts.most_common(3)
        terms = top_terms.get(cid, [])

        print(f"\nCluster {cid:>2}  ({len(docs):>5} docs)")
        print(f"  Top categories : {', '.join(f'{c}({n})' for c, n in top_cats)}")
        print(f"  Top terms      : {', '.join(terms[:8])}")

    # Boundary docs: highest entropy over GMM cluster distribution
    p = np.clip(gmm_probs, 1e-10, 1.0)
    entropies = -(p * np.log(p)).sum(axis=1)
    boundary_idx = np.argsort(entropies)[-8:][::-1]

    print(f"\n{'=' * 60}")
    print("BOUNDARY DOCUMENTS  (highest GMM entropy — most ambiguous)")
    print(f"{'=' * 60}")

    for idx in boundary_idx:
        doc = documents[idx]
        top2 = np.argsort(gmm_probs[idx])[-2:][::-1]
        p0, p1 = gmm_probs[idx][top2[0]], gmm_probs[idx][top2[1]]
        snippet = doc["text"][:150].replace("\n", " ")
        print(f"\n  [{doc['category']}]  entropy={entropies[idx]:.3f}")
        print(f"  Top clusters: C{top2[0]}({p0:.2f})  C{top2[1]}({p1:.2f})")
        print(f'  "{snippet}..."')


def compute_tsne(
    X_dense: np.ndarray, sample_n: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    print(f"\nComputing t-SNE on {min(sample_n, len(X_dense)):,} docs...")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_dense), min(sample_n, len(X_dense)), replace=False)
    X_sub = X_dense[idx]
    X_2d = TSNE(
        n_components=2,
        perplexity=40,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit_transform(X_sub)
    return X_2d, idx
