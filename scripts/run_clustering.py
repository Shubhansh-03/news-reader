import sys
import pickle
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings, PROCESSED_DIR
from app.clustering.gmm_clustering import FuzzyClustering, N_MRL_COMPONENTS
from app.core.data_loader import load_and_preprocess

EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"


def bic_aic_sweep(embeddings: np.ndarray, k_range: range) -> None:
    from sklearn.mixture import GaussianMixture

    print(
        f"\nBIC / AIC sweep on Matryoshka subvectors ({N_MRL_COMPONENTS}D) — fitting GMM for k in",
        list(k_range),
    )
    print(f"{'k':>4}  {'BIC':>12}  {'AIC':>12}")
    print("-" * 32)

    # Native MRL subvector slicing (eliminates external PCA)
    sliced = embeddings[:, :N_MRL_COMPONENTS]
    reduced = sliced / np.maximum(np.linalg.norm(sliced, axis=1, keepdims=True), 1e-12)

    best_bic_k, best_bic = None, float("inf")

    for k in k_range:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=settings.CLUSTER_COVARIANCE_TYPE,
            max_iter=settings.CLUSTER_MAX_ITER,
            random_state=settings.CLUSTER_RANDOM_STATE,
            verbose=0,
        )
        gmm.fit(reduced)
        bic = gmm.bic(reduced)
        aic = gmm.aic(reduced)
        marker = " ◄ best BIC" if bic < best_bic else ""
        if bic < best_bic:
            best_bic = bic
            best_bic_k = k
        print(f"{k:>4}  {bic:>12.1f}  {aic:>12.1f}{marker}")

    print(f"\nRecommended k (lowest BIC): {best_bic_k}")
    print(f"Configured  k (N_CLUSTERS): {settings.N_CLUSTERS}")
    if best_bic_k != settings.N_CLUSTERS:
        print(f"Tip: set N_CLUSTERS={best_bic_k} in .env to use the BIC-optimal value")


def analyse_clusters(
    documents: list[dict],
    probs: np.ndarray,
    n_clusters: int,
) -> None:

    assignments = probs.argmax(axis=1)

    print("\n" + "=" * 60)
    print("CLUSTER ANALYSIS")
    print("=" * 60)

    cluster_docs: dict[int, list[dict]] = defaultdict(list)
    for doc, cluster_id in zip(documents, assignments):
        cluster_docs[cluster_id].append(doc)

    for cid in range(n_clusters):
        docs = cluster_docs[cid]
        if not docs:
            print(f"\nCluster {cid:>2}: EMPTY")
            continue

        cat_counts = Counter(d["category"] for d in docs)
        top_cats = cat_counts.most_common(3)
        top_words = _top_words([d["text"] for d in docs], n=8)

        print(f"\nCluster {cid:>2}  ({len(docs)} docs)")
        print(f"  Top categories : {', '.join(f'{c}({n})' for c, n in top_cats)}")
        print(f"  Top words      : {', '.join(top_words)}")

    entropies = _entropy(probs)
    boundary_indices = np.argsort(entropies)[-10:][::-1]

    print("\n" + "=" * 60)
    print("BOUNDARY DOCUMENTS (highest entropy — most ambiguous)")
    print("=" * 60)
    for idx in boundary_indices:
        doc = documents[idx]
        top2 = np.argsort(probs[idx])[-2:][::-1]
        p0, p1 = probs[idx][top2[0]], probs[idx][top2[1]]
        snippet = doc["text"][:120].replace("\n", " ")
        print(f"\n  [{doc['category']}]  entropy={entropies[idx]:.3f}")
        print(f"  Top clusters: {top2[0]}({p0:.2f})  {top2[1]}({p1:.2f})")
        print(f'  "{snippet}..."')


def _top_words(texts: list[str], n: int = 10) -> list[str]:
    STOPWORDS = {
        "the",
        "a",
        "an",
        "is",
        "it",
        "in",
        "of",
        "to",
        "and",
        "or",
        "that",
        "this",
        "was",
        "for",
        "on",
        "are",
        "with",
        "as",
        "at",
        "be",
        "by",
        "from",
        "have",
        "has",
        "not",
        "but",
        "they",
        "you",
        "he",
        "she",
        "we",
        "i",
        "do",
        "did",
        "can",
        "if",
        "so",
        "about",
        "will",
        "one",
        "more",
        "also",
        "been",
    }
    counts: Counter = Counter()
    for text in texts:
        words = text.lower().split()
        counts.update(
            w.strip(".,!?;:\"'") for w in words if len(w) > 3 and w not in STOPWORDS
        )
    return [w for w, _ in counts.most_common(n)]


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-10, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def main() -> None:
    # ── Load embeddings and documents
    print("Loading embeddings ...")
    if not EMBEDDINGS_PATH.exists():
        print(f"ERROR: {EMBEDDINGS_PATH} not found. Run build_index.py first.")
        sys.exit(1)

    embeddings = np.load(EMBEDDINGS_PATH)
    documents = load_and_preprocess()
    print(f"Embeddings: {embeddings.shape}  Documents: {len(documents):,}")

    bic_aic_sweep(embeddings, k_range=range(10, 31, 2))

    print(f"\nFitting final GMM with k={settings.N_CLUSTERS} ...")
    clustering = FuzzyClustering()
    clustering.fit(embeddings)
    clustering.save()

    print("Computing cluster assignments ...")
    probs = clustering.predict_proba(embeddings)  # (N, k)
    assignments = probs.argmax(axis=1)  # (N,) hard assignment for reference

    assignments_data = {
        "probs": probs,
        "assignments": assignments,
        "doc_ids": [d["id"] for d in documents],
    }

    out_path = Path(settings.CLUSTER_ASSIGNMENTS_PATH)
    with open(out_path, "wb") as f:
        pickle.dump(assignments_data, f)
    print(f"Saved cluster assignments → {out_path}")

    # ── Cluster analysis
    analyse_clusters(documents, probs, settings.N_CLUSTERS)

    print("\n✓ run_clustering.py complete")


if __name__ == "__main__":
    main()
