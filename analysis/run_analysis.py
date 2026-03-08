import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.cluster_analysis import (
    load_corpus,
    build_tfidf,
    run_metric_sweep,
    vote_for_k,
    top_terms_per_cluster,
    analyse_clusters,
    compute_tsne,
    K_MIN,
    K_MAX,
    K_STEP,
    PCA_COMPONENTS,
    RANDOM_STATE,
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


def main() -> None:
    print("=" * 60)
    print("20 NEWSGROUPS — CLUSTER COUNT ANALYSIS")
    print("=" * 60)

    # ── 1. Load corpus ────────────────────────────────────────────────────────
    texts, true_labels, categories = load_corpus()
    documents = [
        {"text": t, "category": c, "label": l}
        for t, c, l in zip(texts, categories, true_labels)
    ]

    # ── 2. TF-IDF + LSA ───────────────────────────────────────────────────────
    X_sparse, X_dense, vectorizer, svd = build_tfidf(texts)

    # ── 3. Metric sweep ───────────────────────────────────────────────────────
    k_range = range(K_MIN, K_MAX + 1, K_STEP)
    results = run_metric_sweep(X_sparse, X_dense, k_range)

    # ── 4. Vote for consensus k ───────────────────────────────────────────────
    consensus_k, votes = vote_for_k(k_range, results)

    print(f"\n{'=' * 60}")
    print("METRIC VOTES")
    print(f"{'=' * 60}")
    for metric, k in votes.items():
        marker = " ◄" if k == consensus_k else ""
        print(f"  {metric:<25} → k = {k}{marker}")
    print(f"\n  CONSENSUS k = {consensus_k}  (true label count = 20)")
    print(f"{'=' * 60}")

    # ── 5. Generate individual plots ──────────────────────────────────────────
    print("\nGenerating plots...")
    ks = list(k_range)
    elbow_idx = ks.index(votes["elbow (inertia)"])

    plot_elbow(k_range, results["inertias"], elbow_idx)
    plot_silhouette(k_range, results["silhouettes"])
    plot_davies_bouldin(k_range, results["db_scores"])
    plot_bic_aic(k_range, results["bics"], results["aics"])
    plot_summary(
        k_range,
        results["inertias"],
        results["silhouettes"],
        results["db_scores"],
        results["bics"],
        results["aics"],
        consensus_k,
    )

    # ── 6. Final fit at consensus k ───────────────────────────────────────────
    print(f"\nFitting final KMeans + GMM at k={consensus_k} ...")

    km_final = MiniBatchKMeans(
        n_clusters=consensus_k,
        init="k-means++",
        max_iter=200,
        random_state=RANDOM_STATE,
    )
    km_labels = km_final.fit_predict(X_sparse)

    gmm_final = GaussianMixture(
        n_components=consensus_k,
        covariance_type="diag",
        max_iter=200,
        random_state=RANDOM_STATE,
    )
    gmm_final.fit(X_dense)
    gmm_probs = gmm_final.predict_proba(X_dense)

    # ── 7. Top terms + cluster report ─────────────────────────────────────────
    top_terms = top_terms_per_cluster(X_sparse, km_labels, vectorizer, consensus_k)
    analyse_clusters(documents, km_labels, gmm_probs, top_terms, consensus_k)

    plot_top_terms_heatmap(top_terms, consensus_k)

    # ── 8. t-SNE visualisation ────────────────────────────────────────────────
    X_2d, sample_idx = compute_tsne(X_dense)
    km_labels_sample = km_labels[sample_idx]
    true_labels_sample = np.array(true_labels)[sample_idx]

    plot_tsne(
        X_2d,
        km_labels_sample,
        consensus_k,
        title=f"t-SNE — KMeans clusters (k={consensus_k})",
        filename="tsne_kmeans.png",
    )
    plot_tsne(
        X_2d,
        true_labels_sample,
        20,
        title="t-SNE — True newsgroup labels (k=20)",
        filename="tsne_true_labels.png",
    )

    # ── 9. Final summary ──────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("FINAL SUMMARY")
    print(f"{'=' * 60}")
    print(f"  True label count   : 20")
    print(f"  Consensus k        : {consensus_k}")
    print(f"  Elbow k            : {votes['elbow (inertia)']}")
    print(f"  Best silhouette k  : {votes['silhouette']}")
    print(f"  Best Davies-Bouldin: {votes['davies_bouldin']}")
    print(f"  Best BIC k         : {votes['bic (gmm)']}")
    print(f"  Best AIC k         : {votes['aic (gmm)']}")
    print(f"\n  Plots saved to     : analysis/plots/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
