# News Reader — Semantic Search System

A semantic search engine built on the 20 Newsgroups corpus. Given a natural
language query, it finds the most relevant documents in the corpus, caches the
result so similar future queries don't repeat the work, and exposes everything
through a clean REST API.

---

## What this project does and why

The 20 Newsgroups dataset is a collection of roughly 18,000 Usenet posts from
1993-1994, spread across 20 topic categories ranging from sci.space to
talk.politics.guns to comp.sys.mac.hardware. On the surface it looks like a
tidy classification problem. In practice the categories overlap heavily — a
post about gun legislation sits equally in politics and firearms, a post about
the AIDS epidemic belongs in both sci.med and talk.politics.misc. That messiness
is not a problem to be cleaned up. It is the most interesting thing about the
dataset, and this project is built around it.

The system has four parts that build on each other:

1. The corpus is embedded into a vector space where semantic similarity becomes
   geometric proximity. Two posts about the same topic end up close together
   even if they share no words.

2. Those embeddings are soft-clustered using a Gaussian Mixture Model. Unlike
   K-Means, which forces every document into exactly one cluster, GMM assigns
   each document a probability distribution across all clusters. A post about
   gun legislation might be 45% cluster 7 (politics), 38% cluster 12
   (firearms), and 17% everything else. That distribution is the honest answer.

3. A semantic cache sits in front of the retrieval system. When a query comes
   in, it checks whether a sufficiently similar query has been answered before.
   If it has, it returns the cached result immediately. This means "what causes
   solar flares" and "why do solar flares happen" should be a cache hit — they
   are asking the same thing in different words.

4. A FastAPI service exposes the whole pipeline through three endpoints so it
   can be queried, inspected, and reset over HTTP.

---

## Getting started

The raw data and embedding model are configured to run completely offline without internet connectivity.

You can start everything directly with the runner script:
```bash
./run.sh
```

Or manually:
```bash
python -m venv .venv
source .venv/bin/activate

# Install dependencies if not already installed
pip install -r requirements.txt

# Run offline index creation and clustering pipeline
python scripts/build_index.py
python scripts/run_clustering.py

# Start the API offline
uvicorn app.main:app --reload
```

The server will be running at `http://localhost:8000`.

### Offline Execution & Model Storage
- **Local Model**: Saved in `models/nomic-embed-text-v1.5/` with tokenizer and weights.
- **Offline Mode**: Enabled by default (`OFFLINE_MODE=true`), setting `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so neither the server nor the training scripts make external requests.
- **Initial Download (if setting up on a new machine)**: If the local model directory is ever missing on a new machine, run `python scripts/download_model.py` once while online.

---

## How each part works

### Part 1 — Embedding and vector database

The raw corpus lives in `data/raw/20_newsgroups/` as individual files, one per
post, organised into 20 category folders. Each file contains the full original
Usenet post including RFC-822 headers (From:, Subject:, Path:, Message-ID: and
so on).

The first thing `data_loader.py` does is strip those headers by splitting on
the first blank line. This is not optional — if the headers are left in, the
embedding model learns to associate routing metadata with topics rather than
the actual content of the posts. A document about space exploration should
embed near other space documents because of what it says, not because of which
server it passed through.

After header stripping, `preprocessing.py` applies a second cleaning pass that
removes quoted reply text (lines starting with >), email addresses, separator
lines, and collapses whitespace. Posts shorter than 50 characters or containing
fewer than 5 alphabetic words are discarded entirely — these are usually "+1"
replies or blank acknowledgements with no semantic content worth indexing. Long
posts are truncated at 2000 characters because the embedding model has a 512
token context window and content beyond that point is not captured anyway.

The cleaned documents are embedded using `nomic-ai/nomic-embed-text-v1.5`, an
asymmetric embedding model supporting Matryoshka Representation Learning (MRL).
It produces 768-dimensional vectors with task-specific prefixes (`search_document: `
for corpus posts and `search_query: ` for incoming search queries) and allows native
subvector slicing down to 64 dimensions with negligible fidelity loss.

### Part 2 — Fuzzy clustering

The 20 category labels in the dataset are a human editorial decision, not a
description of the geometric structure of the embedding space. Several
categories are nearly identical semantically. `comp.sys.ibm.pc.hardware` and
`comp.sys.mac.hardware` are both posts about PC hardware troubleshooting. The
Mac versus IBM distinction matters for a classification task but it is largely
invisible in the embedding space. Similarly, `talk.religion.misc` and
`soc.religion.christian` overlap heavily, and `talk.politics.guns`,
`talk.politics.mideast`, and `talk.politics.misc` all share a large common
political vocabulary.

Because of this, the true number of separable clusters in the data is
almost certainly less than 20, and finding it requires evidence rather than
assumption.

The `analysis/` directory contains a standalone analysis pipeline that sweeps
cluster counts from 5 to 35 and evaluates each using four independent metrics:

- **Inertia (elbow method)** — KMeans within-cluster sum of squares. Decreases
  monotonically with k, so we look for the point where the rate of improvement
  flattens. The elbow is found programmatically using the maximum perpendicular
  distance method rather than eyeballing the plot.

- **Silhouette score** — measures how well-separated the clusters are. A score
  near +1 means documents are much closer to their own cluster than to any
  other. The peak value across the sweep is the best k by this metric.

- **Davies-Bouldin index** — the average ratio of within-cluster scatter to
  between-cluster separation. Lower is better. It is less biased than
  silhouette toward convex clusters, which matters here because the GMM
  clusters are not perfectly spherical.

- **BIC and AIC** — information criteria specific to the Gaussian Mixture
  Model. They penalise model complexity, with BIC applying a harder penalty
  than AIC. The minimum of each curve is the k at which adding more components
  stops being worth the cost in model complexity.


For the production model, we leverage **Matryoshka Representation Learning (MRL)**:
the 768-dimensional embeddings are natively sliced to their leading 64 dimensions
(`vec[:64]`) and normalized. This completely eliminates the need for an external,
lossy PCA compression model. The GMM fits directly on these 64-dimensional learned
subvectors, keeping covariance estimation stable and computationally tractable while
retaining the full 768-dimensional embeddings for high-resolution FAISS retrieval.

For each document the GMM produces a vector of probabilities across all
clusters. A post firmly in one topic might look like [0.0, 0.0, 0.91, 0.0,
0.06, ...]. A genuinely ambiguous post about gun legislation might look like
[0.0, 0.38, 0.0, 0.44, 0.0, 0.11, ...]. The Shannon entropy of this
distribution identifies boundary documents — those with high entropy are the
most semantically ambiguous, and they are consistently the most interesting
cases to inspect.

### Part 3 — Semantic cache

A standard cache stores exact query strings and returns a hit only on an
identical match. This misses the obvious case where two users phrase the same
question differently. The semantic cache solves this by storing query
*embeddings* rather than query strings, and checking cosine similarity rather
than string equality.

The cache is implemented from scratch in `app/cache/semantic_cache.py` as a
Python dictionary mapping cluster IDs to lists of `CacheEntry` objects. Each
entry holds the embedded query vector, the original query text, the stored
result, and the dominant cluster of that query.

When a new query arrives, the system computes its embedding and dominant
cluster, then scans only the entries that share that cluster. This is the key
optimisation: instead of comparing the incoming query against every entry in
the cache, it compares against only the fraction of entries in the same
semantic neighbourhood. As the cache grows, lookup time grows at roughly
1/k the rate it would without cluster awareness, where k is the number of
clusters.

Two queries are considered equivalent if their cosine similarity meets or
exceeds a configurable threshold. The default is 0.75, which in practice means
the cache catches clear paraphrases while rejecting queries that are related
but genuinely different. The behaviour at different threshold values is worth
understanding:

## Running with Docker
docker compose up --build

The API will be available at `http://localhost:8000`. The FAISS index and
processed data are mounted as volumes so you do not need to rebuild the image
if you re-run the index scripts.

---

## Running tests
pytest tests/ -v

The tests do not require any artifacts to be built. The cache unit tests use
synthetic random embeddings and the endpoint tests mock the query service
entirely, so the full test suite runs in a few seconds.

---

## Configuration

All tuneable values are in `app/core/config.py` and can be overridden via a
`.env` file in the project root.

| Variable | Default | Description |
|----------|---------|-------------|
| `OFFLINE_MODE` | `true` | When true, forces offline execution and disables external network requests |
| `LOCAL_MODEL_PATH` | `models/nomic-embed-text-v1.5` | Path to local offline embedding model directory |
| `EMBEDDING_MODEL` | `models/nomic-embed-text-v1.5` | Asymmetric MRL embedding model (falls back to HuggingFace ID if missing) |
| `EMBEDDING_DIM` | `768` | Full embedding dimension for FAISS retrieval |
| `MRL_DIM` | `64` | Matryoshka subvector dimension for GMM clustering |
| `N_CLUSTERS` | `35` | Number of GMM components |
| `CACHE_SIMILARITY_THRESHOLD` | `0.70` | Cosine similarity threshold for cache hits |
| `MIN_DOC_LENGTH` | `50` | Minimum character length after cleaning |
| `MAX_DOC_LENGTH` | `2000` | Maximum character length before truncation |
| `DEBUG` | `false` | FastAPI debug mode |
