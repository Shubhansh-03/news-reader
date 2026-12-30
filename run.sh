#!/usr/bin/env bash
set -e

# Change to project root directory
cd "$(dirname "$0")"

echo "=== News Reader Startup Script ==="

# 1. Setup Virtual Environment if missing
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment in .venv..."
    python3 -m venv .venv
fi

# 2. Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# 3. Configure offline environment variables
export OFFLINE_MODE="${OFFLINE_MODE:-true}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 4. Check dependencies (skip network-dependent pip install if packages already installed)
echo "Checking dependencies..."
if python -c "import fastapi, uvicorn, sentence_transformers, faiss, sklearn" 2>/dev/null; then
    echo "Dependencies already satisfied. Skipping pip network check."
else
    echo "Installing missing dependencies..."
    pip install --default-timeout=15 --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt || {
        echo "Warning: pip install failed. Running offline with existing environment packages."
    }
fi

# 5. Check offline embedding model
if [ ! -d "models/nomic-embed-text-v1.5" ]; then
    if [ "$OFFLINE_MODE" = "true" ]; then
        echo "Note: models/nomic-embed-text-v1.5 not found. Embedder will attempt to load from local cache if present."
    else
        echo "Downloading nomic embedding model for offline use..."
        python scripts/download_model.py
    fi
fi

# 6. Check if indexes/models are built; build if missing
if [ ! -f "faiss_index/index.faiss" ] || [ ! -f "data/processed/embeddings.npy" ]; then
    echo "Building FAISS index (offline)..."
    python scripts/build_index.py
fi

if [ ! -f "data/processed/gmm_model.pkl" ]; then
    echo "Running GMM clustering (offline)..."
    python scripts/run_clustering.py
fi

# 7. Run FastAPI Server
echo "Starting FastAPI server at http://localhost:8000 (offline mode)..."
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
