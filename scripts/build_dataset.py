import sys
from pathlib import Path

# Add project root to path so 'app' package is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.data_loader import load_and_preprocess

if __name__ == "__main__":
    docs = load_and_preprocess()
    print(f"Done. {len(docs)} documents ready.")
