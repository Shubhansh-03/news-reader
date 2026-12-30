from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import ROOT_DIR, LOCAL_MODEL_DIR


def download_model(target_dir: Path = LOCAL_MODEL_DIR) -> None:
    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "modules.json",
    ]
    is_complete = target_dir.exists() and all((target_dir / f).exists() for f in required_files)

    if is_complete:
        print(f"Offline model already exists and is complete at: {target_dir}")
        return

    print(f"Downloading nomic-ai/nomic-embed-text-v1.5 to {target_dir} for offline use...")
    # Temporarily allow online access if set
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    from sentence_transformers import SentenceTransformer

    target_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
    model.save(str(target_dir))
    print(f"Model saved successfully to {target_dir}")


if __name__ == "__main__":
    download_model()
