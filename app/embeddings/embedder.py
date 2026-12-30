import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

from app.core.config import settings

if settings.OFFLINE_MODE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import transformers
from sentence_transformers import SentenceTransformer

# Compatibility shim: transformers 5.x refactored get_extended_attention_mask
# which Nomic's custom modeling_hf_nomic_bert expects on PreTrainedModel.
if not hasattr(transformers.PreTrainedModel, "get_extended_attention_mask"):
    def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
        if attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :]
        else:
            raise ValueError(f"Wrong shape for attention_mask: {attention_mask.shape}")
        dt = dtype if dtype is not None else getattr(self, "dtype", torch.float32)
        extended = extended.to(dtype=dt)
        return (1.0 - extended) * torch.finfo(dt).min

    transformers.PreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        if model_name is None:
            if Path(settings.LOCAL_MODEL_PATH).exists():
                model_name = settings.LOCAL_MODEL_PATH
            else:
                model_name = settings.EMBEDDING_MODEL

        # If model_name is a remote ID but local model exists, use local model
        if not Path(model_name).exists() and Path(settings.LOCAL_MODEL_PATH).exists():
            print(f"Directing model load to local path: {settings.LOCAL_MODEL_PATH}")
            model_name = settings.LOCAL_MODEL_PATH

        is_local = Path(model_name).is_dir()
        local_files_only = settings.OFFLINE_MODE or is_local

        print(f"Loading embedding model: {model_name} (local_files_only={local_files_only})")
        self._model = SentenceTransformer(
            model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        # Cap max_seq_length from 8192 to 512 to prevent quadratic OOM on GPU self-attention
        if hasattr(self._model, "max_seq_length"):
            self._model.max_seq_length = settings.EMBEDDING_MAX_SEQ_LENGTH
            print(f"Set model max_seq_length: {self._model.max_seq_length}")

    @staticmethod
    def slice_to_mrl(embeddings: np.ndarray, dim: int = settings.MRL_DIM) -> np.ndarray:
        """
        Natively slices embeddings using Matryoshka Representation Learning (MRL)
        and re-normalizes them for cosine similarity / dot product equivalence.
        """
        if embeddings.ndim == 1:
            vec = embeddings[:dim]
            norm = np.linalg.norm(vec)
            return (vec / max(norm, 1e-12)).astype(np.float32)

        sliced = embeddings[:, :dim]
        norms = np.linalg.norm(sliced, axis=1, keepdims=True)
        return (sliced / np.maximum(norms, 1e-12)).astype(np.float32)

    def encode(
        self,
        texts: list[str] | str,
        is_query: bool = False,
        mrl_dim: int | None = None,
        batch_size: int = settings.EMBEDDING_BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        # Apply asymmetric search prefixes if configured and not already present
        prefix = settings.QUERY_PREFIX if is_query else settings.DOC_PREFIX
        if prefix:
            prefixed_texts = [
                t if t.startswith(("search_query: ", "search_document: ")) else f"{prefix}{t}"
                for t in texts
            ]
        else:
            prefixed_texts = texts

        try:
            embeddings = self._model.encode(
                prefixed_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,  # L2 norm → cosine sim == dot product
                convert_to_numpy=True,
            ).astype(np.float32)
        except torch.cuda.OutOfMemoryError:
            print(f"\n[Warning] CUDA OOM with batch_size={batch_size}. Retrying with batch_size=8 and clearing cache...")
            torch.cuda.empty_cache()
            embeddings = self._model.encode(
                prefixed_texts,
                batch_size=8,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)

        if mrl_dim is not None and mrl_dim < embeddings.shape[1]:
            embeddings = self.slice_to_mrl(embeddings, dim=mrl_dim)

        return embeddings

    def encode_single(
        self,
        text: str,
        is_query: bool = False,
        mrl_dim: int | None = None,
    ) -> np.ndarray:
        return self.encode(
            [text],
            is_query=is_query,
            mrl_dim=mrl_dim,
        )[0]

    def encode_documents(
        self,
        texts: list[str] | str,
        mrl_dim: int | None = None,
        batch_size: int = settings.EMBEDDING_BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        return self.encode(
            texts,
            is_query=False,
            mrl_dim=mrl_dim,
            batch_size=batch_size,
            show_progress=show_progress,
        )

    def encode_query(
        self,
        query: str,
        mrl_dim: int | None = None,
    ) -> np.ndarray:
        return self.encode_single(query, is_query=True, mrl_dim=mrl_dim)


# Module-level singleton — loaded once on first import
_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
