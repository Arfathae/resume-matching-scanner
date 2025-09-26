from __future__ import annotations

import json
import logging
import os
from typing import Tuple, List

import faiss  # type: ignore
import numpy as np

logger = logging.getLogger(__name__)


def l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def load_id_mapping(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_meta(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_or_build_index(
    index_path: str,
    embeddings_path: str,
) -> Tuple[faiss.Index, int]:
    """Load FAISS index if exists, else build IndexFlatIP from embeddings.

    Vectors must be L2-normalized for cosine similarity; IndexFlatIP computes inner products.
    """
    if os.path.exists(index_path):
        logger.info("Loading FAISS index from %s", index_path)
        index = faiss.read_index(index_path)
        dim = index.d
        return index, dim

    logger.info("Building FAISS index from embeddings at %s", embeddings_path)
    embeddings = np.load(embeddings_path).astype(np.float32)
    embeddings = l2_normalize_matrix(embeddings)
    num_rows, dim = embeddings.shape
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    logger.info("Built FAISS index with %d vectors (dim=%d)", num_rows, dim)
    return index, dim


def search_top_k(index: faiss.Index, query_vec: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    D, I = index.search(query_vec.astype(np.float32), k)
    return D[0], I[0]
