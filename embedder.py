from __future__ import annotations

import json
import logging
import os
from typing import List

import numpy as np
import requests


logger = logging.getLogger(__name__)


class HFEmbedder:
    """Thin wrapper around Hugging Face Inference API for sentence embeddings.

    Uses `sentence-transformers/all-MiniLM-L6-v2` by default.
    Designed so a local model backend can be swapped in later.
    """

    def __init__(
        self,
        api_key_env_primary: str = "HF_TOKEN",
        api_key_env_fallback: str = "HF_API_KEY",
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        timeout_seconds: int = 20,
    ) -> None:
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        # Prefer HF_TOKEN, fallback to HF_API_KEY for backward compatibility
        self.api_key = os.getenv(api_key_env_primary) or os.getenv(api_key_env_fallback)
        if not self.api_key:
            logger.warning("HF API token not found in environment (HF_TOKEN/HF_API_KEY). Embedding calls will fail.")
        self.url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{self.model_id}"

    def embed(self, text: str) -> np.ndarray:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"inputs": text, "options": {"wait_for_model": True}}
        logger.info("Calling HF embeddings for %d chars", len(text))
        try:
            resp = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=self.timeout_seconds)
        except requests.RequestException as exc:
            logger.exception("HF request failed: %s", exc)
            raise RuntimeError("failed_to_call_hf") from exc

        if resp.status_code == 429:
            # Rate limited - surface as 503 to client
            logger.warning("HF rate limited with 429")
            raise RuntimeError("hf_rate_limited")

        if not resp.ok:
            logger.error("HF error: %s - %s", resp.status_code, resp.text[:200])
            raise RuntimeError("hf_error")

        data = resp.json()
        # all-MiniLM-L6-v2 returns a list of token embeddings; we need a sentence vector.
        # HF API may already return pooled vector depending on pipeline; handle both.
        if isinstance(data, list) and data and isinstance(data[0], list) and isinstance(data[0][0], float):
            # If it's a 2D list, mean-pool across tokens
            arr = np.array(data, dtype=np.float32)
            vec = arr.mean(axis=0)
        elif isinstance(data, list) and data and isinstance(data[0], float):
            vec = np.array(data, dtype=np.float32)
        else:
            logger.error("Unexpected HF response format")
            raise RuntimeError("hf_unexpected_response")

        # L2-normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.astype(np.float32)
