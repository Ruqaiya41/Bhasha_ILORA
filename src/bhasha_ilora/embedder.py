"""Param 2 Embedding API client with batching, retry/backoff, L2 normalization, and call counting."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable

import numpy as np
import requests
from dotenv import load_dotenv

from src.bhasha_ilora.config import PARAM_API_URL, PARAM_MODEL_ID, REPO_ROOT

load_dotenv(REPO_ROOT / ".env")

_QUERY_CACHE: dict[str, np.ndarray] = {}
_API_CALL_COUNT: int = 0


def reset_api_call_count() -> None:
    """Reset the per-run Param 2 API call counter."""
    global _API_CALL_COUNT
    _API_CALL_COUNT = 0


def get_api_call_count() -> int:
    """Return total HTTP calls made to Param 2 Embedding in this process."""
    return _API_CALL_COUNT


def _get_api_key() -> str:
    key = os.getenv("PARAM_API_KEY", "").strip()
    if not key or key == "your_param_api_key_here":
        raise RuntimeError(
            "PARAM_API_KEY is missing. Copy .env.example to .env and paste your key."
        )
    return key


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


def _post_embeddings(
    inputs: str | list[str], timeout: int = 120, max_retries: int = 6
) -> list[list[float]]:
    """Call Param 2 Embedding endpoint with exponential backoff on rate limits and timeouts."""
    global _API_CALL_COUNT
    api_key = _get_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": PARAM_MODEL_ID, "input": inputs}

    delay = 2.0
    for attempt in range(max_retries):
        _API_CALL_COUNT += 1
        try:
            resp = requests.post(PARAM_API_URL, headers=headers, json=payload, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay = min(delay * 2.0, 20.0)
                continue
            raise RuntimeError(f"Param 2 API network/timeout error: {type(exc).__name__}") from exc

        if resp.status_code == 200:
            data = resp.json().get("data", [])
            data_sorted = sorted(data, key=lambda item: item.get("index", 0))
            return [list(item["embedding"]) for item in data_sorted]

        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
            continue

        raise RuntimeError(f"Param 2 API error HTTP {resp.status_code}")

    raise RuntimeError("Param 2 API failed after maximum retries.")


def embed_texts(
    texts: Iterable[str],
    batch_size: int = 16,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Embed texts using Param 2 Embedding and return L2-normalized float32 vectors.
    Falls back to single-item calls if batching is rejected by the server.
    """
    text_list = [t if isinstance(t, str) and t.strip() else " " for t in texts]
    if not text_list:
        return np.empty((0, 0), dtype=np.float32)

    if use_cache and len(text_list) == 1 and text_list[0] in _QUERY_CACHE:
        return _QUERY_CACHE[text_list[0]][None, :]

    all_vectors: list[list[float]] = []
    batching_supported = True

    i = 0
    while i < len(text_list):
        batch = text_list[i : i + batch_size] if batching_supported else [text_list[i]]
        try:
            vecs = _post_embeddings(batch if len(batch) > 1 else batch[0])
            if len(vecs) != len(batch):
                raise RuntimeError("Mismatched batch embedding count.")
            all_vectors.extend(vecs)
            i += len(batch)
        except RuntimeError as exc:
            if batching_supported and len(batch) > 1 and "HTTP 400" in str(exc):
                batching_supported = False
                continue
            raise

    arr = _l2_normalize(np.array(all_vectors, dtype=np.float32))
    if use_cache and len(text_list) == 1:
        _QUERY_CACHE[text_list[0]] = arr[0]
    return arr
