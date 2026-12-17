"""Verified FAISS index loader with MANIFEST SHA-256 and dimension checks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss

from src.bhasha_ilora.config import CHUNKS_PATH, MANIFEST_PATH, SINGLE_INDEX_PATH


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class LoadedIndex:
    """Container for verified FAISS index and manifest metadata."""

    index: faiss.Index
    chunks: list[dict[str, Any]]
    manifest: dict[str, Any]


def load_verified_views_index(
    chunks_path: Path = CHUNKS_PATH,
    index_path: Path = SINGLE_INDEX_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> LoadedIndex:
    """
    Load the shipped Single-Vector FAISS index and verify MANIFEST.json.
    Raises RuntimeError if chunks SHA-256, vector dimension, or count mismatches.
    """
    for p in (chunks_path, index_path, manifest_path):
        if not p.exists():
            raise RuntimeError(f"Required index/data artifact missing: {p}. Run `python build_index.py`.")

    chunks: list[dict[str, Any]] = json.loads(chunks_path.read_text(encoding="utf-8"))
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    actual_sha = compute_file_sha256(chunks_path)
    if manifest.get("chunks_sha256") != actual_sha:
        raise RuntimeError(
            f"MANIFEST chunks_sha256 mismatch (expected {manifest.get('chunks_sha256')}, got {actual_sha}). "
            "Rebuild index with `python build_index.py`."
        )

    index = faiss.read_index(str(index_path))
    expected_dim = int(manifest.get("dim", 0))
    if index.d != expected_dim:
        raise RuntimeError(f"MANIFEST dim mismatch (expected {expected_dim}, got {index.d}).")

    if index.ntotal != len(chunks):
        raise RuntimeError(f"Index vector count ({index.ntotal}) != chunk count ({len(chunks)}).")

    return LoadedIndex(index=index, chunks=chunks, manifest=manifest)
