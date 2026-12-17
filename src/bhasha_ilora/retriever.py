"""Pure Param 2 Single-Vector FAISS retriever with deterministic metadata filters and confidence assessment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.bhasha_ilora.confidence import ConfidenceAssessment, assess_confidence
from src.bhasha_ilora.config import CalibratedConfig, load_calibrated_config
from src.bhasha_ilora.embedder import embed_texts
from src.bhasha_ilora.index import LoadedIndex, load_verified_views_index


@dataclass(frozen=True)
class SearchHit:
    """One ranked species hit from Param 2 Embedding similarity."""

    species: str
    score: float
    matched_view: str
    matched_view_score: float
    chunk: dict[str, Any]


@dataclass(frozen=True)
class RetrievalResult:
    """Full retrieval output including confidence assessment and guardrail status."""

    hits: list[SearchHit]
    confidence: ConfidenceAssessment
    named_match: bool
    empty_filter: bool


def is_named_species_query(query: str, chunk: dict[str, Any]) -> bool:
    """
    Deterministic UI presentation helper: returns True when the query explicitly names
    the top species' scientific binomial or ILORA common name.
    Never alters embedding scores or ranking.
    """
    q_lower = (query or "").lower()
    species_full = chunk["species"].lower()
    parts = species_full.split()
    binomial = " ".join(parts[:2]) if len(parts) >= 2 else species_full

    if re.search(rf"(?<![A-Za-z]){re.escape(binomial)}(?![A-Za-z])", q_lower):
        return True

    common = (chunk.get("common_name") or "").lower().strip()
    if common and len(common) >= 4 and re.search(rf"(?<![A-Za-z]){re.escape(common)}(?![A-Za-z])", q_lower):
        return True

    return False


class IloraRetriever:
    """Pure Param 2 Single-Vector semantic retriever + deterministic ecological metadata filter."""

    def __init__(self, loaded: LoadedIndex | None = None, cfg: CalibratedConfig | None = None) -> None:
        self.loaded = loaded or load_verified_views_index()
        self.cfg = cfg or load_calibrated_config()
        self.chunks = self.loaded.chunks
        self.species_to_idx: dict[str, int] = {c["species"]: idx for idx, c in enumerate(self.chunks)}
        self.species_to_chunk: dict[str, dict[str, Any]] = {c["species"]: c for c in self.chunks}

        all_states: set[str] = set()
        all_statuses: set[str] = set()
        for c in self.chunks:
            all_states.update(c.get("states", []))
            if c.get("invasion_status"):
                all_statuses.add(c["invasion_status"])

        self.available_states = sorted(all_states)
        self.available_statuses = sorted(all_statuses)

    def passes_filters(
        self,
        chunk: dict[str, Any],
        state_filters: list[str] | None = None,
        status_filter: str | None = None,
    ) -> bool:
        """Public deterministic metadata filter (OR semantics across multiple states)."""
        active_states = [s for s in (state_filters or []) if s and s != "All India"]
        if active_states:
            sp_states = set(chunk.get("states", []))
            if not (sp_states & set(active_states)):
                return False
        if status_filter and status_filter != "All":
            if chunk.get("invasion_status", "") != status_filter:
                return False
        return True

    def search_with_vector(
        self,
        q_vec: np.ndarray,
        query: str,
        k: int = 5,
        state_filters: list[str] | None = None,
        status_filter: str | None = None,
        threshold_override: float | None = None,
        mean_pool_weight: float | None = None,
    ) -> RetrievalResult:
        """Rank species purely by Param 2 Embedding cosine similarity over the single-vector index."""
        del mean_pool_weight  # Kept for signature compatibility; single-vector uses direct cosine
        scores, indices = self.loaded.index.search(q_vec.astype(np.float32), len(self.chunks))

        hits: list[SearchHit] = []
        for sc, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if not self.passes_filters(chunk, state_filters=state_filters, status_filter=status_filter):
                continue
            hits.append(
                SearchHit(
                    species=chunk["species"],
                    score=float(sc),
                    matched_view="full_profile",
                    matched_view_score=float(sc),
                    chunk=chunk,
                )
            )
            if len(hits) >= k:
                break

        if not hits:
            conf = assess_confidence([], self.cfg, threshold_override=threshold_override)
            return RetrievalResult(hits=[], confidence=conf, named_match=False, empty_filter=True)

        conf = assess_confidence([h.score for h in hits], self.cfg, threshold_override=threshold_override)
        named = is_named_species_query(query, hits[0].chunk)
        return RetrievalResult(hits=hits, confidence=conf, named_match=named, empty_filter=False)

    def search(
        self,
        query: str,
        k: int = 5,
        state_filters: list[str] | None = None,
        status_filter: str | None = None,
        threshold_override: float | None = None,
    ) -> RetrievalResult:
        """Embed `query` with Param 2 and rank matching ILORA species."""
        if not query or not query.strip():
            conf = assess_confidence([], self.cfg, threshold_override=threshold_override)
            return RetrievalResult(hits=[], confidence=conf, named_match=False, empty_filter=False)
        q_vec = embed_texts([query.strip()], use_cache=True)
        return self.search_with_vector(
            q_vec=q_vec,
            query=query,
            k=k,
            state_filters=state_filters,
            status_filter=status_filter,
            threshold_override=threshold_override,
        )

    def recommend_similar(
        self,
        species_name: str,
        k: int = 3,
        state_filters: list[str] | None = None,
    ) -> list[SearchHit]:
        """Zero-API-call 'More Like This' using reconstructed vector from index/ilora.index."""
        idx = self.species_to_idx.get(species_name)
        if idx is None:
            return []
        sp_vec = self.loaded.index.reconstruct(idx)[None, :].astype(np.float32)
        scores, indices = self.loaded.index.search(sp_vec, min(len(self.chunks), 120))
        recs: list[SearchHit] = []
        for sc, cand_idx in zip(scores[0], indices[0]):
            if cand_idx < 0 or int(cand_idx) == idx:
                continue
            chunk = self.chunks[int(cand_idx)]
            if not self.passes_filters(chunk, state_filters=state_filters, status_filter=None):
                continue
            recs.append(
                SearchHit(
                    species=chunk["species"],
                    score=float(sc),
                    matched_view="full_profile",
                    matched_view_score=float(sc),
                    chunk=chunk,
                )
            )
            if len(recs) >= k:
                break
        return recs
