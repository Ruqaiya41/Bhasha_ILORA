"""Application orchestration, input sanitization, removable auto-filters, and safe error logging."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import requests

from src.bhasha_ilora.cards import (
    FormattedCard,
    cards_to_csv_string,
    format_guardrail_refusal,
    format_header,
    format_management_gap_notice,
    format_similar_species,
    format_species_card,
    resolve_script,
)
from src.bhasha_ilora.config import ERROR_LOG_PATH, MAX_QUERY_CHARS
from src.bhasha_ilora.intents import (
    detect_states_in_query,
    detect_status_in_query,
    has_list_intent,
    is_control_method_query,
)
from src.bhasha_ilora.retriever import IloraRetriever

logger = logging.getLogger("bhasha_ilora")
logger.setLevel(logging.INFO)


def _log_error_class(exc: Exception) -> None:
    """Log only the error class (never user query text or raw API bodies)."""
    if not logger.handlers:
        handler = logging.FileHandler(ERROR_LOG_PATH, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    logger.error("Param 2 API call failed with %s", type(exc).__name__)


def sanitize_query(raw_query: str) -> str:
    """Strip control characters and enforce MAX_QUERY_CHARS limit."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", raw_query or "").strip()
    return cleaned[:MAX_QUERY_CHARS]


@dataclass(frozen=True)
class PipelineResponse:
    """Structured pipeline response for UI rendering and file export."""

    results_markdown: str
    similar_markdown: str
    auto_chips: list[str]
    cards: list[FormattedCard]
    csv_export: str


def run_search_pipeline(
    retriever: IloraRetriever,
    query: str,
    state_filters: list[str] | None = None,
    status_filter: str = "All",
    threshold_override: float | None = None,
    language_override: str = "Auto (Match Query)",
    disable_auto_filters: bool = False,
) -> PipelineResponse:
    """Orchestrate cross-lingual Param 2 search, confidence bands, and localized cards."""
    q_clean = sanitize_query(query)
    if not q_clean:
        return PipelineResponse(
            results_markdown="Please enter a plant description, question, or local name.",
            similar_markdown="",
            auto_chips=[],
            cards=[],
            csv_export="",
        )

    script = resolve_script(q_clean, language_override)
    explicit_states = [s for s in (state_filters or []) if s and s != "All India"]
    auto_chips: list[str] = []

    if explicit_states or disable_auto_filters:
        eff_states = explicit_states or ["All India"]
    else:
        detected_states = detect_states_in_query(q_clean, retriever.available_states)
        if detected_states:
            eff_states = detected_states
            for st in detected_states:
                auto_chips.append(f"Auto-State: {st}")
        else:
            eff_states = ["All India"]

    if (status_filter and status_filter != "All") or disable_auto_filters:
        eff_status = status_filter or "All"
    else:
        detected_status = detect_status_in_query(q_clean)
        if detected_status:
            eff_status = detected_status
            auto_chips.append(f"Auto-Status: {detected_status}")
        else:
            eff_status = "All"

    eff_thresh = retriever.cfg.guardrail_threshold if threshold_override is None else float(threshold_override)

    try:
        if is_control_method_query(q_clean):
            res_check = retriever.search(
                query=q_clean,
                k=1,
                state_filters=eff_states,
                status_filter=eff_status,
                threshold_override=eff_thresh,
            )
            if not res_check.confidence.is_out_of_scope and res_check.named_match:
                card = format_species_card(
                    res_check.hits[0],
                    rank=1,
                    confidence_band=res_check.confidence.band,
                    state_filters=eff_states,
                    query=q_clean,
                    script=script,
                )
                md = format_management_gap_notice(script=script) + "\n\n---\n\n" + card.markdown
                return PipelineResponse(
                    results_markdown=md,
                    similar_markdown="",
                    auto_chips=auto_chips,
                    cards=[card],
                    csv_export=cards_to_csv_string([card]),
                )
            return PipelineResponse(
                results_markdown=format_management_gap_notice(script=script),
                similar_markdown="",
                auto_chips=auto_chips,
                cards=[],
                csv_export="",
            )

        is_list = has_list_intent(q_clean)
        fetch_k = 10 if (is_list or eff_states != ["All India"] or eff_status != "All") else 5

        res = retriever.search(
            query=q_clean,
            k=fetch_k,
            state_filters=eff_states,
            status_filter=eff_status,
            threshold_override=eff_thresh,
        )
    except (RuntimeError, requests.RequestException) as exc:
        _log_error_class(exc)
        return PipelineResponse(
            results_markdown=(
                "### Service Temporarily Unavailable\n\n"
                "Could not reach the Param 2 Embedding API. Please verify `PARAM_API_KEY` in `.env` "
                "and try again."
            ),
            similar_markdown="",
            auto_chips=auto_chips,
            cards=[],
            csv_export="",
        )

    if res.confidence.is_out_of_scope:
        return PipelineResponse(
            results_markdown=format_guardrail_refusal(
                res.confidence.top1_score,
                eff_thresh,
                state_filters=eff_states,
                empty_filter=res.empty_filter,
                script=script,
            ),
            similar_markdown="",
            auto_chips=auto_chips,
            cards=[],
            csv_export="",
        )

    hits = res.hits
    # Show single focused card ONLY for High confidence named-species queries without list intent
    if res.named_match and res.confidence.band == "High" and not is_list and eff_states == ["All India"] and eff_status == "All":
        hits = hits[:1]
    elif res.confidence.band == "Low":
        hits = hits[:5]

    total_matching = sum(
        1 for c in retriever.chunks if retriever.passes_filters(c, state_filters=eff_states, status_filter=eff_status)
    )
    header = format_header(
        state_filters=eff_states,
        status_filter=eff_status,
        total_matching=total_matching,
        confidence=res.confidence,
        auto_chips=auto_chips,
        script=script,
    )
    cards = [
        format_species_card(
            h,
            rank=i + 1,
            confidence_band=res.confidence.band,
            state_filters=eff_states,
            query=q_clean,
            script=script,
        )
        for i, h in enumerate(hits)
    ]
    top_species = hits[0].species
    recs = retriever.recommend_similar(species_name=top_species, k=3, state_filters=eff_states)

    full_md = header + "\n\n---\n\n" + "\n\n---\n\n".join(c.markdown for c in cards)
    sim_md = format_similar_species(recs, state_filters=eff_states, script=script)
    return PipelineResponse(
        results_markdown=full_md,
        similar_markdown=sim_md,
        auto_chips=auto_chips,
        cards=cards,
        csv_export=cards_to_csv_string(cards),
    )
