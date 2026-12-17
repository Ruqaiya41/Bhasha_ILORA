"""Confidence banding and margin-aware guardrail assessment."""

from __future__ import annotations

from dataclasses import dataclass

from src.bhasha_ilora.config import CalibratedConfig


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Rough confidence band and margin for a query result."""

    band: str  # "High", "Medium", "Low"
    top1_score: float
    margin: float
    is_out_of_scope: bool


def assess_confidence(
    scores: list[float],
    cfg: CalibratedConfig,
    threshold_override: float | None = None,
) -> ConfidenceAssessment:
    """
    Classify query confidence using dev-calibrated thresholds and top1-top2 margin.
    Never upgrades a score below guardrail threshold.
    """
    if not scores:
        return ConfidenceAssessment(band="Low", top1_score=0.0, margin=0.0, is_out_of_scope=True)

    top1 = float(scores[0])
    top2 = float(scores[1]) if len(scores) > 1 else 0.0
    margin = max(0.0, top1 - top2)

    thresh = cfg.guardrail_threshold if threshold_override is None else float(threshold_override)
    if top1 < thresh:
        return ConfidenceAssessment(band="Low", top1_score=top1, margin=margin, is_out_of_scope=True)

    if top1 >= cfg.high_threshold and margin >= cfg.margin_min:
        band = "High"
    elif top1 >= cfg.medium_threshold:
        band = "Medium"
    else:
        band = "Low"

    return ConfidenceAssessment(band=band, top1_score=top1, margin=margin, is_out_of_scope=False)
