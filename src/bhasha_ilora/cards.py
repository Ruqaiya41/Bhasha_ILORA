"""Deterministic Markdown & CSV Decision Card formatter (loads static labels from i18n/labels.json)."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass

from src.bhasha_ilora.confidence import ConfidenceAssessment
from src.bhasha_ilora.config import LABELS_PATH
from src.bhasha_ilora.retriever import SearchHit

_I18N = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
_STATUS_I18N: dict[str, dict[str, str]] = _I18N["statuses"]
_LABELS_I18N: dict[str, dict[str, str]] = _I18N["labels"]

STATUS_BADGE = {
    "Invasive": "🔴 Invasive",
    "Naturalized": "🟡 Naturalized",
    "Casual Alien": "⚪ Casual Alien",
    "Cryptogenic": "🟣 Cryptogenic",
    "Native": "🟢 Native",
}

CONFIDENCE_BADGE = {
    "High": "🟢 High Confidence",
    "Medium": "🟡 Medium Confidence",
    "Low": "🟠 Low Confidence",
}

HAZARD_USES = {"Vertebrate Poison", "Invertebrate Poison"}

UI_LANG_TO_SCRIPT = {
    "Auto (Match Query)": None,
    "English": None,
    "Hindi / Marathi (Devanagari)": "deva",
    "Tamil": "tamil",
    "Telugu": "telugu",
    "Kannada": "kannada",
    "Bengali": "bengali",
    "Malayalam": "malayalam",
    "Gujarati": "gujarati",
    "Punjabi": "gurmukhi",
}


@dataclass(frozen=True)
class FormattedCard:
    """Structured card representation for UI rendering and export."""

    rank: int
    species: str
    status: str
    confidence_band: str
    score: float
    matched_view: str
    markdown: str


def detect_query_script(query: str) -> str | None:
    """Detect Indic script from Unicode block for static localized labels."""
    for ch in query or "":
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            return "deva"
        if 0x0980 <= cp <= 0x09FF:
            return "bengali"
        if 0x0A00 <= cp <= 0x0A7F:
            return "gurmukhi"
        if 0x0A80 <= cp <= 0x0AFF:
            return "gujarati"
        if 0x0B80 <= cp <= 0x0BFF:
            return "tamil"
        if 0x0C00 <= cp <= 0x0C7F:
            return "telugu"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kannada"
        if 0x0D00 <= cp <= 0x0D7F:
            return "malayalam"
    return None


def resolve_script(query: str, language_override: str = "Auto (Match Query)") -> str | None:
    """Resolve UI script from explicit user language override or query Unicode script."""
    if language_override != "Auto (Match Query)":
        return UI_LANG_TO_SCRIPT.get(language_override)
    return detect_query_script(query)


def _lbl(english_label: str, key: str, script: str | None) -> str:
    if script and script in _LABELS_I18N:
        local = _LABELS_I18N[script].get(key)
        if local:
            return f"**{english_label} ({local}):**"
    return f"**{english_label}:**"


def _status_badge(status: str, script: str | None) -> str:
    base = STATUS_BADGE.get(status, status)
    if script and script in _STATUS_I18N:
        local = _STATUS_I18N[script].get(status)
        if local:
            return f"{base} ({local})"
    return base


def _extract_section(text: str, prefix: str) -> str:
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return ""


def _bold_relevant_terms(text: str, query: str, state_filters: list[str] | None) -> str:
    """Bold whole-word state names and relevant query keywords in a single non-overlapping pass."""
    if not text:
        return text

    terms_to_bold: set[str] = set()
    for st in state_filters or []:
        if st and st != "All India":
            terms_to_bold.add(st)

    q_lower = (query or "").lower()
    lang_tags = {
        "hindi": "(hin)", "हिन्दी": "(hin)", "हिंदी": "(hin)",
        "tamil": "(tam)", "தமிழ்": "(tam)",
        "telugu": "(tel)", "తెలుగు": "(tel)",
        "marathi": "(mar)", "मराठी": "(mar)",
        "kannada": "(kan)", "ಕನ್ನಡ": "(kan)",
        "bengali": "(ben)", "বাংলা": "(ben)",
    }
    for key, tag in lang_tags.items():
        if key in q_lower:
            terms_to_bold.add(tag)

    stopwords = {
        "what", "which", "where", "when", "with", "this", "that", "from", "india",
        "species", "called", "list", "there", "about", "commonly", "invaded",
        "ecological", "impacts", "plants", "plant", "control", "erosion",
    }
    for tok in re.findall(r"[A-Za-z]{4,}", q_lower):
        if tok not in stopwords:
            terms_to_bold.add(tok)

    if not terms_to_bold:
        return text

    parts = []
    for term in sorted(terms_to_bold, key=len, reverse=True):
        if term.startswith("(") and term.endswith(")"):
            parts.append(re.escape(term))
        else:
            parts.append(rf"\b{re.escape(term)}\b")

    combined = re.compile("|".join(parts), re.IGNORECASE)
    return combined.sub(lambda m: f"**{m.group(0)}**", text)


def format_header(
    state_filters: list[str],
    status_filter: str,
    total_matching: int,
    confidence: ConfidenceAssessment,
    auto_chips: list[str],
    script: str | None = None,
) -> str:
    """Format scope header, active auto-filter chips, and confidence banner."""
    scope_lbl = _lbl("Active Scope", "scope", script)
    status_lbl = _lbl("Status", "status", script)
    match_lbl = _lbl("Matching ILORA Records", "matching", script)
    scope_str = ", ".join(state_filters) if state_filters else "All India"

    lines = [f"{scope_lbl} {scope_str} | {status_lbl} {status_filter} | {match_lbl} {total_matching}"]
    if auto_chips:
        lines.append(f"**Auto-applied filters (override in dropdowns):** {' · '.join(auto_chips)}")
    if confidence.band == "Low":
        lines.append(
            "> **Low confidence:** verify with a local expert / KVK / forest officer; "
            "these are candidates, not an identification."
        )
    lines.append("_Every fact shown is copied from an ILORA record; match confidence is shown._")
    return "\n\n".join(lines)


def format_species_card(
    hit: SearchHit,
    rank: int,
    confidence_band: str,
    state_filters: list[str] | None = None,
    query: str = "",
    script: str | None = None,
) -> FormattedCard:
    """Format a retrieved ILORA species record as a clean field-ready Decision Card."""
    chunk = hit.chunk
    status = chunk.get("invasion_status", "Unknown")
    badge = _status_badge(status, script)
    conf_badge = CONFIDENCE_BADGE.get(confidence_band, confidence_band)

    common = chunk.get("common_name") or "Not listed"
    vernacular = chunk.get("vernacular_name") or ""
    habit = chunk.get("growth_habit") or "Not listed"
    native_range = chunk.get("native_range") or "Not listed"
    states = chunk.get("states", [])
    uses = list(dict.fromkeys(chunk.get("economic_uses", [])))
    ecoregions = _extract_section(chunk.get("text", ""), "Ecoregions:")
    intro = ""
    if "Introduction:\n" in chunk.get("text", ""):
        intro = chunk["text"].split("Introduction:\n", 1)[1].split("\n", 1)[0].strip()

    hazards = [u for u in uses if u in HAZARD_USES]
    beneficial_uses = [u for u in uses if u not in HAZARD_USES]

    active_states = [s for s in (state_filters or []) if s and s != "All India"]
    if active_states:
        matched_st = [s for s in active_states if s in states]
        other_states = [s for s in states if s not in active_states][:9]
        others_str = f" (Also in: {', '.join(other_states)}{'...' if len(states) > 10 else ''})" if other_states else ""
        reported_txt = _LABELS_I18N[script]["reported_yes"] if script in _LABELS_I18N else "Reported in selected state: Yes"
        state_line = f"**Confirmed in {', '.join(matched_st)}** ({reported_txt}){others_str}"
    elif states:
        raw_states = f"{', '.join(states[:12])}{' (+' + str(len(states) - 12) + ' more)' if len(states) > 12 else ''}"
        state_line = _bold_relevant_terms(raw_states, query, state_filters)
    else:
        state_line = "State-level distribution not available in ILORA"

    data_gaps = []
    if not vernacular:
        data_gaps.append("no vernacular names recorded in ILORA")
    if not states:
        data_gaps.append("no state distribution recorded in ILORA")
    if not ecoregions:
        data_gaps.append("no ecoregion list recorded")
    gaps_str = "; ".join(data_gaps) if data_gaps else "None among core profile fields"

    vernacular_display = _bold_relevant_terms(vernacular, query, state_filters) if vernacular else "Not recorded in ILORA"
    ecoregions_fmt = _bold_relevant_terms(ecoregions, query, state_filters) if ecoregions else "Not listed in ILORA"
    uses_fmt = _bold_relevant_terms(", ".join(beneficial_uses[:8]), query, state_filters) if beneficial_uses else "Not available"

    lines = [
        f"### #{rank}. *{chunk['species']}* | {badge} | {conf_badge}",
        f"**Common Name (ILORA):** {_bold_relevant_terms(common, query, state_filters)} | **Growth Habit:** {habit}",
        f"- {_lbl('Why this match', 'why_match', script)} Matched `{hit.matched_view}` view (`{hit.matched_view_score:.3f}`; aggregated `{hit.score:.3f}`)",
        f"- {_lbl('Vernacular Names (ILORA)', 'vernacular', script)} {vernacular_display} *(Romanized as stored in ILORA)*",
        f"- {_lbl('Distribution in India', 'distribution', script)} {state_line}",
        f"- {_lbl('Habitats / Ecoregions (ILORA)', 'habitats', script)} {ecoregions_fmt}",
        f"- {_lbl('Native Range', 'native_range', script)} {native_range}",
        f"- {_lbl('Economic / Community Uses', 'uses', script)} {uses_fmt}",
        f"- {_lbl('Data gaps in ILORA', 'data_gaps', script)} {gaps_str}",
    ]
    if intro:
        lines.append(f"- {_lbl('Introduction Pathway', 'intro', script)} {intro}")
    if hazards:
        lines.append(f"- {_lbl('Safety Warning', 'warning', script)} {', '.join(hazards)}")

    return FormattedCard(
        rank=rank,
        species=chunk["species"],
        status=status,
        confidence_band=confidence_band,
        score=hit.score,
        matched_view=hit.matched_view,
        markdown="\n".join(lines),
    )


def format_similar_species(
    recs: list[SearchHit],
    state_filters: list[str] | None = None,
    script: str | None = None,
) -> str:
    """Format 'More Like This' ecological recommendations using vector rank."""
    if not recs:
        return "_No similar species found for the selected filter._"

    active_states = [s for s in (state_filters or []) if s and s != "All India"]
    scope = f"in **{', '.join(active_states)}**" if active_states else "across **India**"
    title = _LABELS_I18N[script]["similar"] if script in _LABELS_I18N else "Similar Species"
    lines = [
        f"#### {title} {scope} (Param 2 Vector Neighbours)",
        "_Note: Ranked by Param 2 embedding similarity between full species profiles._",
    ]
    for idx, r in enumerate(recs, 1):
        c = r.chunk
        badge = _status_badge(c.get("invasion_status", ""), script)
        common = f" ({c['common_name']})" if c.get("common_name") else ""
        lines.append(f"- **#{idx}** *{c['species']}*{common}: {badge}")
    return "\n".join(lines)


def format_guardrail_refusal(
    best_score: float,
    threshold: float,
    state_filters: list[str] | None = None,
    empty_filter: bool = False,
    script: str | None = None,
) -> str:
    """Deterministic out-of-scope or empty-filter refusal message."""
    active_states = [s for s in (state_filters or []) if s and s != "All India"]
    if empty_filter:
        scope_text = ", ".join(active_states) if active_states else "the selected filters"
        return (
            "### No Matching Records for Selected Filters\n\n"
            f"The **ILORA** database contains **0 species** matching **{scope_text}**.\n\n"
            "**Try:**\n"
            "- Setting the State or Invasion Status filter back to **All India** / **All**."
        )

    title = (
        _LABELS_I18N[script]["out_of_scope_title"]
        if script in _LABELS_I18N
        else "Out-of-Scope or Insufficient Match"
    )
    extra = ""
    if active_states:
        extra = f"\n- Note: Your State filter is currently set to **{', '.join(active_states)}**. Try setting it to **All India**."
    return (
        f"### {title}\n\n"
        f"No verified match was found in the **ILORA (1,747 Indian vascular plant species)** database "
        f"(top similarity `{best_score:.3f}` < threshold `{threshold:.2f}`).\n\n"
        "**Try:**\n"
        "- Searching by local name, habitat, growth habit, Indian state, or economic use."
        f"{extra}"
    )


def format_management_gap_notice(script: str | None = None) -> str:
    """Explicit anti-hallucination disclosure when user asks for control/eradication methods."""
    title = (
        _LABELS_I18N[script]["mgmt_title"]
        if script in _LABELS_I18N
        else "Verified Scope Notice"
    )
    return (
        f"### {title}\n\n"
        "The **ILORA database** tracks taxonomy, invasion status, Indian state distribution, "
        "habitats/ecoregions, native range, introduction pathways, and economic uses across 1,747 plant species. "
        "**ILORA does not contain chemical, mechanical, or biological control/eradication protocols**, "
        "so this system refuses to invent management advice.\n\n"
        "Please consult ICAR, your State Forest Department, or Krishi Vigyan Kendra (KVK) advisories for weed control methods."
    )


def cards_to_csv_string(cards: list[FormattedCard]) -> str:
    """Serialize formatted cards into a downloadable CSV string for BMC/forest reports."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Rank", "Species", "Invasion_Status", "Confidence_Band", "Score", "Matched_View"])
    for c in cards:
        writer.writerow([c.rank, c.species, c.status, c.confidence_band, f"{c.score:.4f}", c.matched_view])
    return buf.getvalue()
