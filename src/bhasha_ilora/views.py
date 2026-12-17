"""Build fluent, ILORA-grounded multi-view sentences per species (tested; not used by the shipped single-vector index)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpeciesView:
    """One semantic view of a single ILORA species."""

    species: str
    view_type: str
    text: str


def _extract_section(text: str, prefix: str) -> str:
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return ""


def _extract_intro(text: str) -> str:
    if "Introduction:\n" in text:
        return text.split("Introduction:\n", 1)[1].split("\n", 1)[0].strip()
    return ""


def _extract_duration_group(text: str) -> tuple[str, str]:
    duration = _extract_section(text, "Duration:")
    group = _extract_section(text, "Group:")
    return duration, group


def build_species_views(chunk: dict[str, Any]) -> list[SpeciesView]:
    """
    Build 2 to 5 fluent natural-language views from verified ILORA fields only.
    View types: names, habitat, uses, range, distribution.
    """
    sp = chunk["species"]
    status = chunk.get("invasion_status", "Alien")
    common = (chunk.get("common_name") or "").strip()
    vernacular = (chunk.get("vernacular_name") or "").strip()
    habit = (chunk.get("growth_habit") or "").strip()
    native_range = (chunk.get("native_range") or "").strip()
    states = chunk.get("states") or []
    uses = list(dict.fromkeys(chunk.get("economic_uses") or []))
    raw_text = chunk.get("text", "")
    ecoregions = _extract_section(raw_text, "Ecoregions:")
    intro = _extract_intro(raw_text)
    duration, group = _extract_duration_group(raw_text)

    views: list[SpeciesView] = []

    # 1. Names view (scientific, common, Romanized vernaculars, status)
    name_parts = [f"{sp} is a {status.lower()} plant species in India"]
    if common:
        name_parts.append(f"commonly known as {common}")
    if vernacular:
        name_parts.append(f"with local vernacular names {vernacular}")
    views.append(SpeciesView(species=sp, view_type="names", text=", ".join(name_parts) + "."))

    # 2. Habitat, ecoregions & growth habit view
    habit_desc = " ".join(p for p in (duration.lower(), habit.lower(), group.lower()) if p).strip() or "vascular plant"
    if ecoregions or habit or duration:
        if ecoregions:
            hab_text = f"{sp} is a {habit_desc} recorded in Indian ecoregions including {ecoregions}."
        else:
            hab_text = f"{sp} is a {habit_desc} recorded in the ILORA database."
        views.append(SpeciesView(species=sp, view_type="habitat", text=hab_text))

    # 3. Economic uses view
    if uses:
        uses_str = ", ".join(uses)
        views.append(
            SpeciesView(
                species=sp,
                view_type="uses",
                text=f"{sp} ({common or sp}) has documented uses including {uses_str}.",
            )
        )

    # 4. Native range & introduction pathway view
    if native_range or intro:
        rng_parts = [f"{sp} is"]
        if native_range:
            rng_parts.append(f"native to {native_range}")
        if intro:
            rng_parts.append(f"and was introduced via {intro.replace(';', ', ')}")
        views.append(SpeciesView(species=sp, view_type="range", text=" ".join(rng_parts) + "."))

    # 5. Distribution & invasion status view
    if states:
        st_str = ", ".join(states)
        views.append(
            SpeciesView(
                species=sp,
                view_type="distribution",
                text=f"{sp} has {status.lower()} status and is distributed across Indian states including {st_str}.",
            )
        )
    else:
        views.append(
            SpeciesView(
                species=sp,
                view_type="distribution",
                text=f"{sp} is categorized as {status.lower()} in India with state-level distribution not available in ILORA.",
            )
        )

    return views
