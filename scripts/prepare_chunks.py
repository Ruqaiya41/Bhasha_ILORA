"""Reproducible ILORA 16-CSV -> chunks/ilora_chunks.json data pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.bhasha_ilora.config import CHUNKS_PATH, REPO_ROOT

RAW_DATA_DIR = REPO_ROOT / "data"

TABLE_NAMES = [
    "ILORA_1_SpCategorization",
    "ILORA_2_GeneralInformation",
    "ILORA_3_NativeRange",
    "ILORA_4_Introduction",
    "ILORA_5_EconomicUses",
    "ILORA_6_MarketDynamics",
    "ILORA_7_Habitat",
    "ILORA_8_NaturalizedRange",
    "ILORA_9_Occurrence",
    "ILORA_10_Distribution",
    "ILORA_11_LULC",
    "ILORA_12_Anthrome",
    "ILORA_13_Ecoregions",
    "ILORA_14_Climate",
    "ILORA_15_Summary",
    "ILORA_16_CultivatedSpecies",
]

INVASION_STATUS_MAP = {
    "In": "Invasive",
    "Nt": "Naturalized",
    "CA": "Casual Alien",
    "CG": "Cryptogenic",
    "N": "Native",
}

ECONOMIC_USES_MAP = {
    "0100_Food": "Food",
    "0200_Food_Additives": "Food Additives",
    "0200_Spices/Herbs": "Spices / Herbs",
    "0300_Forage": "Forage",
    "0300_Fodder": "Fodder",
    "0400_Honey": "Honey",
    "0500_InvFood": "Invertebrate Food",
    "0600_Timber": "Timber",
    "0600_EssentialOil": "Essential Oil",
    "0600_Dye": "Dye",
    "0600_Gum": "Gum",
    "0600_Fibre": "Fibre",
    "0600_Lipid": "Lipid",
    "0600_Wax": "Wax",
    "0600_CarvedMaterial": "Carved Material",
    "0600_BarkProducts": "Bark Products",
    "0600_Cosmetic": "Cosmetic",
    "0600_Pesticide/Fertilizer": "Pesticide / Fertilizer",
    "0600_Oil": "Oil",
    "0600_Chemical": "Chemical",
    "0600_Latex/Rubber": "Latex / Rubber",
    "0600_Beads": "Beads",
    "0600_Basket": "Basket",
    "0600_Cane": "Cane",
    "0600_WrappingPaper": "Wrapping Paper",
    "0600_Alcohol": "Alcohol",
    "0700_Fuels": "Fuelwood",
    "0800_SocialUse": "Social Use",
    "0900_VertPoison": "Vertebrate Poison",
    "1000_InvertPoison": "Invertebrate Poison",
    "1100_Medicine": "Medicine",
    "1100_TraditionalMedicine": "Traditional Medicine",
    "1200_Agrooforestry": "Agroforestry",
    "1200_Shade": "Shade",
    "1200_Barrier": "Barrier",
    "1200_SoilImprover": "Soil Improver",
    "1200_ErosionControl": "Erosion Control",
    "1200_Revegetator": "Revegetator",
    "1200_Phytoremedy": "Phytoremedy",
    "1200_LandscapeImprover": "Landscape Improver",
    "1200_GreenManure": "Green Manure",
    "1200_Mulches": "Mulches",
    "1200_LandReclamation": "Land Reclamation",
    "1200_SoilConservation": "Soil Conservation",
    "1200_Amenity": "Amenity",
    "1200_Lawn/Turf": "Lawn / Turf",
    "1200_PollutionControl": "Pollution Control",
    "1200_OrnamentalUse": "Ornamental Use",
    "1300_GeneSource": "Gene Source",
    "1300_ResearchModel": "Research Model",
}


def _safe_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _get_col_with_1(df: pd.DataFrame, species_name: str) -> list[str]:
    sub = df[df["Acc_Species_Name"] == species_name]
    if sub.empty:
        return []
    row = sub.iloc[0]
    ignore = {"id", "acc_species_id", "Acc_Species_Name", "Source", "SOURCE", "index"}
    return [col for col in row.index if row[col] == 1.0 and col not in ignore]


def main(data_dir: Path = RAW_DATA_DIR, output_path: Path = CHUNKS_PATH) -> None:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Raw ILORA CSV directory not found at {data_dir}. "
            "Download the 16 ILORA tables from https://iloradb.wixsite.com/alienflora/data first."
        )

    data = {table: pd.read_csv(data_dir / f"{table}.csv") for table in TABLE_NAMES}
    if "0700_Fuels.1" in data["ILORA_5_EconomicUses"].columns:
        data["ILORA_5_EconomicUses"] = data["ILORA_5_EconomicUses"].drop(columns=["0700_Fuels.1"])

    species_list = data["ILORA_2_GeneralInformation"]["Acc_Species_Name"].dropna().unique()
    all_chunks = []

    for sp in tqdm(species_list, desc="Building ILORA chunks"):
        gen = data["ILORA_2_GeneralInformation"]
        gen_sub = gen[gen["Acc_Species_Name"] == sp]
        row = gen_sub.iloc[0] if not gen_sub.empty else {}

        cat = data["ILORA_1_SpCategorization"]
        cat_sub = cat[cat["Acc_Species_Name"] == sp]
        raw_status = cat_sub.iloc[0].get("Invasion_Status", "") if not cat_sub.empty else ""
        status = INVASION_STATUS_MAP.get(raw_status, raw_status)

        states = _get_col_with_1(data["ILORA_10_Distribution"], sp)
        econ_cols = _get_col_with_1(data["ILORA_5_EconomicUses"], sp)
        clean_uses = list(dict.fromkeys(ECONOMIC_USES_MAP.get(c, c.split("_", 1)[-1].replace("_", " ")) for c in econ_cols))
        eco_cols = _get_col_with_1(data["ILORA_13_Ecoregions"], sp)

        nat = data["ILORA_3_NativeRange"]
        nat_vals = nat[nat["Acc_Species_Name"] == sp]["TDWG_Level2_Names"].dropna().astype(str).tolist()
        native_range = ", ".join(nat_vals)

        intro_df = data["ILORA_4_Introduction"]
        intro_sub = intro_df[intro_df["Acc_Species_Name"] == sp]
        intro_text = _safe_value(intro_sub.iloc[0].get("Introduction_pathways_reported", "")) if not intro_sub.empty else ""

        occ_count = int((data["ILORA_9_Occurrence"]["Acc_Species_Name"] == sp).sum())

        parts = [f"Species: {sp}", f"\nInvasion Status: {status}"]
        info_parts = [f"{c}: {_safe_value(row.get(c, ''))}" for c in ["Common.Name", "Vernacular.Name", "Growth.Habit", "Duration", "Group"] if _safe_value(row.get(c, ""))]
        if info_parts:
            parts.append("\nGeneral Information:\n" + "\n".join(info_parts))
        if intro_text:
            parts.append(f"\nIntroduction:\n{intro_text}")
        if native_range:
            parts.append(f"\nNative Range: {native_range}")
        parts.append(f"\nDistribution: {', '.join(states) if states else 'Not available'}")
        parts.append(f"\nEconomic Uses: {', '.join(clean_uses) if clean_uses else 'Not available'}")
        if eco_cols:
            parts.append(f"\nEcoregions: {', '.join(eco_cols)}")
        parts.append(f"\nOccurrence Records: {occ_count}")

        all_chunks.append({
            "species": sp,
            "text": "\n".join(parts),
            "invasion_status": status,
            "states": states,
            "common_name": _safe_value(row.get("Common.Name", "")),
            "vernacular_name": _safe_value(row.get("Vernacular.Name", "")),
            "growth_habit": _safe_value(row.get("Growth.Habit", "")),
            "economic_uses": clean_uses,
            "native_range": native_range,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_chunks)} chunks to {output_path}")


if __name__ == "__main__":
    main()
