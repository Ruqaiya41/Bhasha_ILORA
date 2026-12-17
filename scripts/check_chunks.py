"""Verify chunks/ilora_chunks.json integrity (1,747 unique species, required fields, no duplicates)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CHUNKS_PATH = Path("chunks/ilora_chunks.json")


def main() -> int:
    if not CHUNKS_PATH.exists():
        print(f"ERROR: {CHUNKS_PATH} not found.")
        return 1

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    species = [c["species"] for c in chunks]
    unique_species = set(species)
    assert len(chunks) == 1747, f"Expected 1747 chunks, got {len(chunks)}"
    assert len(unique_species) == 1747, f"Duplicate species found: {len(chunks) - len(unique_species)}"
    for c in chunks:
        assert c.get("text", "").strip(), f"Empty text for {c.get('species')}"
        assert "states" in c and "invasion_status" in c, f"Missing metadata fields for {c.get('species')}"

    print(f"OK: {len(chunks)} valid chunks, {len(unique_species)} unique species.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
