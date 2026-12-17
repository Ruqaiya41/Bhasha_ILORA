"""Build and save the checkpointed Single-Vector FAISS index and MANIFEST.json."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import faiss
import numpy as np
from tqdm import tqdm

from src.bhasha_ilora.config import CHUNKS_PATH, INDEX_DIR, MANIFEST_PATH, PARAM_MODEL_ID, SINGLE_INDEX_PATH
from src.bhasha_ilora.embedder import embed_texts
from src.bhasha_ilora.index import compute_file_sha256

CHECKPOINT_PATH = INDEX_DIR / "checkpoint_single.npy"


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunks_sha = compute_file_sha256(CHUNKS_PATH)

    texts = [c["text"] for c in chunks]
    total = len(texts)
    print(f"Building Single-Vector index for {total} species...")

    completed: list[np.ndarray] = []
    start_idx = 0
    if CHECKPOINT_PATH.exists():
        saved = np.load(CHECKPOINT_PATH)
        if 0 < len(saved) < total:
            completed.append(saved)
            start_idx = len(saved)
            print(f"Resuming from checkpoint: {start_idx}/{total}")

    batch_size = 16
    for i in tqdm(range(start_idx, total, batch_size), desc="Embedding ILORA profiles"):
        batch = texts[i : i + batch_size]
        vecs = embed_texts(batch, batch_size=batch_size, use_cache=False)
        completed.append(vecs)
        if ((i - start_idx) // batch_size + 1) % 10 == 0:
            np.save(CHECKPOINT_PATH, np.vstack(completed))

    embeddings = np.vstack(completed).astype(np.float32)
    assert len(embeddings) == total, f"Expected {total} vectors, got {len(embeddings)}"

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(SINGLE_INDEX_PATH))

    manifest = {
        "model_id": PARAM_MODEL_ID,
        "index_type": "single_vector",
        "dim": dim,
        "view_count": total,
        "species_count": len(chunks),
        "chunks_sha256": chunks_sha,
        "built_at_utc": datetime.now(UTC).isoformat(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    print(f"Saved {SINGLE_INDEX_PATH} ({total} vectors, dim={dim}) and {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
