"""Centralized, repo-root-anchored configuration for Bhasha-ILORA."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

PARAM_API_URL = os.getenv(
    "PARAM_API_URL", "https://api-3cf4b59f.bharatgen.com/v1/embeddings"
)
PARAM_MODEL_ID = "param2-embedding"

CHUNKS_PATH = REPO_ROOT / "chunks" / "ilora_chunks.json"
INDEX_DIR = REPO_ROOT / "index"
SINGLE_INDEX_PATH = INDEX_DIR / "ilora.index"
MANIFEST_PATH = INDEX_DIR / "MANIFEST.json"
CONFIG_JSON_PATH = REPO_ROOT / "config.json"

EVAL_QUERIES_PATH = REPO_ROOT / "evaluation" / "eval_queries.json"
EVAL_TEST_PATH = REPO_ROOT / "evaluation" / "eval_test.json"
EVAL_RESULTS_PATH = REPO_ROOT / "evaluation" / "eval_results.json"
EVAL_PREDICTIONS_PATH = REPO_ROOT / "evaluation" / "eval_predictions.json"
EVAL_WORST_PATH = REPO_ROOT / "evaluation" / "eval_worst_misses.json"
ERROR_LOG_PATH = REPO_ROOT / "app_errors.log"
LABELS_PATH = REPO_ROOT / "src" / "bhasha_ilora" / "i18n" / "labels.json"

DEFAULT_THRESHOLD = 0.60
DEFAULT_HIGH_CONF = 0.72
DEFAULT_MED_CONF = 0.64
DEFAULT_MEAN_POOL_WEIGHT = 0.0
MAX_QUERY_CHARS = 500


@dataclass(frozen=True)
class CalibratedConfig:
    """Runtime calibration thresholds loaded from config.json (or safe defaults)."""

    guardrail_threshold: float = DEFAULT_THRESHOLD
    high_threshold: float = DEFAULT_HIGH_CONF
    medium_threshold: float = DEFAULT_MED_CONF
    mean_pool_weight: float = DEFAULT_MEAN_POOL_WEIGHT
    margin_min: float = 0.02


def load_calibrated_config(path: Path = CONFIG_JSON_PATH) -> CalibratedConfig:
    """Load dev-calibrated thresholds from config.json if present."""
    if not path.exists():
        return CalibratedConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    return CalibratedConfig(
        guardrail_threshold=float(data.get("guardrail_threshold", DEFAULT_THRESHOLD)),
        high_threshold=float(data.get("high_threshold", DEFAULT_HIGH_CONF)),
        medium_threshold=float(data.get("medium_threshold", DEFAULT_MED_CONF)),
        mean_pool_weight=float(data.get("mean_pool_weight", DEFAULT_MEAN_POOL_WEIGHT)),
        margin_min=float(data.get("margin_min", 0.02)),
    )
