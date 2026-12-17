"""Final self-audit script verifying compliance, reproducibility, tests, and README parity."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.bhasha_ilora.config import (  # noqa: E402
    CHUNKS_PATH,
    CONFIG_JSON_PATH,
    EVAL_QUERIES_PATH,
    EVAL_RESULTS_PATH,
    EVAL_TEST_PATH,
    REPO_ROOT,
)
from src.bhasha_ilora.index import compute_file_sha256, load_verified_views_index  # noqa: E402

FORBIDDEN_TERMS = (
    "torch",
    "transformers",
    "sentence_transformers",
    "sentence-transformers",
    "sklearn",
    "scikit-learn",
    "openai",
    "google-generativeai",
    "rapidfuzz",
    "rank_bm25",
    "Llama",
    "all-MiniLM",
)


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    # 1. No forbidden imports/models in product/config files
    scan_files = [
        REPO_ROOT / "app.py",
        REPO_ROOT / "build_index.py",
        REPO_ROOT / "evaluate.py",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "pyproject.toml",
        *sorted((REPO_ROOT / "src" / "bhasha_ilora").glob("*.py")),
    ]
    found_forbidden = []
    for p in scan_files:
        txt = p.read_text(encoding="utf-8")
        for term in FORBIDDEN_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", txt):
                found_forbidden.append(f"{p.name}:{term}")
    checks.append(("No forbidden imports/models", len(found_forbidden) == 0, ", ".join(found_forbidden) or "Clean"))

    # 2. README numbers match eval_results.json
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    if EVAL_RESULTS_PATH.exists():
        res = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        t = res["locked_test_metrics"]
        expected_vals = [
            str(t["recall_at_1_pct"]),
            str(t["recall_at_5_pct"]),
            str(t["mrr"]),
            str(t["guardrail_f1_pct"]),
            str(res["calibrated_config"]["guardrail_threshold"]),
        ]
        missing = [v for v in expected_vals if v not in readme]
        checks.append(("README numbers == eval_results.json", len(missing) == 0, f"Missing: {missing}" if missing else "Matched"))
    else:
        checks.append(("README numbers == eval_results.json", "NOT YET RUN" in readme, "Marked NOT YET RUN"))

    # 3. Every API call site listed in README audit
    from scripts.gen_audit import find_embed_call_sites

    sites = find_embed_call_sites()
    missing_sites = [f"{s['file']}:{s['function']}" for s in sites if s["function"] not in readme]
    checks.append(("All API call sites in README Audit", len(missing_sites) == 0, ", ".join(missing_sites) or f"{len(sites)} sites audited"))

    # 4. Test split species-disjoint from Dev
    all_q = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    test_q = json.loads(EVAL_TEST_PATH.read_text(encoding="utf-8"))
    dev_sp = {q["expected_species"] for q in all_q if q["split"] == "dev" and q["expected_species"] != "OUT_OF_SCOPE"}
    test_sp = {q["expected_species"] for q in test_q if q["expected_species"] != "OUT_OF_SCOPE"}
    overlap = dev_sp & test_sp
    checks.append(("Dev/Test species disjoint", len(overlap) == 0, f"Dev={len(dev_sp)}, Test={len(test_sp)}, Overlap={len(overlap)}"))

    # 5. Shipped threshold == Dev-tuned threshold
    if CONFIG_JSON_PATH.exists() and EVAL_RESULTS_PATH.exists():
        cfg = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        res = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        eq = float(cfg["guardrail_threshold"]) == float(res["calibrated_config"]["guardrail_threshold"])
        checks.append(("Shipped threshold == tuned threshold", eq, f"{cfg['guardrail_threshold']}"))
    else:
        checks.append(("Shipped threshold == tuned threshold", False, "Missing config.json/eval_results.json"))

    # 6. MANIFEST matches chunks SHA-256
    try:
        loaded = load_verified_views_index()
        sha_ok = loaded.manifest["chunks_sha256"] == compute_file_sha256(CHUNKS_PATH)
        checks.append(("MANIFEST matches chunks", sha_ok, f"{loaded.manifest['view_count']} views, dim={loaded.manifest['dim']}"))
    except Exception as exc:
        checks.append(("MANIFEST matches chunks", False, str(exc)))

    # 7. App imports and builds UI without network
    try:
        import app as app_mod

        demo = app_mod.build_ui()
        checks.append(("UI builds offline", demo is not None, "Gradio Blocks ready"))
    except Exception as exc:
        checks.append(("UI builds offline", False, str(exc)))

    # 8. All >= 40 tests pass
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    m = re.search(r"Ran (\d+) tests", proc.stderr + proc.stdout)
    n_tests = int(m.group(1)) if m else 0
    tests_ok = proc.returncode == 0 and n_tests >= 40
    checks.append(("Unit tests (>=40) pass", tests_ok, f"{n_tests} tests ran, exit={proc.returncode}"))

    print("\n| Check | Status | Details |")
    print("|---|---|---|")
    all_ok = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"| {name} | {status} | {detail} |")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
