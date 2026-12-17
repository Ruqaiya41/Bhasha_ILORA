# Bhasha-ILORA Execution Plan

## Goal
Deliver a clean, rule-compliant, reproducible BharatGen Embeddathon 2026 submission powered solely by `param2-embedding`, with multi-view retrieval, calibrated confidence bands, species-disjoint evaluation, >=40 offline unit tests, auto-generated Model Call Audit, Licence & Privacy Ledger, and a passing `scripts/final_audit.py`.

## Architecture & Package Layout
- `src/bhasha_ilora/config.py`: Repo-root anchored `pathlib.Path` constants, `PARAM_API_URL` (env-overridable), `PARAM_MODEL_ID`, `DEFAULT_THRESHOLD`, `CONFIDENCE_BANDS` loaded from `config.json`.
- `src/bhasha_ilora/embedder.py`: `param2-embedding` HTTP client with batching + single-item fallback, 429/timeout exponential backoff, L2 normalization, and call counter.
- `src/bhasha_ilora/views.py`: Fluent multi-view sentence builder (up to 5 views per species from ILORA fields only: names, habitat/ecoregions/habit, economic uses, native range/introduction, distribution/status).
- `src/bhasha_ilora/index.py`: Index & `MANIFEST.json` loader/saver with SHA-256 chunk verification and dimension validation.
- `src/bhasha_ilora/retriever.py`: Pure Param 2 multi-view max-pool (+ optional 0.3 mean-pool calibrated on dev) FAISS `IndexFlatIP` retriever, public `passes_filters()`, and zero-API `recommend_similar()`.
- `src/bhasha_ilora/intents.py`: Unicode-aware state detection across all 34 ILORA states (suffix allow-list, multi-state OR, West Bengal/Odisha/Uttarakhand/Delhi/J&K/Ladakh/Telangana), list-intent-only auto status filtering with negation guard, and broadened control-method detection.
- `src/bhasha_ilora/confidence.py`: Top-1 score, Top-1 minus Top-2 margin, dev-calibrated High/Medium/Low confidence bands, and margin-aware guardrail thresholding.
- `src/bhasha_ilora/cards.py` + `src/bhasha_ilora/i18n/labels.json`: Static localized labels in 8 Indic scripts, confidence badges, "Why this match" (matched view + score), "Data gaps in ILORA", and CSV/Markdown export helpers.
- `src/bhasha_ilora/pipeline.py`: End-to-end orchestration with 500-char query cap, sanitization, removable auto-filter chips, lazy error-class-only logging (no user text logged), and safe API error handling.
- `app.py`: Pure Gradio UI (`share=False`, `GRADIO_ANALYTICS_ENABLED=False`, language override selector, query-assist chips, 10 curated examples, Markdown/CSV export).

## Scripts & Tooling
- `scripts/prepare_chunks.py`: Reproducible ILORA 16-CSV -> `chunks/ilora_chunks.json` pipeline.
- `scripts/check_chunks.py`: Validates 1,747 unique species chunks.
- `scripts/gen_audit.py`: Statically scans `src/`, `app.py`, `build_index.py`, `evaluate.py` for all `embed_texts`/`_post_embeddings` call sites and updates `README.md`.
- `scripts/gen_ledger.py`: Generates dependency SPDX licence rows from installed package metadata and updates `README.md`.
- `scripts/render_readme_eval.py`: Regenerates `README.md` Section 6 evaluation tables & computed observations from `eval_results.json`.
- `scripts/final_audit.py`: Verifies zero forbidden imports, README-JSON parity, audit completeness, dev/test species disjointness, tuned=shipped threshold, MANIFEST integrity, UI offline build, and all >=40 tests passing.

## Evaluation Plan (`evaluate.py`)
- Species-disjoint `dev` and `test` splits (`eval_queries.json` + held-out `eval_test.json` with SHA-256 in `eval_results.json`).
- >=300 in-scope queries over >=100 distinct species across `en, hi, mr, bn, ta, te, kn, ml, gu, pa`; >=50 out-of-scope & adversarial queries.
- Baselines: (i) lexical token overlap, (ii) single-vector-per-species Param 2, (iii) multi-view Param 2 (+ ablations).
- Metrics: Recall@1/3/5, MRR, nDCG@5, bootstrap 95% CIs, guardrail P/R/F1 & score gap, confidence band calibration, p50/p95 latency, API call count, and 20 worst misses.
