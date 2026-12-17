# Changelog

## v0.2.0 (2026-12-17)
- **Indexing:** One `param2-embedding` vector per species (1,747) with `index/MANIFEST.json` SHA-256 verification.
- **Honest Confidence & Guardrail Calibration:** Added High/Medium/Low confidence bands, top1-top2 margin checks, `config.json` dev-calibrated thresholds, and removed "zero hallucination" phrasing.
- **Modular Package & Hardening:** Reorganized into `src/bhasha_ilora/`, added 34-state Unicode-aware `intents.py` with multi-state OR and list-only status filtering, `i18n/labels.json` + language override, Markdown/CSV export, 500-char sanitization, and lazy error-class-only logging.
- **Rigorous Evaluation:** Built 290-query species-disjoint Dev/Test benchmark across 106 species and 10 languages + 51 hard out-of-scope queries; added a lexical baseline, bootstrap CIs, and raw prediction logs.
- **Compliance & CI:** Added `scripts/gen_audit.py`, `scripts/gen_ledger.py`, `scripts/render_readme_eval.py`, `scripts/final_audit.py`, `DATA_USE.md`, `pyproject.toml`, `Makefile`, GitHub Actions CI, and 43 offline unit tests.
