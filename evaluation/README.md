# Evaluation Artifacts

Run `python evaluate.py` from the project root (needs `PARAM_API_KEY`). It reads and writes the files in this folder.

- `eval_queries.json`: 290 queries (151 Dev / 139 Test) over 106 ILORA species and 10 languages, including 51 out-of-scope queries.
- `eval_test.json`: the held-out, species-disjoint Test split (SHA-256 recorded in `eval_results.json`).
- `eval_predictions.json`: product outputs for the Test split (top-5 species and confidence label, or refusal).
- `eval_results.json`: Recall@1/3/5, MRR, nDCG@5, bootstrap 95% CIs, guardrail precision/recall/F1, latency and the lexical baseline.
- `eval_worst_misses.json`: the 20 highest-scoring misses.

Predictions come from the retriever with auto-filters, not the full UI pipeline.
