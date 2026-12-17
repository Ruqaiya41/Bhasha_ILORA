# Bhasha-ILORA: Cross-Lingual Alien & Invasive Flora Decision Support

> **Rule-Compliance Checklist:**
> - [x] **Sole AI Model:** `param2-embedding` (BharatGen Param 2 Embedding API) is the **only** AI model in the product.
> - [x] **Zero Forbidden Models:** Zero LLMs, zero other embedding models, zero AI re-rankers, zero translation/STT models, zero BM25/TF-IDF/fuzzy scoring.
> - [x] **Pure Cosine Ranking:** Final ranking is pure `param2-embedding` cosine similarity (one full-profile vector per species) + explicit user-overridable UI filters.
> - [x] **Honest Scope & Confidence:** Every fact shown is copied from an ILORA record; match confidence (High / Medium / Low) is shown.

---

## 1. Pitch & Who It Helps
Invasive alien species are a pressing concern in India, and their identification, distribution and management require reliable, accessible information. 
India's Updated National Biodiversity Strategy and Action Plan 2024-2030 includes the management of invasive alien species among its national biodiversity targets [1]. 
The Wild Life (Protection) Act, as amended in 2022, allows the Central Government, by notification, to regulate or prohibit the import, trade, possession or proliferation of 
invasive alien species that pose a threat to wild life or habitat in India (Section 62A) [2]. 
Biological invasions cost the Indian economy an estimated US$127.3 billion based on observed and high-reliability records, rising to US$182.6 billion 
when potential and low-reliability estimates are included, over 1960-2020 [3].
<br>
**Bhasha-ILORA** lets **forest range officers, Biodiversity Management Committees (BMCs), farmers, and ecological researchers** search **1,747 Indian vascular plant records** from the ILORA database in **English and Indian languages**. Users query by local/common name, habitat, state, or economic use and receive structured species cards copied from ILORA records, with data-gap notes and a `High` / `Medium` / `Low` confidence label.

> **Confidence labels are rough guides, not probabilities.** On the test split they do not rank accuracy reliably (Section 6.2). Verify any identification with a local expert.

*(Note: ILORA has no leaf/flower morphology; this tool cannot identify a plant from appearance.)*


<sub>[1] Ministry of Environment, Forest and Climate Change, Government of India, "India's Updated National Biodiversity Strategy and Action Plan 2024-2030," 2024. <br>
[2] Government of India, The Wild Life (Protection) Act, 1972, as amended by the Wild Life (Protection) Amendment Act, 2022, Sections 2(16A) and 62A.<br>
[3] Bang, A., Cuthbert, R.N., Haubrock, P.J. et al. Massive economic costs of biological invasions despite widespread knowledge gaps: a dual setback for India. Biol Invasions 24, 2017–2039 (2022). https://doi.org/10.1007/s10530-022-02780-z</sub>

---

### Languages tested

| Language | All queries (Dev + Test) | Locked Test, in scope |
|---|---|---|
| English | 224 | 101 |
| Hindi | 16 | 4 |
| Marathi | 9 | 2 |
| Tamil | 8 | 1 |
| Telugu | 8 | 2 |
| Bengali | 7 | 2 |
| Kannada | 6 | 1 |
| Malayalam | 6 | 1 |
| Gujarati | 3 | 0 |
| Punjabi | 3 | 0 |

"All queries" includes out-of-scope ones. Per-language samples are small, so treat per-language scores as indicative only.

---

## 2. Quickstart (60-Second Local Demo)

```bash
# Requires Python 3.12 or newer
pip install -r requirements.txt
cp .env.example .env     # Windows: copy .env.example .env ; add your PARAM_API_KEY from https://techfest26.bharatgen.com/
python app.py            # opens local Gradio UI at http://127.0.0.1:7860 (share=False)
```

To create a temporary public demo link, set the environment variable `BHASHA_SHARE=1` before `python app.py` (PowerShell: `$env:BHASHA_SHARE="1"`). The link works only while the app is running.

---

## 3. Architecture

```text
User query (Indian language or English)
        |
        v
Clean text (max 500 characters) + detect state / status words
        |
        v
Param 2 Embedding API  (1 call per new query)
        |
        v
FAISS cosine search over 1,747 species vectors
        |
        v
State / status filters
        |
        v
Out-of-scope check (score below 0.64?)
   |                              |
  yes                             no
   v                              v
Polite refusal        Species cards + confidence label
                      + similar species + CSV / Markdown download
```

---

---

## 4. Project Structure

```text
bhasha_ILORA/
├── src/bhasha_ilora/
│   ├── config.py             # Repo-root paths, env-overridable PARAM_API_URL, CalibratedConfig
│   ├── embedder.py           # Param 2 API client (batching, 429/timeout retry, L2 norm, call counter)
│   ├── views.py              # Sentence-view builder (tested, not used by the shipped index)
│   ├── index.py              # FAISS index loader + MANIFEST.json SHA-256 verification
│   ├── retriever.py          # Pure Param 2 single-vector retriever + passes_filters()
│   ├── intents.py            # Unicode-aware 34-state detection, list-only status, control regexes
│   ├── confidence.py         # High / Medium / Low confidence bands & margin-aware guardrail
│   ├── cards.py              # Static localized cards (8 Indic scripts), Why-match, Data-gaps, CSV export
│   ├── pipeline.py           # Orchestration, auto-filter chips, safe error-class-only logging
│   └── i18n/labels.json      # Static UI labels (AI-drafted at dev time, native-speaker review pending)
├── scripts/
│   ├── prepare_chunks.py     # Reproducible 16-CSV -> chunks/ilora_chunks.json pipeline
│   ├── check_chunks.py       # Verifies 1,747 unique species chunks
│   ├── gen_eval_v2.py        # Generates species-disjoint 290-query Dev/Test benchmark
│   ├── gen_audit.py          # Statically scans codebase and updates Section 5
│   ├── gen_ledger.py         # Pulls installed SPDX licences and updates Section 7
│   ├── render_readme_eval.py # Regenerates Section 6 from eval_results.json
│   └── final_audit.py        # End-to-end compliance & verification gate
├── tests/test_all.py         # 43 offline unit tests (mocked Param 2 embedder)
├── app.py                    # Pure Gradio UI (share=False, GRADIO_ANALYTICS_ENABLED=False)
├── build_index.py            # Checkpointed single-vector index builder
├── evaluate.py               # Dev calibration + Locked Test evaluation vs. baselines
├── config.json               # Dev-calibrated thresholds loaded at runtime
├── evaluation/
│   ├── eval_queries.json     # 290 queries (106 species, 10 languages, includes 51 out-of-scope)
│   ├── eval_test.json        # Held-out species-disjoint Test split (SHA-256 in eval_results.json)
│   ├── eval_results.json     # Saved evaluation metrics
│   ├── eval_predictions.json # Raw per-query test predictions (top-5 or refusal)
│   └── eval_worst_misses.json# Top 20 highest-scoring misses
├── chunks/ilora_chunks.json  # Derived ILORA species profiles (raw CSVs excluded)
├── index/                    # ilora.index (1,747 species vectors), MANIFEST.json
├── pyproject.toml / Makefile / requirements.txt / .pre-commit-config.yaml / .github/workflows/ci.yml
├── DATA_USE.md / NOTICE / CITATION.cff / LICENSE / CHANGELOG.md
```

---

## 5. Model Call Audit (Auto-Generated by `scripts/gen_audit.py`)

### 5.1 Product Runtime & Index/Eval Call Sites

| File | Function | Model | When Called | Purpose | Calls / Query |
|---|---|---|---|---|---|
| `build_index.py` | `main` | `param2-embedding` | Offline index build | Embeds 1,747 ILORA species profiles into FAISS index | 0 at runtime |
| `evaluate.py` | `_embed_queries_batched` | `param2-embedding` | Offline evaluation | Batches Dev/Test queries & probes uncached/cached latency | 0 at runtime |
| `evaluate.py` | `main` | `param2-embedding` | Offline evaluation | Computes 6-language + unrelated cross-lingual similarity matrix | 0 at runtime |
| `src/bhasha_ilora/embedder.py` | `embed_texts` | `param2-embedding` | Offline & Runtime | Batched L2-normalized embedding helper | 1 per query (cached if repeated) |
| `src/bhasha_ilora/retriever.py` | `IloraRetriever.search` | `param2-embedding` | At user query time | Embeds user query for Single-Vector FAISS search | 1 |
| `src/bhasha_ilora/retriever.py` | `IloraRetriever.recommend_similar` | **None** | At user query time | Reuses vectors stored in `index/ilora.index` | **0** |

*Zero LLMs, zero external STT/translation APIs, zero other embedding models, and zero AI re-rankers run in the product.*

### 5.2 Deterministic Non-AI Components
- `is_named_species_query()` (`src/bhasha_ilora/retriever.py`): UI presentation helper only (never alters scores or ranking).
- `detect_states_in_query()`, `detect_status_in_query()`, `has_list_intent()`, `is_control_method_query()` (`src/bhasha_ilora/intents.py`): Unicode-aware regexes.
- `src/bhasha_ilora/i18n/labels.json` & `src/bhasha_ilora/cards.py`: Static localized label lookup & Markdown/CSV formatting.

### 5.3 Development-Time Tooling (Not Part of Product Runtime)
- An AI coding assistant was used at development time to draft static UI labels in `src/bhasha_ilora/i18n/labels.json` (native-speaker review pending), help author multilingual evaluation queries in `evaluation/eval_queries.json`, and refactor modules. Zero assistant calls exist in the product runtime.
---

## 6. Evaluation Results (Auto-Generated by `scripts/render_readme_eval.py`)

Evaluated on **290 queries** (**106 distinct ILORA species**: 53 Dev / 53 species-disjoint Locked Test, held-out `evaluation/eval_test.json` SHA-256 `2c9a4a5ca8e9...`). Threshold (`0.64`) and confidence bands (`High >= 0.74`, `Medium >= 0.69`) were calibrated strictly on Dev.

### 6.1 Locked Test Split: Shipped Single-Vector Param 2 vs. Baselines

| System / Baseline | R@1 (95% CI) | R@3 | R@5 (95% CI) | MRR | nDCG@5 |
|---|---|---|---|---|---|
| **Single-Vector Param 2 (Shipped, `param2-embedding`)** | **21.05%** (14.0-28.9%) | **35.96%** | **49.12%** (40.4-57.9%) | **0.3072** | **0.3525** |
| Non-AI Lexical Token Overlap | 79.82% | - | 87.72% | - | - |
| Ablation: Single-Vector without Auto-Filters | 20.18% | - | 49.12% | 0.3023 | - |

### 6.2 Guardrail, Confidence Calibration & Latency (Locked Test)
- **Guardrail (`th=0.64`):** Precision **100.0%**, Recall **88.0%**, F1 **93.62%**, Median In/Out Score Gap **`0.2025`**.
- **Latency & API Budget:** Uncached p50 **`330.2 ms`**, p95 **`486.2 ms`**, Cached **`0.0009 ms`**, Total API calls in eval: `27`.
- **Confidence labels are rough guides, not probabilities.** Test R@5 by label (it does not rise steadily from Low to High): `High`: 60.9% (n=23), `Low`: 66.7% (n=6), `Medium`: 44.7% (n=85)

### 6.3 Per-Language & Per-Query-Type Breakdown (Locked Test)

| Language | Queries | Param 2 R@1 | Param 2 R@3 | Param 2 R@5 | Lexical R@5 |
|---|---|---|---|---|---|
| `bn` | 2 | 1/2 | 1/2 | 1/2 | 0/2 |
| `en` | 101 | 23/101 | 38/101 | 51/101 | 100/101 |
| `hi` | 4 | 0/4 | 1/4 | 1/4 | 0/4 |
| `kn` | 1 | 0/1 | 0/1 | 1/1 | 0/1 |
| `ml` | 1 | 0/1 | 0/1 | 0/1 | 0/1 |
| `mr` | 2 | 0/2 | 1/2 | 1/2 | 0/2 |
| `ta` | 1 | 0/1 | 0/1 | 0/1 | 0/1 |
| `te` | 2 | 0/2 | 0/2 | 1/2 | 0/2 |

| Query Type | Queries | Param 2 R@1 | Param 2 R@5 |
|---|---|---|---|
| `colloquial_name` | 66 | 16/66 | 38/66 |
| `habitat_use` | 48 | 8/48 | 18/48 |

### 6.4 Cross-Lingual Alignment Matrix (*Water Hyacinth* vs. Unrelated)

| | `en` | `hi` | `mr` | `ta` | `bn` | `te` | `unrelated` |
|---|---|---|---|---|---|---|---|
| **`en`** | 1.000 | 0.778 | 0.803 | 0.763 | 0.686 | 0.723 | 0.365 |
| **`hi`** | 0.778 | 1.000 | 0.886 | 0.790 | 0.781 | 0.735 | 0.377 |
| **`mr`** | 0.803 | 0.886 | 1.000 | 0.830 | 0.753 | 0.755 | 0.379 |
| **`ta`** | 0.763 | 0.790 | 0.830 | 1.000 | 0.753 | 0.818 | 0.371 |
| **`bn`** | 0.686 | 0.781 | 0.753 | 0.753 | 1.000 | 0.787 | 0.385 |
| **`te`** | 0.723 | 0.735 | 0.755 | 0.818 | 0.787 | 1.000 | 0.370 |
| **`unrelated`** | 0.365 | 0.377 | 0.379 | 0.371 | 0.385 | 0.370 | 1.000 |

### 6.5 Computed Key Observations
- **Indic Cross-Lingual Lift:** Across all Indic-script test queries, Single-Vector Param 2 achieves **38.5% (5/13) R@5** vs. **0.0% (0/13)** for non-AI lexical matching.
- **Where Lexical Wins:** Over all in-scope test queries, plain word matching scores higher (87.72% vs. 49.12% R@5), largely on English queries that reuse ILORA wording. It found none of the Indic-script queries, but that sample is small.
- **Worst Misses Audit:** Top 20 highest-scoring misses are saved in `evaluation/eval_worst_misses.json` and raw predictions in `evaluation/eval_predictions.json`.
---

## 7. Licence & Privacy Ledger (Auto-Generated by `scripts/gen_ledger.py`)

| Component / Source | Version | Licence / Terms | Attribution & Scope | Personal-Data Risk |
|---|---|---|---|---|
| **ILORA v1.0 / v1.1** (`chunks/`, `index/`) | 2021 | No explicit SPDX licence in Pant et al. (2021) / DOAJ ('freely accessible') | Pant, V. et al. (2021), *Ecological Solutions and Evidence*, 2(2), e12105; derived artifacts for hackathon evaluation only (see `DATA_USE.md`) | None (botanical records only) |
| **Param 2 Embedding API** (`param2-embedding`) | 2026 | BharatGen Embeddathon 2026 API Terms | BharatGen (`https://techfest26.bharatgen.com/`) | Low (query text sent to BharatGen API; not stored by this app) |
| **Bhasha-ILORA Code** | 0.2.0 | MIT License (`LICENSE`) | Bhasha-ILORA Contributors (`NOTICE`, `CITATION.cff`) | None |
| **Gradio UI & Theme Fonts** | `share=False` by default | Apache-2.0 (`GRADIO_ANALYTICS_ENABLED=False`) | Local server by default (Gradio share relay only if `BHASHA_SHARE=1`; no telemetry); `gr.themes.Soft()` may load Google Fonts from browser CDN | None (no query logging; error class only in `app_errors.log`) |
| `pandas` | `3.1.2` | BSD-3-Clause | Open-source Python dependency (`requirements.txt`) | None |
| `numpy` | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Open-source Python dependency (`requirements.txt`) | None |
| `faiss-cpu` | `1.16.1` | MIT | Open-source Python dependency (`requirements.txt`) | None |
| `gradio` | `6.33.1` | Apache-2.0 | Open-source Python dependency (`requirements.txt`) | None |
| `requests` | `2.34.2` | Apache-2.0 | Open-source Python dependency (`requirements.txt`) | None |
| `tqdm` | `4.70.2` | MPL-2.0 AND MIT | Open-source Python dependency (`requirements.txt`) | None |
| `python-dotenv` | `1.2.4` | BSD-3-Clause | Open-source Python dependency (`requirements.txt`) | None |
---

## 8. Limitations & Roadmap

- **ILORA Data Limits:** 33% (583/1,747) of species have vernacular names (all Romanized), 49% (859/1,747) lack state-level distribution tables, and ILORA contains no leaf/flower morphology.
- **Native-Speaker Review:** Static UI labels in `src/bhasha_ilora/i18n/labels.json` were drafted with a dev-time AI assistant and await native-speaker review.
- **Roadmap:** Community-contributed Indic-script vernacular synonyms, native-speaker label review, and expanded evaluation across all 22 scheduled Indian languages.

---

## 9. Reproduce Everything

Raw ILORA `.csv` files are **not** shipped in this repository (see `DATA_USE.md` to download from [iloradb.wixsite.com/alienflora/data](https://iloradb.wixsite.com/alienflora/data) and run `python scripts/prepare_chunks.py`). To reproduce checks, indexing, evaluation, and README generation from `chunks/ilora_chunks.json`:

```bash
make check test       # Offline ruff, mypy, chunk integrity, and 43 unit tests
make index eval       # Requires PARAM_API_KEY in .env
make readme           # Regenerates Audit, Evaluation, and Licence Ledger from JSON/metadata
python scripts/final_audit.py
```
