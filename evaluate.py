"""
Rigorous Dev/Test evaluation for Bhasha-ILORA:
- Compares: (i) Lexical token overlap, (ii) Single-vector Param 2
- Tunes guardrail threshold & confidence bands strictly on DEV split
- Evaluates on species-disjoint held-out TEST split (SHA-256 recorded)
- Reports Recall@1/3/5, MRR, nDCG@5, bootstrap 95% CIs, guardrail P/R/F1 & gap,
  confidence band calibration, p50/p95 latency, API call count, and 20 worst misses.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import faiss
import numpy as np

from src.bhasha_ilora.config import (
    CHUNKS_PATH,
    CONFIG_JSON_PATH,
    EVAL_PREDICTIONS_PATH,
    EVAL_QUERIES_PATH,
    EVAL_RESULTS_PATH,
    EVAL_TEST_PATH,
    EVAL_WORST_PATH,
    SINGLE_INDEX_PATH,
    CalibratedConfig,
)
from src.bhasha_ilora.embedder import embed_texts, get_api_call_count, reset_api_call_count
from src.bhasha_ilora.index import compute_file_sha256
from src.bhasha_ilora.intents import detect_states_in_query, detect_status_in_query
from src.bhasha_ilora.retriever import IloraRetriever


def _bootstrap_ci(values: Sequence[int | float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)] * 100.0
    hi = means[int(0.975 * n_boot)] * 100.0
    return [round(lo, 1), round(hi, 1)]


def _ndcg_at_5(top5: list[str], expected: str) -> float:
    if expected in top5:
        rank = top5.index(expected) + 1
        return 1.0 / math.log2(rank + 1)
    return 0.0


def _lexical_baseline(
    retriever: IloraRetriever, query: str, state_filters: list[str], status_filter: str | None, k: int = 5
) -> list[str]:
    tokens = set(re.findall(r"\w{3,}", (query or "").lower()))
    scored = []
    for c in retriever.chunks:
        if not retriever.passes_filters(c, state_filters=state_filters, status_filter=status_filter):
            continue
        doc_tokens = set(re.findall(r"\w{3,}", c.get("text", "").lower()))
        overlap = len(tokens & doc_tokens)
        if overlap > 0:
            scored.append((overlap, c["species"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [sp for _, sp in scored[:k]]


def _single_vec_search(
    single_index: faiss.Index,
    chunks: list[dict[str, Any]],
    retriever: IloraRetriever,
    q_vec: np.ndarray,
    state_filters: list[str],
    status_filter: str | None,
    k: int = 5,
) -> list[str]:
    scores, indices = single_index.search(q_vec.astype(np.float32), len(chunks))
    out = []
    for _, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        c = chunks[int(idx)]
        if retriever.passes_filters(c, state_filters=state_filters, status_filter=status_filter):
            out.append(c["species"])
            if len(out) >= k:
                break
    return out


def _embed_queries_batched(queries: list[dict[str, Any]]) -> tuple[dict[int, np.ndarray], list[float], float]:
    """Embed unique queries uncached in small batches, also measuring single-query p50/p95 latency."""
    vecs_by_id: dict[int, np.ndarray] = {}
    all_texts = [q["query"] for q in queries]
    embs = embed_texts(all_texts, batch_size=32, use_cache=False)
    for q, v in zip(queries, embs):
        vecs_by_id[q["id"]] = v[None, :]

    # Measure uncached single-query API latency on 15 representative queries
    probe_latencies: list[float] = []
    for q in queries[:15]:
        t0 = time.perf_counter()
        _ = embed_texts([q["query"]], use_cache=False)
        probe_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Measure cached lookup latency (warm cache first, then average 100 cache hits)
    _ = embed_texts([queries[0]["query"]], use_cache=True)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = embed_texts([queries[0]["query"]], use_cache=True)
    cached_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0

    return vecs_by_id, probe_latencies, round(cached_ms, 4)


def _calibrate_on_dev(
    retriever: IloraRetriever,
    dev_queries: list[dict[str, Any]],
    vecs_by_id: dict[int, np.ndarray],
) -> tuple[CalibratedConfig, float]:
    """Tune mean_pool_weight, guardrail threshold (margin-aware), and High/Med bands on DEV only."""
    in_dev = [q for q in dev_queries if q["expected_species"] != "OUT_OF_SCOPE"]
    out_dev = [q for q in dev_queries if q["expected_species"] == "OUT_OF_SCOPE"]

    # 1. Choose mean_pool_weight in {0.0, 0.3} on DEV MRR
    best_w = 0.0
    best_mrr = -1.0
    for w in (0.0, 0.3):
        mrr_sum = 0.0
        for q in in_dev:
            st = detect_states_in_query(q["query"], retriever.available_states)
            stat = detect_status_in_query(q["query"])
            res = retriever.search_with_vector(
                vecs_by_id[q["id"]], q["query"], k=5, state_filters=st, status_filter=stat, mean_pool_weight=w
            )
            top5 = [h.species for h in res.hits]
            if q["expected_species"] in top5:
                mrr_sum += 1.0 / (top5.index(q["expected_species"]) + 1)
        mrr = mrr_sum / max(len(in_dev), 1)
        if mrr > best_mrr:
            best_mrr = mrr
            best_w = w

    # 2. Collect DEV top1 scores for margin-aware threshold selection
    in_scores = []
    out_scores = []
    in_correct_scores = []
    for q in in_dev:
        st = detect_states_in_query(q["query"], retriever.available_states)
        stat = detect_status_in_query(q["query"])
        res = retriever.search_with_vector(
            vecs_by_id[q["id"]], q["query"], k=5, state_filters=st, status_filter=stat, mean_pool_weight=best_w
        )
        sc = res.hits[0].score if res.hits else 0.0
        in_scores.append(sc)
        if res.hits and res.hits[0].species == q["expected_species"]:
            in_correct_scores.append(sc)

    for q in out_dev:
        st = detect_states_in_query(q["query"], retriever.available_states)
        stat = detect_status_in_query(q["query"])
        res = retriever.search_with_vector(
            vecs_by_id[q["id"]], q["query"], k=5, state_filters=st, status_filter=stat, mean_pool_weight=best_w
        )
        out_scores.append(res.hits[0].score if res.hits else 0.0)

    # Margin-aware threshold: maximize F1 on guardrail while maximizing min gap to threshold
    best_th = 0.60
    best_obj = (-1.0, -1.0)
    for th in np.arange(0.45, 0.72, 0.01):
        tp = sum(s < th for s in out_scores)
        fp = sum(s < th for s in in_scores)
        fn = len(out_scores) - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
        in_p25 = float(np.percentile(in_scores, 25)) if in_scores else float(th)
        out_p75 = float(np.percentile(out_scores, 75)) if out_scores else float(th)
        gap = min(in_p25 - float(th), float(th) - out_p75)
        obj = (round(f1, 4), gap)
        if obj > best_obj:
            best_obj = obj
            best_th = round(float(th), 2)

    high_th = round(max(best_th + 0.08, float(np.median(in_correct_scores)) if in_correct_scores else best_th + 0.10), 2)
    med_th = round(max(best_th + 0.03, (best_th + high_th) / 2.0), 2)

    cfg = CalibratedConfig(
        guardrail_threshold=best_th,
        high_threshold=high_th,
        medium_threshold=med_th,
        mean_pool_weight=best_w,
        margin_min=0.01,
    )
    score_gap = round((float(np.median(in_scores)) - float(np.median(out_scores))), 4)
    return cfg, score_gap


def _evaluate_split(
    retriever: IloraRetriever,
    single_index: faiss.Index | None,
    queries: list[dict[str, Any]],
    vecs_by_id: dict[int, np.ndarray],
    cfg: CalibratedConfig,
    use_auto_filters: bool = True,
) -> dict[str, Any]:
    in_q = [q for q in queries if q["expected_species"] != "OUT_OF_SCOPE"]
    out_q = [q for q in queries if q["expected_species"] == "OUT_OF_SCOPE"]

    r1_list, r3_list, r5_list, ndcg_list = [], [], [], []
    lex_r1_list, lex_r5_list = [], []
    sv_r1_list, sv_r5_list = [], []
    mrr_sum = 0.0

    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "r1": 0, "r3": 0, "r5": 0, "lex_r5": 0})
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "r1": 0, "r5": 0})
    band_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "r5_hits": 0})

    in_scores, out_scores = [], []
    preds = []
    worst_misses = []

    for q in in_q:
        st = detect_states_in_query(q["query"], retriever.available_states) if use_auto_filters else []
        stat = detect_status_in_query(q["query"]) if use_auto_filters else None
        q_vec = vecs_by_id[q["id"]]

        res = retriever.search_with_vector(
            q_vec, q["query"], k=5, state_filters=st, status_filter=stat,
            threshold_override=cfg.guardrail_threshold, mean_pool_weight=cfg.mean_pool_weight,
        )
        top5 = [h.species for h in res.hits]
        exp = q["expected_species"]
        top1_sc = res.hits[0].score if res.hits else 0.0
        in_scores.append(top1_sc)

        h1 = int(exp in top5[:1])
        h3 = int(exp in top5[:3])
        h5 = int(exp in top5[:5])
        r1_list.append(h1)
        r3_list.append(h3)
        r5_list.append(h5)
        ndcg_list.append(_ndcg_at_5(top5, exp))
        if exp in top5:
            mrr_sum += 1.0 / (top5.index(exp) + 1)

        lang = q["lang"]
        qtype = q.get("query_type", "general")
        by_lang[lang]["total"] += 1
        by_lang[lang]["r1"] += h1
        by_lang[lang]["r3"] += h3
        by_lang[lang]["r5"] += h5
        by_type[qtype]["total"] += 1
        by_type[qtype]["r1"] += h1
        by_type[qtype]["r5"] += h5

        band = res.confidence.band
        band_stats[band]["total"] += 1
        band_stats[band]["r5_hits"] += h5

        lex_top5 = _lexical_baseline(retriever, q["query"], st, stat, k=5)
        lex_r1_list.append(int(exp in lex_top5[:1]))
        lex_h5 = int(exp in lex_top5[:5])
        lex_r5_list.append(lex_h5)
        by_lang[lang]["lex_r5"] += lex_h5

        if single_index is not None:
            sv_top5 = _single_vec_search(single_index, retriever.chunks, retriever, q_vec, st, stat, k=5)
            sv_r1_list.append(int(exp in sv_top5[:1]))
            sv_r5_list.append(int(exp in sv_top5[:5]))

        preds.append({
            "id": q["id"], "lang": lang, "query_type": qtype, "expected": exp,
            "top1_score": round(top1_sc, 4), "band": band, "param2_top5": top5,
        })
        if not h5:
            worst_misses.append({
                "id": q["id"], "lang": lang, "query_type": qtype, "query": q["query"],
                "expected": exp, "top1_pred": top5[0] if top5 else None, "top1_score": round(top1_sc, 4),
            })

    for q in out_q:
        st = detect_states_in_query(q["query"], retriever.available_states) if use_auto_filters else []
        stat = detect_status_in_query(q["query"]) if use_auto_filters else None
        res = retriever.search_with_vector(
            vecs_by_id[q["id"]], q["query"], k=5, state_filters=st, status_filter=stat,
            threshold_override=cfg.guardrail_threshold, mean_pool_weight=cfg.mean_pool_weight,
        )
        sc = res.hits[0].score if res.hits else 0.0
        out_scores.append(sc)
        preds.append({
            "id": q["id"], "lang": q["lang"], "query_type": q.get("query_type", "off_topic"),
            "expected": "OUT_OF_SCOPE", "top1_score": round(sc, 4), "refused": res.confidence.is_out_of_scope,
        })

    tp = sum(s < cfg.guardrail_threshold for s in out_scores)
    fp = sum(s < cfg.guardrail_threshold for s in in_scores)
    fn = len(out_scores) - tp
    g_prec = round(100.0 * tp / max(tp + fp, 1), 2)
    g_rec = round(100.0 * tp / max(tp + fn, 1), 2)
    g_f1 = round((2 * g_prec * g_rec) / max(g_prec + g_rec, 1e-9), 2)
    gap = round((float(np.median(in_scores)) - float(np.median(out_scores))), 4) if in_scores and out_scores else 0.0

    worst_misses.sort(key=lambda x: x["top1_score"], reverse=True)
    return {
        "in_scope_count": len(in_q),
        "out_scope_count": len(out_q),
        "recall_at_1_pct": round(100.0 * sum(r1_list) / len(in_q), 2),
        "recall_at_3_pct": round(100.0 * sum(r3_list) / len(in_q), 2),
        "recall_at_5_pct": round(100.0 * sum(r5_list) / len(in_q), 2),
        "r1_ci_95": _bootstrap_ci(r1_list),
        "r5_ci_95": _bootstrap_ci(r5_list),
        "mrr": round(mrr_sum / len(in_q), 4),
        "ndcg_at_5": round(sum(ndcg_list) / len(in_q), 4),
        "lexical_r1_pct": round(100.0 * sum(lex_r1_list) / len(in_q), 2),
        "lexical_r5_pct": round(100.0 * sum(lex_r5_list) / len(in_q), 2),
        "single_vec_r1_pct": round(100.0 * sum(sv_r1_list) / len(in_q), 2) if sv_r1_list else None,
        "single_vec_r5_pct": round(100.0 * sum(sv_r5_list) / len(in_q), 2) if sv_r5_list else None,
        "guardrail_precision_pct": g_prec,
        "guardrail_recall_pct": g_rec,
        "guardrail_f1_pct": g_f1,
        "median_score_gap": gap,
        "confidence_bands": {
            b: {"total": st["total"], "r5_acc_pct": round(100.0 * st["r5_hits"] / max(st["total"], 1), 1)}
            for b, st in band_stats.items()
        },
        "per_language": dict(by_lang),
        "per_query_type": dict(by_type),
        "predictions": preds,
        "worst_misses_20": worst_misses[:20],
    }


def main() -> None:
    reset_api_call_count()
    retriever = IloraRetriever()
    single_index = faiss.read_index(str(SINGLE_INDEX_PATH)) if SINGLE_INDEX_PATH.exists() else None

    all_queries = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    dev_queries = [q for q in all_queries if q.get("split") == "dev"]
    test_queries = json.loads(EVAL_TEST_PATH.read_text(encoding="utf-8"))

    # Assert strict species disjointness
    dev_sp = {q["expected_species"] for q in dev_queries if q["expected_species"] != "OUT_OF_SCOPE"}
    test_sp = {q["expected_species"] for q in test_queries if q["expected_species"] != "OUT_OF_SCOPE"}
    assert not (dev_sp & test_sp), f"Dev/Test species overlap: {dev_sp & test_sp}"

    combined = dev_queries + test_queries
    vecs_by_id, probe_latencies, cached_ms = _embed_queries_batched(combined)

    # Calibrate strictly on DEV split
    cfg, dev_gap = _calibrate_on_dev(retriever, dev_queries, vecs_by_id)
    CONFIG_JSON_PATH.write_text(
        json.dumps({
            "guardrail_threshold": cfg.guardrail_threshold,
            "high_threshold": cfg.high_threshold,
            "medium_threshold": cfg.medium_threshold,
            "mean_pool_weight": cfg.mean_pool_weight,
            "margin_min": cfg.margin_min,
        }, indent=2),
        encoding="utf-8",
    )

    # Evaluate on locked TEST split (with auto filters + ablation without auto filters)
    test_res = _evaluate_split(retriever, single_index, test_queries, vecs_by_id, cfg, use_auto_filters=True)
    test_no_auto = _evaluate_split(retriever, single_index, test_queries, vecs_by_id, cfg, use_auto_filters=False)

    EVAL_PREDICTIONS_PATH.write_text(json.dumps(test_res["predictions"], indent=2, ensure_ascii=False), encoding="utf-8")
    EVAL_WORST_PATH.write_text(json.dumps(test_res["worst_misses_20"], indent=2, ensure_ascii=False), encoding="utf-8")

    # Cross-lingual similarity matrix (Water Hyacinth across 6 languages + unrelated)
    sample_phrases = {
        "en": "Water hyacinth floating invasive aquatic weed",
        "hi": "तालाब और नदियों में फैलने वाली जलकुंभी",
        "mr": "तलाव आणि पाण्यात वाढणारी जलपर्णी",
        "ta": "தண்ணீரில் வளரும் ஆகாயத்தாமரை களைச்செடி",
        "bn": "পুকুরে ছড়িয়ে পড়া কচুরিপানা আগাছা",
        "te": "నీటిలో పెరిగే గుర్రపుడెక్క కలుపు మొక్క",
        "unrelated": "What is the current share price of Reliance Industries",
    }
    sim_vecs = embed_texts(list(sample_phrases.values()), batch_size=7, use_cache=False)
    sim_matrix = (sim_vecs @ sim_vecs.T).round(3).tolist()

    results = {
        "total_queries": len(combined),
        "dev_count": len(dev_queries),
        "test_count": len(test_queries),
        "distinct_species_total": len(dev_sp | test_sp),
        "dev_species_count": len(dev_sp),
        "test_species_count": len(test_sp),
        "eval_test_sha256": compute_file_sha256(EVAL_TEST_PATH),
        "chunks_sha256": compute_file_sha256(CHUNKS_PATH),
        "calibrated_config": {
            "guardrail_threshold": cfg.guardrail_threshold,
            "high_threshold": cfg.high_threshold,
            "medium_threshold": cfg.medium_threshold,
            "mean_pool_weight": cfg.mean_pool_weight,
            "dev_median_gap": dev_gap,
        },
        "latency_uncached_p50_ms": round(float(np.percentile(probe_latencies, 50)), 1),
        "latency_uncached_p95_ms": round(float(np.percentile(probe_latencies, 95)), 1),
        "latency_cached_ms": cached_ms,
        "api_call_count": get_api_call_count(),
        "locked_test_metrics": {k: v for k, v in test_res.items() if k not in ("predictions", "worst_misses_20")},
        "ablation_no_auto_filters": {
            "recall_at_1_pct": test_no_auto["recall_at_1_pct"],
            "recall_at_5_pct": test_no_auto["recall_at_5_pct"],
            "mrr": test_no_auto["mrr"],
        },
        "cross_lingual_similarity_langs": list(sample_phrases.keys()),
        "cross_lingual_similarity_matrix": sim_matrix,
    }
    EVAL_RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"DONE | Test R@1={test_res['recall_at_1_pct']}% R@5={test_res['recall_at_5_pct']}% "
        f"| Single-Vec R@5={test_res['single_vec_r5_pct']}% | Lexical R@5={test_res['lexical_r5_pct']}% "
        f"| Guardrail F1={test_res['guardrail_f1_pct']}% (th={cfg.guardrail_threshold})"
    )


if __name__ == "__main__":
    main()
