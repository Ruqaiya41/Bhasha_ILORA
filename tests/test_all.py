"""Comprehensive offline test suite (>= 40 tests) using a fake deterministic embedder."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

from app import build_ui
from scripts.check_chunks import main as check_chunks_main
from scripts.final_audit import FORBIDDEN_TERMS
from scripts.gen_audit import find_embed_call_sites
from src.bhasha_ilora.cards import (
    _bold_relevant_terms,
    cards_to_csv_string,
    detect_query_script,
    format_guardrail_refusal,
    format_species_card,
    resolve_script,
)
from src.bhasha_ilora.confidence import assess_confidence
from src.bhasha_ilora.config import (
    EVAL_QUERIES_PATH,
    EVAL_RESULTS_PATH,
    EVAL_TEST_PATH,
    MANIFEST_PATH,
    REPO_ROOT,
    CalibratedConfig,
)
from src.bhasha_ilora.embedder import embed_texts
from src.bhasha_ilora.index import load_verified_views_index
from src.bhasha_ilora.intents import (
    detect_states_in_query,
    detect_status_in_query,
    has_list_intent,
    is_control_method_query,
)
from src.bhasha_ilora.pipeline import run_search_pipeline, sanitize_query
from src.bhasha_ilora.retriever import IloraRetriever, SearchHit, is_named_species_query
from src.bhasha_ilora.views import build_species_views


def fake_embed(texts: list[str], **_: object) -> np.ndarray:
    """Deterministic offline pseudo-embedder for unit tests (never calls network)."""
    vecs = []
    for t in texts:
        seed = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(2048).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        vecs.append(v)
    return np.vstack(vecs)


class TestIntentsAndBoundaries(unittest.TestCase):
    def setUp(self) -> None:
        self.states = [
            "Assam", "Delhi", "Goa", "Gujarat", "Jammu and Kashmir", "Karnataka",
            "Kerala", "Maharashtra", "Orissa", "Tamil Nadu", "Telangana", "Uttaranchal", "West Bengal",
        ]

    def test_01_goat_weed_does_not_trigger_goa(self) -> None:
        self.assertEqual(detect_states_in_query("Goat weed identification", self.states), [])

    def test_02_assam_hindi_suffix_vs_asamaan(self) -> None:
        self.assertEqual(detect_states_in_query("असम में आक्रामक पौधे", self.states), ["Assam"])
        self.assertEqual(detect_states_in_query("असमान पत्तियों वाला पौधा", self.states), [])

    def test_03_multi_state_or_detection(self) -> None:
        res = detect_states_in_query("List weeds in Maharashtra and Goa", self.states)
        self.assertEqual(set(res), {"Maharashtra", "Goa"})

    def test_04_modern_state_aliases_odisha_uttarakhand_bengal(self) -> None:
        self.assertEqual(detect_states_in_query("Plants in Odisha", self.states), ["Orissa"])
        self.assertEqual(detect_states_in_query("Weeds in Uttarakhand", self.states), ["Uttaranchal"])
        self.assertEqual(detect_states_in_query("Flora of Bengal", self.states), ["West Bengal"])

    def test_05_delhi_jk_telangana_aliases(self) -> None:
        self.assertEqual(detect_states_in_query("नई दिल्ली में पौधे", self.states), ["Delhi"])
        self.assertEqual(detect_states_in_query("Jammu & Kashmir weeds", self.states), ["Jammu and Kashmir"])
        self.assertEqual(detect_states_in_query("తెలంగాణ లో మొక్కలు", self.states), ["Telangana"])

    def test_06_list_intent_detection(self) -> None:
        self.assertTrue(has_list_intent("List invasive species in Goa"))
        self.assertTrue(has_list_intent("ಕರ್ನಾಟಕದಲ್ಲಿ ಆಕ್ರಮಣಕಾರಿ ಸಸ್ಯಗಳ ಬಗ್ಗೆ ತಿಳಿಸಿ"))
        self.assertFalse(has_list_intent("What is Lantana camara?"))

    def test_07_status_only_on_list_intent(self) -> None:
        self.assertIsNone(detect_status_in_query("Is Lantana invasive?"))
        self.assertEqual(detect_status_in_query("List invasive species in Kerala"), "Invasive")

    def test_08_status_negation_and_native_range_ignored(self) -> None:
        self.assertIsNone(detect_status_in_query("List plants that are not invasive in Kerala"))
        self.assertIsNone(detect_status_in_query("Which species are non-invasive?"))
        self.assertIsNone(detect_status_in_query("List native range of Lantana"))

    def test_09_status_casual_and_cryptogenic(self) -> None:
        self.assertEqual(detect_status_in_query("List all casual species in Maharashtra"), "Casual Alien")
        self.assertEqual(detect_status_in_query("Show all cryptogenic plants"), "Cryptogenic")

    def test_10_control_intent_english_and_hinglish(self) -> None:
        for q in ("How to remove Lantana", "kill parthenium", "destroy prosopis", "Lantana hatayein", "upay batayein"):
            self.assertTrue(is_control_method_query(q), q)

    def test_11_control_intent_indic(self) -> None:
        for q in ("उपाय बताइए", "कसे नष्ट करावे", "పార్థీనియం ఎలా నియంత్రించాలి", "பார்த்தீனியம் கட்டுப்படுத்த"):
            self.assertTrue(is_control_method_query(q), q)

    def test_12_control_false_positives_blocked(self) -> None:
        self.assertFalse(is_control_method_query("Tree used for erosion control and fuelwood"))
        self.assertFalse(is_control_method_query("Biodiversity Management Committee survey in Goa"))


class TestEmbedderAndViews(unittest.TestCase):
    def test_13_embed_retry_429_and_normalize(self) -> None:
        r429 = MagicMock(status_code=429, text="rate limit")
        r200 = MagicMock(status_code=200)
        r200.json.return_value = {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}
        with patch.dict("os.environ", {"PARAM_API_KEY": "test_key"}):
            with patch("src.bhasha_ilora.embedder.requests.post", side_effect=[r429, r200]) as mp:
                with patch("src.bhasha_ilora.embedder.time.sleep", return_value=None):
                    vecs = embed_texts(["retry_test"], use_cache=False)
        self.assertEqual(mp.call_count, 2)
        self.assertAlmostEqual(float(vecs[0][0]), 0.6, places=5)

    def test_14_embed_batch_fallback_400(self) -> None:
        r400 = MagicMock(status_code=400, text="no batch")
        r1 = MagicMock(status_code=200)
        r1.json.return_value = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
        r2 = MagicMock(status_code=200)
        r2.json.return_value = {"data": [{"index": 0, "embedding": [0.0, 1.0]}]}
        with patch.dict("os.environ", {"PARAM_API_KEY": "test_key"}):
            with patch("src.bhasha_ilora.embedder.requests.post", side_effect=[r400, r1, r2]):
                vecs = embed_texts(["a", "b"], batch_size=2, use_cache=False)
        self.assertEqual(vecs.shape, (2, 2))

    def test_15_missing_api_key_raises_runtime_error(self) -> None:
        with patch.dict("os.environ", {"PARAM_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                embed_texts(["hello"], use_cache=False)

    def test_16_views_builder_creates_fluent_views(self) -> None:
        chunk = {
            "species": "Lantana camara L.",
            "invasion_status": "Invasive",
            "common_name": "Lantana",
            "vernacular_name": "Ghaneri (mar)",
            "growth_habit": "Shrub",
            "native_range": "Tropical America",
            "states": ["Maharashtra", "Goa"],
            "economic_uses": ["Ornamental Use"],
            "text": "Species: Lantana camara L.\nDuration: Perennial\nGroup: Dicot\nIntroduction:\nOrnamental\nEcoregions: Western Ghats",
        }
        views = build_species_views(chunk)
        self.assertEqual(len(views), 5)
        self.assertEqual({v.view_type for v in views}, {"names", "habitat", "uses", "range", "distribution"})
        self.assertIn("Lantana camara L. is a invasive plant species", views[0].text)


class TestRetrieverConfidenceAndManifest(unittest.TestCase):
    retriever: IloraRetriever

    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = IloraRetriever()

    def test_17_manifest_loads_and_matches_chunks(self) -> None:
        loaded = load_verified_views_index()
        self.assertEqual(loaded.manifest["view_count"], 1747)
        self.assertEqual(loaded.manifest["species_count"], 1747)

    def test_18_manifest_sha_mismatch_refuses_to_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = Path(tmp) / "MANIFEST.json"
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            m["chunks_sha256"] = "0" * 64
            bad_manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_verified_views_index(manifest_path=bad_manifest)

    def test_19_manifest_dim_mismatch_refuses_to_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = Path(tmp) / "MANIFEST.json"
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            m["dim"] = 999
            bad_manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_verified_views_index(manifest_path=bad_manifest)

    def test_20_own_vector_retrieves_exact_species(self) -> None:
        idx = self.retriever.species_to_idx["Lantana camara L."]
        vec = self.retriever.loaded.index.reconstruct(idx)[None, :]
        res = self.retriever.search_with_vector(vec, "Lantana camara", k=3)
        self.assertEqual(res.hits[0].species, "Lantana camara L.")
        self.assertFalse(res.confidence.is_out_of_scope)

    def test_21_multi_state_or_filter(self) -> None:
        c = {"states": ["Goa"], "invasion_status": "Invasive"}
        self.assertTrue(self.retriever.passes_filters(c, state_filters=["Maharashtra", "Goa"]))
        self.assertFalse(self.retriever.passes_filters(c, state_filters=["Kerala", "Punjab"]))

    def test_22_named_species_helper(self) -> None:
        c = {"species": "Lantana camara L.", "common_name": "Lantana"}
        self.assertTrue(is_named_species_query("Tell me about Lantana camara", c))
        self.assertFalse(is_named_species_query("Thorny shrub in forests", c))

    def test_23_confidence_banding_high_med_low_and_oos(self) -> None:
        cfg = CalibratedConfig(guardrail_threshold=0.60, high_threshold=0.72, medium_threshold=0.64, margin_min=0.02)
        self.assertEqual(assess_confidence([0.78, 0.70], cfg).band, "High")
        self.assertEqual(assess_confidence([0.67, 0.65], cfg).band, "Medium")
        self.assertEqual(assess_confidence([0.61, 0.60], cfg).band, "Low")
        self.assertTrue(assess_confidence([0.55, 0.50], cfg).is_out_of_scope)

    def test_24_recommend_similar_respects_state_and_excludes_self(self) -> None:
        recs = self.retriever.recommend_similar("Lantana camara L.", k=3, state_filters=["Maharashtra"])
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertNotEqual(r.species, "Lantana camara L.")
            self.assertIn("Maharashtra", r.chunk["states"])


class TestCardsPipelineAndScripts(unittest.TestCase):
    retriever: IloraRetriever
    sample_hit: SearchHit

    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = IloraRetriever()
        cls.sample_hit = SearchHit(
            species="Lantana camara L.",
            score=0.76,
            matched_view="names",
            matched_view_score=0.76,
            chunk=cls.retriever.species_to_chunk["Lantana camara L."],
        )

    def test_25_script_detection_all_8_indic_scripts(self) -> None:
        samples = {
            "deva": "गाजर घास", "tamil": "ஆகாயத்தாமரை", "telugu": "గుర్రపుడెక్క",
            "kannada": "ಲಂಟಾನಾ", "bengali": "কচুরিপানা", "malayalam": "കുളവാഴ",
            "gujarati": "આક્રમક", "gurmukhi": "ਗਾਜਰ",
        }
        for code, txt in samples.items():
            self.assertEqual(detect_query_script(txt), code)

    def test_26_language_override_wins(self) -> None:
        self.assertEqual(resolve_script("Lantana", "Tamil"), "tamil")

    def test_27_card_rendering_all_8_scripts_and_why_match(self) -> None:
        for lang_name in ("Hindi / Marathi (Devanagari)", "Tamil", "Telugu", "Kannada", "Bengali", "Malayalam", "Gujarati", "Punjabi"):
            sc = resolve_script("Lantana", lang_name)
            card = format_species_card(self.sample_hit, 1, "High", ["Maharashtra"], "Lantana", script=sc)
            self.assertIn("Why this match", card.markdown)
            self.assertIn("Data gaps in ILORA", card.markdown)
            self.assertIn("Confirmed in Maharashtra", card.markdown)

    def test_28_bold_no_double_asterisks(self) -> None:
        out = _bold_relevant_terms("Eastern Highlands Forests", "forests in land", None)
        self.assertNotIn("****", out)
        self.assertNotIn("**land**", out.lower())

    def test_29_csv_export_format(self) -> None:
        card = format_species_card(self.sample_hit, 1, "High")
        csv_txt = cards_to_csv_string([card])
        self.assertIn("Species,Invasion_Status,Confidence_Band", csv_txt)
        self.assertIn("Lantana camara L.", csv_txt)

    def test_30_sanitize_query_caps_at_500_chars(self) -> None:
        long_q = "a" * 700 + "\x00\n"
        self.assertEqual(len(sanitize_query(long_q)), 500)

    def test_31_pipeline_low_confidence_shows_banner_and_5_candidates(self) -> None:
        with patch("src.bhasha_ilora.retriever.embed_texts", side_effect=fake_embed):
            # Force threshold=0.0 so fake vectors pass, yielding Low confidence
            resp = run_search_pipeline(self.retriever, "some obscure weed", threshold_override=0.0)
        self.assertIn("**Low confidence:** verify with a local expert", resp.results_markdown)
        self.assertEqual(len(resp.cards), 5)

    def test_32_pipeline_control_refusal_without_named_species(self) -> None:
        with patch("src.bhasha_ilora.retriever.embed_texts", side_effect=fake_embed):
            resp = run_search_pipeline(self.retriever, "How to kill weeds with herbicide?")
        self.assertIn("ICAR", resp.results_markdown)

    def test_33_pipeline_error_handling_no_leak_and_no_query_logged(self) -> None:
        secret_query = "UNIQUE_USER_QUERY_TEXT_999"
        with patch("src.bhasha_ilora.retriever.embed_texts", side_effect=RuntimeError("SECRET_API_BODY")):
            resp = run_search_pipeline(self.retriever, secret_query)
        self.assertIn("Service Temporarily Unavailable", resp.results_markdown)
        self.assertNotIn("SECRET_API_BODY", resp.results_markdown)
        err_log = REPO_ROOT / "app_errors.log"
        if err_log.exists():
            log_txt = err_log.read_text(encoding="utf-8")
            self.assertNotIn(secret_query, log_txt)
            self.assertNotIn("SECRET_API_BODY", log_txt)

    def test_34_pipeline_request_exception_handled(self) -> None:
        with patch("src.bhasha_ilora.retriever.embed_texts", side_effect=requests.Timeout("timeout")):
            resp = run_search_pipeline(self.retriever, "Lantana")
        self.assertIn("Service Temporarily Unavailable", resp.results_markdown)

    def test_35_empty_filter_refusal_clean(self) -> None:
        msg = format_guardrail_refusal(0.0, 0.60, state_filters=["Ladakh"], empty_filter=True)
        self.assertIn("0 species", msg)

    def test_36_check_chunks_passes(self) -> None:
        self.assertEqual(check_chunks_main(), 0)


class TestComplianceAndHygiene(unittest.TestCase):
    def test_37_no_zero_hallucination_overclaim(self) -> None:
        for p in [REPO_ROOT / "README.md", REPO_ROOT / "app.py", *sorted((REPO_ROOT / "src" / "bhasha_ilora").glob("*.py"))]:
            self.assertNotIn("zero hallucination", p.read_text(encoding="utf-8").lower(), p.name)

    def test_38_no_forbidden_imports_or_models(self) -> None:
        files = [REPO_ROOT / "app.py", REPO_ROOT / "build_index.py", REPO_ROOT / "evaluate.py", REPO_ROOT / "requirements.txt", *sorted((REPO_ROOT / "src" / "bhasha_ilora").glob("*.py"))]
        for p in files:
            txt = p.read_text(encoding="utf-8")
            for term in FORBIDDEN_TERMS:
                self.assertIsNone(__import__("re").search(rf"\b{term}\b", txt), f"{p.name}: {term}")

    def test_39_app_share_false_and_analytics_disabled(self) -> None:
        app_txt = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("share=True", app_txt)
        self.assertIn('share=os.getenv("BHASHA_SHARE") == "1"', app_txt)
        self.assertIn("GRADIO_ANALYTICS_ENABLED", app_txt)

    def test_40_eval_dev_test_species_strictly_disjoint(self) -> None:
        all_q = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
        test_q = json.loads(EVAL_TEST_PATH.read_text(encoding="utf-8"))
        dev_sp = {q["expected_species"] for q in all_q if q["split"] == "dev" and q["expected_species"] != "OUT_OF_SCOPE"}
        test_sp = {q["expected_species"] for q in test_q if q["expected_species"] != "OUT_OF_SCOPE"}
        self.assertEqual(dev_sp & test_sp, set())
        self.assertGreaterEqual(len(dev_sp | test_sp), 100)

    def test_41_all_api_call_sites_in_readme_audit(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for s in find_embed_call_sites():
            self.assertIn(s["function"], readme, f"Missing from audit: {s}")

    def test_42_readme_numbers_match_eval_results(self) -> None:
        if not EVAL_RESULTS_PATH.exists():
            self.skipTest("eval_results.json not present yet")
        res = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(str(res["locked_test_metrics"]["recall_at_5_pct"]), readme)
        self.assertIn(str(res["calibrated_config"]["guardrail_threshold"]), readme)

    def test_43_ui_builds_offline(self) -> None:
        demo = build_ui(IloraRetriever())
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
