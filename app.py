"""Bhasha-ILORA Gradio UI (Pure UI shell; orchestration lives in src/bhasha_ilora/pipeline.py)."""

from __future__ import annotations

import base64
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from src.bhasha_ilora.cards import UI_LANG_TO_SCRIPT
from src.bhasha_ilora.config import MAX_QUERY_CHARS, REPO_ROOT
from src.bhasha_ilora.pipeline import run_search_pipeline
from src.bhasha_ilora.retriever import IloraRetriever

_RETRIEVER: IloraRetriever | None = None


def _load_logo_data_uri() -> str:
    """Load transparent ILORA logo as a base64 data URI for reliable Gradio rendering."""
    logo_path = REPO_ROOT / "assets" / "ilora_logo.png"
    if not logo_path.exists():
        return ""
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"

ROYAL_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CUSTOM_CSS = """
.gradio-container, .gradio-container * {
    color: #111827 !important;
}
.gradio-container .prose, .gradio-container .prose p, .gradio-container .prose li {
    font-size: 1.06rem !important;
    line-height: 1.72 !important;
    color: #111827 !important;
}
.gradio-container .prose h3 {
    font-size: 1.3rem !important;
    margin-top: 10px !important;
    margin-bottom: 8px !important;
    color: #111827 !important;
}
.gradio-container .prose li {
    margin-bottom: 6px !important;
}
.gradio-container a {
    color: #111827 !important;
    text-decoration: underline !important;
}
/* Tabs, Accordion headers, labels, and quick-try buttons */
.gradio-container button[role="tab"] {
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    padding: 10px 18px !important;
}
.gradio-container .label-wrap span,
.gradio-container label > span,
.gradio-container .block-label {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: #111827 !important;
}
.gradio-container button.secondary,
.gradio-container .assist-row button {
    font-size: 0.98rem !important;
    font-weight: 600 !important;
    padding: 8px 14px !important;
}
.hero-banner {
    background: linear-gradient(135deg, #172554 0%, #1e3a8a 50%, #1d4ed8 100%);
    color: #ffffff;
    padding: 20px 26px;
    border-radius: 14px;
    margin-bottom: 14px;
    box-shadow: 0 6px 20px rgba(30, 58, 138, 0.22);
    display: flex;
    align-items: center;
    gap: 22px;
}
.hero-logo-box {
    background: #ffffff;
    border-radius: 12px;
    padding: 8px 10px;
    flex-shrink: 0;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.16);
    display: flex;
    align-items: center;
    justify-content: center;
}
.hero-logo-box img {
    height: 92px;
    width: auto;
    display: block;
}
.hero-text {
    flex: 1;
}
.hero-banner h1, .hero-banner h1 * {
    margin: 0 0 8px 0;
    font-size: 1.85rem;
    font-weight: 700;
    color: #ffffff !important;
}
.hero-banner p, .hero-banner p * {
    margin: 0 0 12px 0;
    color: #ffffff !important;
    font-size: 1.04rem;
    line-height: 1.55;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.stat-pill {
    background: #ffffff;
    border: 1.5px solid #ffffff;
    color: #111827 !important;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 0.9rem;
    font-weight: 700;
}
/* Royal Blue headers + outer borders for Filters & Export accordions and their inner controls */
.royal-accordion {
    border: 2px solid #1d4ed8 !important;
    border-radius: 10px !important;
    background: #ffffff !important;
    margin-bottom: 12px !important;
    overflow: hidden !important;
}
.royal-accordion > button,
.royal-accordion > .label-wrap,
.royal-accordion button.label-wrap {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    padding: 12px 16px !important;
    width: 100% !important;
}
.royal-accordion > button *,
.royal-accordion > .label-wrap *,
.royal-accordion button.label-wrap * {
    color: #ffffff !important;
    fill: #ffffff !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
}
.field-box {
    border: 1.5px solid #94a3b8 !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    background: #ffffff !important;
}
.royal-accordion .block {
    border: 1.5px solid #94a3b8 !important;
    border-radius: 8px !important;
    padding: 10px 12px !important;
    background: #ffffff !important;
}
.scope-callout {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #1d4ed8;
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 1.02rem;
    line-height: 1.55;
    color: #111827;
    margin-bottom: 10px;
}
.status-guide {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #1d4ed8;
    padding: 10px 16px;
    border-radius: 8px;
    font-size: 0.98rem;
    line-height: 1.6;
    color: #111827;
    margin-bottom: 12px;
}
.search-input textarea, .search-input input {
    border: 1.5px solid #1d4ed8 !important;
    border-radius: 10px !important;
    font-size: 1.08rem !important;
    background: #ffffff !important;
}
.results-panel {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 18px 22px;
}
button.primary {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    min-height: 52px !important;
}
button.primary * {
    color: #ffffff !important;
}
"""

WELCOME_MARKDOWN = """### Ready to Search ILORA
Type a plant description or question in the **Search ILORA** box above (in any Indian language or English), or click one of the **10 curated examples** below.

- **What you get:** Verified ILORA species identity, invasion status, a match confidence label (`High` / `Medium` / `Low`, a rough guide only), Indian state presence, vernacular names, economic uses, and safety warnings.
- **Honest guardrails:** Out-of-scope questions and weed-control/herbicide requests are safely refused with a pointer to ICAR / KVK / State Forest Departments.
"""


def get_retriever() -> IloraRetriever:
    """Lazy-load verified retriever so UI import succeeds cleanly."""
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = IloraRetriever()
    return _RETRIEVER


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:60] or "bhasha_ilora_report"


def _write_export_files(md_text: str, csv_text: str, filename_prefix: str) -> tuple[str | None, str | None]:
    if not csv_text:
        return None, None
    stem = _safe_filename(filename_prefix)
    tmp_dir = Path(tempfile.gettempdir())
    md_file = tmp_dir / f"{stem}.md"
    csv_file = tmp_dir / f"{stem}.csv"
    md_file.write_text(md_text, encoding="utf-8")
    csv_file.write_text(csv_text, encoding="utf-8")
    return str(md_file), str(csv_file)


def search_species(
    query: str,
    state_filters: list[str],
    status_filter: str,
    language_override: str,
    disable_auto_filters: bool,
    threshold: float,
    filename_prefix: str = "bhasha_ilora_report",
) -> tuple[str, str, str, str, str | None, str | None]:
    """Run pipeline and produce Markdown cards, similar species, chip status, cached CSV, and export files."""
    resp = run_search_pipeline(
        retriever=get_retriever(),
        query=query,
        state_filters=state_filters,
        status_filter=status_filter,
        threshold_override=threshold,
        language_override=language_override,
        disable_auto_filters=disable_auto_filters,
    )
    chips_text = " | ".join(resp.auto_chips) if resp.auto_chips else "None (using manual/default scope)"
    md_path, csv_path = _write_export_files(resp.results_markdown, resp.csv_export, filename_prefix)
    return resp.results_markdown, resp.similar_markdown, chips_text, resp.csv_export, md_path, csv_path


def rename_export_files(
    results_md: str,
    cached_csv: str,
    filename_prefix: str,
) -> tuple[str | None, str | None]:
    """Regenerate downloadable Markdown and CSV files with the user's chosen filename."""
    return _write_export_files(results_md, cached_csv, filename_prefix)


def reset_filters() -> tuple[list[str], str, str, bool, float]:
    cfg = get_retriever().cfg
    return [], "All", "Auto (Match Query)", False, cfg.guardrail_threshold


def build_ui(retriever: IloraRetriever | None = None) -> gr.Blocks:
    """Build soothing, high-readability Royal Blue & Black Gradio Blocks interface."""
    ret = retriever or get_retriever()
    cfg = ret.cfg
    tuned = cfg.guardrail_threshold
    min_th = round(max(0.30, tuned - 0.05), 2)
    max_th = round(min(0.85, tuned + 0.05), 2)

    state_choices = ret.available_states
    status_choices = ["All"] + ret.available_statuses
    lang_choices = list(UI_LANG_TO_SCRIPT.keys())

    logo_uri = _load_logo_data_uri()
    logo_html = f'<div class="hero-logo-box"><img src="{logo_uri}" alt="ILORA Logo" /></div>' if logo_uri else ""

    with gr.Blocks(title="Bhasha-ILORA · Param 2 Embedding") as demo:
        cached_csv_state = gr.State("")

        gr.HTML(
            f"""
            <div class="hero-banner">
                {logo_html}
                <div class="hero-text">
                    <h1>Bhasha-ILORA · Cross-Lingual Flora Decision Support</h1>
                    <p>
                        Empowering Indian forest range officers, Biodiversity Management Committees (BMCs), farmers,
                        and researchers to query <strong>1,747 verified Indian vascular plant records</strong> across
                        <strong>Indian languages and English</strong>.
                    </p>
                    <div class="pill-row">
                        <span class="stat-pill">Model: param2-embedding ONLY</span>
                        <span class="stat-pill">Zero LLMs · Zero Re-Rankers</span>
                        <span class="stat-pill">1,747 ILORA Species</span>
                        <span class="stat-pill">Confidence Labels & Guardrails</span>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Tab("Plant Finder & Decision Cards"):
            gr.HTML(
                "<div class='scope-callout'>"
                "<strong>Scope & Grounding:</strong> Every fact shown is copied directly from ILORA. "
                "ILORA does not contain leaf/flower morphology, so please search by "
                "<strong>local/common name, habitat, Indian state, or economic use</strong>."
                "</div>"
                "<div class='status-guide'>"
                "<strong>Status Guide:</strong> "
                "🔴 <strong>Invasive</strong> (non-native, spreads rapidly & harms ecosystems/crops) · "
                "🟡 <strong>Naturalized</strong> (non-native, established self-sustaining wild populations) · "
                "⚪ <strong>Casual Alien</strong> (non-native, occasional/cultivated, not yet established) · "
                "🟣 <strong>Cryptogenic</strong> (origin uncertain) · "
                "🟢 <strong>Native</strong> (indigenous reference species)"
                "</div>"
            )

            with gr.Row():
                query_box = gr.Textbox(
                    label=f"Search ILORA Database (any Indian language or English, max {MAX_QUERY_CHARS} chars)",
                    placeholder="Type here... e.g. खेतों में फैलने वाला गाजर घास / தண்ணீரில் வளரும் ஆகாயத்தாமரை / Thorny shrub toxic to livestock",
                    lines=2,
                    max_length=MAX_QUERY_CHARS,
                    scale=4,
                    elem_classes=["search-input"],
                )
                search_btn = gr.Button("Search ILORA", variant="primary", scale=1)

            with gr.Row(elem_classes=["assist-row"]):
                assist_name = gr.Button("Try: Local Name (Hindi)", size="md")
                assist_hab = gr.Button("Try: Aquatic Habitat", size="md")
                assist_state = gr.Button("Try: Multi-State List", size="md")
                assist_use = gr.Button("Try: Economic Uses", size="md")
                reset_btn = gr.Button("Reset Filters", variant="secondary", size="md")

            with gr.Accordion("Filters, Language Override & Guardrail Controls", open=False, elem_classes=["royal-accordion"]):
                with gr.Row():
                    state_dd = gr.Dropdown(
                        choices=state_choices,
                        value=[],
                        multiselect=True,
                        label="Filter by State(s) (OR semantics)",
                        elem_classes=["field-box"],
                    )
                    status_dd = gr.Dropdown(
                        choices=status_choices,
                        value="All",
                        label="Invasion Status",
                        elem_classes=["field-box"],
                    )
                    lang_dd = gr.Dropdown(
                        choices=lang_choices,
                        value="Auto (Match Query)",
                        label="Card Label Language",
                        elem_classes=["field-box"],
                    )
                with gr.Row():
                    auto_chips_box = gr.Textbox(
                        label="Auto-Applied Filters",
                        value="None",
                        interactive=False,
                        scale=2,
                        elem_classes=["field-box"],
                    )
                    disable_auto_cb = gr.Checkbox(
                        label="Disable Auto-Detected Filters",
                        value=False,
                        elem_classes=["field-box"],
                    )
                    thresh_sl = gr.Slider(
                        minimum=min_th,
                        maximum=max_th,
                        value=tuned,
                        step=0.01,
                        label=f"Dev-Tuned Guardrail Threshold (locked near {tuned:.2f})",
                        elem_classes=["field-box"],
                    )

            with gr.Row():
                with gr.Column(scale=3, elem_classes=["results-panel"]):
                    results_md = gr.Markdown(value=WELCOME_MARKDOWN, label="ILORA Decision Cards")
                with gr.Column(scale=1, elem_classes=["results-panel"]):
                    similar_md = gr.Markdown(
                        value="#### Similar Species\n_Run a search to see ecologically similar species from ILORA._",
                        label="Similar Species",
                    )

            with gr.Accordion("Export Field Report (Rename & Download Markdown / CSV)", open=False, elem_classes=["royal-accordion"]):
                with gr.Row():
                    filename_box = gr.Textbox(
                        label="File Name (without extension)",
                        value="bhasha_ilora_report",
                        scale=2,
                        elem_classes=["field-box"],
                    )
                    rename_btn = gr.Button("Apply File Name", variant="secondary", scale=1, elem_classes=["field-box"])
                with gr.Row():
                    export_md_file = gr.File(label="Download Report (Markdown)", elem_classes=["field-box"])
                    export_csv_file = gr.File(label="Download Table (CSV)", elem_classes=["field-box"])

            gr.Examples(
                examples=[
                    ["Thorny shrub from tropical America toxic to livestock", [], "All", "Auto (Match Query)", False, tuned],
                    ["खेतों में फैलने वाला गाजर घास खरपतवार", [], "All", "Auto (Match Query)", False, tuned],
                    ["महाराष्ट्रातील जंगलात पसरणारी काटेरी घाणेरी झुडूप", [], "All", "Auto (Match Query)", False, tuned],
                    ["தண்ணீரில் வேகமாக வளரும் ஆகாயத்தாமரை களைச்செடி", [], "All", "Auto (Match Query)", False, tuned],
                    ["পুকুর এবং জলাশয়ে দ্রুত ছড়িয়ে পড়া কচুরিপানা আগাছা", [], "All", "Auto (Match Query)", False, tuned],
                    ["పంట పొలాల్లో వేగంగా వ్యాపించే వయ్యారి భామ కలుపు మొక్క", [], "All", "Auto (Match Query)", False, tuned],
                    ["ಕರ್ನಾಟಕದ ಅರಣ್ಯಗಳಲ್ಲಿ ಹರಡುವ ಮುಳ್ಳಿನ ಪೊದೆ ಸಸ್ಯ", [], "All", "Auto (Match Query)", False, tuned],
                    ["കേരളത്തിലെ ജലാശയങ്ങളിൽ വളരുന്ന കുളവാഴ കള", [], "All", "Auto (Match Query)", False, tuned],
                    ["भारत में आक्रामक खरपतवारों को नियंत्रित करने के उपाय", [], "All", "Auto (Match Query)", False, tuned],
                    ["Best laptop under 50000 rupees", [], "All", "Auto (Match Query)", False, tuned],
                ],
                inputs=[query_box, state_dd, status_dd, lang_dd, disable_auto_cb, thresh_sl],
                label="One-Click Examples (8 Indian Languages + Control Refusal + Out-of-Scope Guardrail)",
            )

        with gr.Tab("Architecture & Data Transparency"):
            gr.Markdown(
                "### How Bhasha-ILORA Works (100% Pure Param 2 Embedding)\n"
                "1. **Single AI Model:** Only BharatGen `param2-embedding` runs in this application (`1` API call per user query). "
                "No LLMs, no translation models, and no AI re-rankers are used.\n"
                "2. **FAISS Vector Search + Deterministic Filters:** Searches `1,747` pre-embedded ILORA species records (`2048`-dim L2-normalized vectors) "
                "with optional State (OR) and Invasion Status filters.\n"
                "3. **Confidence & Guardrail:** Results carry a `High`, `Medium` or `Low` label (a rough guide, not a probability; thresholds set on the Dev split) "
                f"and an out-of-scope guardrail (`threshold = {tuned:.2f}`).\n"
                "4. **ILORA Dataset Breakdown:** 220 Invasive · 237 Naturalized · 931 Casual Alien · 334 Native reference · 25 Cryptogenic.\n\n"
                "### Honest Data Boundaries\n"
                "- **Vernacular Names:** Recorded for 583/1,747 species (33%), stored in Romanized script.\n"
                "- **State Distribution:** Recorded for 888/1,747 species (51%); 49% lack state-level tables.\n"
                "- **Control Protocols:** ILORA does not include herbicide or eradication protocols; control questions are safely redirected to ICAR / KVK / State Forest Departments."
            )

        assist_name.click(lambda: "गाजर घास या सत्यानाशी पौधा", outputs=[query_box])
        assist_hab.click(lambda: "Floating aquatic weed in lakes and wetlands", outputs=[query_box])
        assist_state.click(lambda: "List invasive species in Maharashtra and Goa", outputs=[query_box])
        assist_use.click(lambda: "Tree used for fuelwood, timber, and erosion control", outputs=[query_box])

        reset_btn.click(
            fn=reset_filters,
            inputs=[],
            outputs=[state_dd, status_dd, lang_dd, disable_auto_cb, thresh_sl],
        )
        search_btn.click(
            fn=search_species,
            inputs=[query_box, state_dd, status_dd, lang_dd, disable_auto_cb, thresh_sl, filename_box],
            outputs=[results_md, similar_md, auto_chips_box, cached_csv_state, export_md_file, export_csv_file],
        )
        query_box.submit(
            fn=search_species,
            inputs=[query_box, state_dd, status_dd, lang_dd, disable_auto_cb, thresh_sl, filename_box],
            outputs=[results_md, similar_md, auto_chips_box, cached_csv_state, export_md_file, export_csv_file],
        )
        rename_btn.click(
            fn=rename_export_files,
            inputs=[results_md, cached_csv_state, filename_box],
            outputs=[export_md_file, export_csv_file],
        )

        gr.Markdown(
            "---\n"
            "**Data Attribution:** ILORA (Indian Alien Flora Information) · Pant, V. et al. (2021), "
            "*Ecological Solutions and Evidence*, 2(2), e12105 · "
            "**Related research:** J. Prajapati, A. Mukherjee, A. R. Bhowmick and A. K. Banerjee, "
            "\"Biogeography and residence time influence the climatic niche shift of invasive plants in India,\" "
            "*Oikos*, e11611, 2026. [doi:10.1002/oik.11611](https://doi.org/10.1002/oik.11611)\n\n"
            "[iloradb.wixsite.com/alienflora/data](https://iloradb.wixsite.com/alienflora/data)\n\n"
            "**Model Disclosure:** `param2-embedding` is the sole AI model used in this application."
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    # share=False by default; set BHASHA_SHARE=1 to create a temporary public Gradio link
    app.launch(share=os.getenv("BHASHA_SHARE") == "1", theme=ROYAL_THEME, css=CUSTOM_CSS)
