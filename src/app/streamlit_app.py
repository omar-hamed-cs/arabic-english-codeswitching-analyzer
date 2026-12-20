"""Bonus 5.1 & 5.2 — Interactive Cross-Lingual Code-Switching Analyzer (Streamlit App).

Launch with:
    streamlit run src/app/streamlit_app.py

Features:
  - Connected strictly to REAL trained checkpoints in `checkpoints/` (zero hardcoded outputs)
  - Live single-text analysis, Franco normalization toggle (Ablation 1), color-coded LID badges,
    sentiment probability distribution, and subword tokenizer split inspection
  - Side-by-side comparison across all loaded models (Model 1 vs Model 2 vs Model 3)
  - Batch `.txt` / `.csv` upload with downloadable annotated CSV output
  - User feedback collection saved to `outputs/feedback_log.jsonl`
  - Integrated Documentation-Based RAG Chatbot (Bonus 5.2) displaying retrieved chunks & scores
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.app.inference import CheckpointInferenceEngine
from src.rag.pipeline import DocumentationRAGPipeline
from src.utils.io import load_json

st.set_page_config(
    page_title="Cross-Lingual Code-Switching Analyzer",
    page_icon="🌍",
    layout="wide",
)

LID_COLORS = {
    "AR": ("#1d4ed8", "#dbeafe"),
    "EN": ("#047857", "#d1fae5"),
    "OTHER": ("#4b5563", "#f3f4f6"),
}

SENT_BADGE = {
    "POS": ("#065f46", "#d1fae5", "Positive"),
    "NEG": ("#991b1b", "#fee2e2", "Negative"),
    "NEU": ("#374151", "#e5e7eb", "Neutral"),
}

PRESET_EXAMPLES = [
    "el movie كانت gamda gedan",
    "bgad this coffee shop to7fa awi !",
    "الموفي كان بجد اوفر ريتد and waste of time",
    "3ayez a3raf el meeting emta bokra ?",
    "el delivery et2a5ar sa3ten and the order was wrong",
    "I loved the concert ! كانت ليلة تجنن بجد",
]


@st.cache_resource
def get_engine() -> CheckpointInferenceEngine:
    return CheckpointInferenceEngine(PROJECT_ROOT)


@st.cache_resource
def get_rag() -> DocumentationRAGPipeline:
    return DocumentationRAGPipeline(PROJECT_ROOT, use_dense=True)


def render_lid_chips(tokens: list[dict]) -> str:
    chips = []
    for t in tokens:
        fg, bg = LID_COLORS.get(t["lid"], ("#333", "#eee"))
        chips.append(
            f"<span style='display:inline-block;margin:3px 4px;padding:4px 9px;border-radius:8px;"
            f"background:{bg};color:{fg};border:1px solid {fg}33;font-family:sans-serif;font-size:15px;'>"
            f"<b>{t['token']}</b> <sup style='font-size:10px;opacity:0.85;'>{t['lid']} ({t['confidence']:.2f})</sup></span>"
        )
    return "<div style='line-height:2.2;'>" + " ".join(chips) + "</div>"


def log_feedback(entry: dict) -> None:
    fb_path = PROJECT_ROOT / "outputs" / "feedback_log.jsonl"
    fb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(fb_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    engine = get_engine()
    avail = engine.available_models()
    ready_names = [name for name, info in avail.items() if info["ready"]]

    st.title("Cross-Lingual Code-Switching Analyzer")
    st.caption("Arabic Script • Franco / Arabizi • Egyptian Dialect • English — Word-Level LID, Script Normalization & Sentiment Analysis")

    # Sidebar status
    with st.sidebar:
        st.header("Loaded Checkpoints")
        for name, info in avail.items():
            icon = "✅" if info["ready"] else "⏳"
            st.markdown(f"{icon} **{name}**")
        if not ready_names:
            st.error("No checkpoints found in `checkpoints/`. Run `python3 scripts/run_pipeline.py --mode smoke --stage all` first.")
        ledger = load_json(PROJECT_ROOT / "outputs" / "metrics" / "results.json")
        if ledger.get("metadata"):
            st.divider()
            st.caption(f"Metrics run mode: `{ledger['metadata'].get('run_mode', 'N/A')}`")
            st.caption(f"Device: `{engine.device}`")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Analyze Text",
        "Side-by-Side Comparison",
        "Batch Upload (.txt / .csv)",
        "Documentation RAG Chatbot",
        "Metrics & Feedback",
    ])

    # ==========================================================================
    # TAB 1: Single-Text Analysis + Feedback
    # ==========================================================================
    with tab1:
        if not ready_names:
            st.warning("Train at least one checkpoint to enable live inference.")
        else:
            c1, c2 = st.columns([2, 1])
            with c1:
                preset = st.selectbox("Quick examples:", ["(Custom input)"] + PRESET_EXAMPLES)
                default_text = PRESET_EXAMPLES[0] if preset == "(Custom input)" else preset
                user_text = st.text_area("Enter mixed Arabic / Franco / English text:", value=default_text, height=95)
            with c2:
                selected_model = st.selectbox("Select trained model:", ready_names)
                apply_norm = st.checkbox("Apply Franco Normalization before inference (Ablation 1)", value=False)
                run_btn = st.button("Analyze", type="primary", use_container_width=True)

            if run_btn and user_text.strip():
                res = engine.analyze(user_text, selected_model, apply_franco_normalization=apply_norm)
                st.session_state["last_result"] = res

            if "last_result" in st.session_state:
                res = st.session_state["last_result"]
                st.subheader("1. Word-Level Language Identification (LID)")
                st.markdown(render_lid_chips(res["tokens"]), unsafe_allow_html=True)

                col_a, col_b = st.columns(2)
                with col_a:
                    st.subheader("2. Script & Variant Normalization")
                    st.info(f"**Normalized:** {res['normalized_text']}")
                    if res["normalization_changes"]:
                        st.dataframe(pd.DataFrame(res["normalization_changes"]), use_container_width=True, hide_index=True)
                    else:
                        st.caption("No Franco/variant tokens required normalization.")

                with col_b:
                    st.subheader("3. Downstream Sentiment Classification")
                    fg, bg, lbl = SENT_BADGE[res["sentiment"]]
                    st.markdown(
                        f"<div style='padding:12px 16px;border-radius:10px;background:{bg};color:{fg};font-size:20px;font-weight:700;'>"
                        f"{lbl} ({res['sentiment']}) — Confidence: {res['sentiment_confidence']*100:.1f}% "
                        f"<span style='float:right;font-size:13px;font-weight:400;'>{res['latency_ms']} ms</span></div>",
                        unsafe_allow_html=True,
                    )
                    prob_df = pd.DataFrame(
                        {"Class": list(res["sentiment_probs"].keys()), "Probability": list(res["sentiment_probs"].values())}
                    ).set_index("Class")
                    st.bar_chart(prob_df)

                with st.expander("Inspect Subword Tokenization & Per-Token Details"):
                    st.write("**Subword pieces:**", res["subword_splits"])
                    st.dataframe(pd.DataFrame(res["tokens"]), use_container_width=True, hide_index=True)

                # User Feedback Section
                st.divider()
                st.subheader("Provide User Feedback")
                with st.form("feedback_form", clear_on_submit=True):
                    fc1, fc2, fc3 = st.columns([1, 1, 2])
                    with fc1:
                        rating = st.radio("Prediction quality:", ["Accurate", "Partially accurate", "Incorrect"], horizontal=True)
                    with fc2:
                        corrected = st.selectbox("Corrected sentiment (if wrong):", ["(Keep predicted)", "NEG", "NEU", "POS"])
                    with fc3:
                        comment = st.text_input("Optional note (e.g., Franco token or sarcasm error):")
                    if st.form_submit_button("Save Feedback"):
                        log_feedback({
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "model": res["model"],
                            "input_text": res["input_text"],
                            "predicted_sentiment": res["sentiment"],
                            "rating": rating,
                            "corrected_sentiment": res["sentiment"] if corrected == "(Keep predicted)" else corrected,
                            "comment": comment,
                        })
                        st.success("Feedback recorded to `outputs/feedback_log.jsonl`.")

    # ==========================================================================
    # TAB 2: Side-by-Side Model Comparison
    # ==========================================================================
    with tab2:
        if not ready_names:
            st.warning("No trained checkpoints available.")
        else:
            cmp_text = st.text_input("Text to compare across all loaded models:", value="el movie كانت gamda gedan")
            cmp_norm = st.checkbox("Normalize Franco tokens before comparison", value=False, key="cmp_norm")
            if st.button("Compare All Available Models", type="primary"):
                rows = []
                outputs = []
                for mname in ready_names:
                    r = engine.analyze(cmp_text, mname, apply_franco_normalization=cmp_norm)
                    outputs.append(r)
                    rows.append({
                        "Model": mname,
                        "Predicted Sentiment": r["sentiment"],
                        "Confidence": f"{r['sentiment_confidence']*100:.1f}%",
                        "POS / NEU / NEG": f"{r['sentiment_probs']['POS']:.2f} / {r['sentiment_probs']['NEU']:.2f} / {r['sentiment_probs']['NEG']:.2f}",
                        "LID Sequence": " ".join(f"{t['token']}/{t['lid']}" for t in r["tokens"]),
                        "Latency (ms)": r["latency_ms"],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                cols = st.columns(len(outputs))
                for col, r in zip(cols, outputs):
                    with col:
                        st.markdown(f"**{r['model']}**")
                        st.markdown(render_lid_chips(r["tokens"]), unsafe_allow_html=True)

    # ==========================================================================
    # TAB 3: Batch Upload
    # ==========================================================================
    with tab3:
        if not ready_names:
            st.warning("No trained checkpoints available.")
        else:
            up_model = st.selectbox("Model for batch inference:", ready_names, key="batch_model")
            up_norm = st.checkbox("Apply Franco Normalization during batch inference", value=False, key="batch_norm")
            uploaded = st.file_uploader("Upload `.txt` (one post per line) or `.csv` (with a `text` column):", type=["txt", "csv"])
            if uploaded is not None:
                if uploaded.name.endswith(".txt"):
                    texts = [ln.strip() for ln in uploaded.getvalue().decode("utf-8").splitlines() if ln.strip()]
                else:
                    df_in = pd.read_csv(io.BytesIO(uploaded.getvalue()))
                    col_name = "text" if "text" in df_in.columns else df_in.columns[0]
                    texts = df_in[col_name].dropna().astype(str).tolist()
                st.write(f"Loaded **{len(texts)}** texts.")
                if st.button("Run Batch Analysis", type="primary"):
                    out_rows = []
                    prog = st.progress(0)
                    for i, txt in enumerate(texts):
                        r = engine.analyze(txt, up_model, apply_franco_normalization=up_norm)
                        out_rows.append({
                            "text": txt,
                            "normalized_text": r["normalized_text"],
                            "lid_tags": " ".join(f"{t['token']}:{t['lid']}" for t in r["tokens"]),
                            "sentiment": r["sentiment"],
                            "confidence": r["sentiment_confidence"],
                        })
                        prog.progress((i + 1) / max(1, len(texts)))
                    out_df = pd.DataFrame(out_rows)
                    st.dataframe(out_df, use_container_width=True)
                    st.download_button(
                        "Download Results CSV",
                        out_df.to_csv(index=False).encode("utf-8"),
                        file_name="code_switching_predictions.csv",
                        mime="text/csv",
                    )

    # ==========================================================================
    # TAB 4: Bonus 5.2 — Documentation-Based RAG Chatbot
    # ==========================================================================
    with tab4:
        st.subheader("Documentation-Based RAG Chatbot")
        st.caption("Ask grounded questions about the architectures, datasets, Franco preprocessing, ablations, live metrics, and app usage.")
        rag = get_rag()
        st.caption(f"Indexed **{len(rag.chunks)}** documentation & metrics chunks • Retriever: `{'Hybrid Dense + TF-IDF (RRF)' if rag.dense_enabled else 'Lexical TF-IDF'}`")

        sample_qs = [
            "How is Model 1 implemented from scratch without nn.Transformer?",
            "How do MARBERTv2 and XLM-RoBERTa-large differ on Franco vs Arabic script?",
            "How does Model 3 train LID and Sentiment jointly?",
            "What preprocessing rules protect Franco digits like 2, 3, 5, and 7?",
            "What are the current live evaluation metrics and ablation results?",
            "How does the Zero-Shot Transfer bonus on Hindi-English work?",
        ]
        chosen_q = st.selectbox("Try an example question:", ["(Type your own)"] + sample_qs)
        q_input = st.text_input("Ask a question:", value="" if chosen_q == "(Type your own)" else chosen_q)
        top_k = st.slider("Retrieved chunks (top-k):", min_value=2, max_value=6, value=4)

        if st.button("Ask RAG Assistant", type="primary") and q_input.strip():
            ans = rag.answer(q_input.strip(), top_k=top_k)
            st.markdown(ans["answer"])
            with st.expander(f"Visible Retrieved Chunks ({len(ans['retrieved_chunks'])} passages)", expanded=True):
                for idx, ch in enumerate(ans["retrieved_chunks"], start=1):
                    st.markdown(
                        f"**Chunk {idx}** — `{ch['source_file']}` § *{ch['section_title']}* "
                        f"(hybrid=`{ch['hybrid_score']}`, dense=`{ch['dense_score']}`, tfidf=`{ch['lexical_score']}`)"
                    )
                    st.code(ch["content"][:700], language="markdown")

    # ==========================================================================
    # TAB 5: Live Metrics, Figures & Feedback Log
    # ==========================================================================
    with tab5:
        ledger = load_json(PROJECT_ROOT / "outputs" / "metrics" / "results.json")
        if ledger.get("models"):
            st.subheader(f"Live Metrics Ledger (`run_mode = {ledger.get('metadata', {}).get('run_mode')}`)")
            m_rows = []
            for k, v in ledger["models"].items():
                m_rows.append({
                    "Model Key": k,
                    "Backbone": v.get("backbone"),
                    "LID Macro-F1": v.get("lid_macro_f1"),
                    "Sentiment Macro-F1": v.get("sentiment_macro_f1"),
                    "Norm CER": v.get("norm_cer"),
                    "Params (M)": v.get("params_millions"),
                    "Train Time (s)": v.get("train_time_sec"),
                })
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

        fig_dir = PROJECT_ROOT / "outputs" / "figures"
        if fig_dir.exists():
            figs = sorted(fig_dir.glob("*.png"))
            if figs:
                st.subheader("Generated Figures")
                cols = st.columns(2)
                for idx, fp in enumerate(figs):
                    with cols[idx % 2]:
                        st.image(str(fp), caption=fp.name, use_container_width=True)

        fb_path = PROJECT_ROOT / "outputs" / "feedback_log.jsonl"
        st.subheader("Collected User Feedback")
        if fb_path.exists():
            fb_rows = [json.loads(ln) for ln in fb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            st.dataframe(pd.DataFrame(fb_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No feedback submitted yet.")


if __name__ == "__main__":
    main()
