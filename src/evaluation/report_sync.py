"""Automatic Report Synchronization from the Master Metrics Ledger.

Guarantees Spec Section 7 compliance:
  'All numbers in notebooks, tables, and report must match the code outputs exactly.'

Reads `outputs/metrics/results.json` and replaces every `<!-- AUTO_BLOCK:NAME -->`
region in `docs/report.md` with freshly formatted Markdown tables straight from code outputs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

from src.utils.io import load_json


def _fmt(val: Any, decimals: int = 4, na: str = "—") -> str:
    if val is None:
        return na
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def build_summary_tables(ledger: Dict[str, Any]) -> Dict[str, str]:
    """Build exact Markdown tables from `outputs/metrics/results.json`."""
    meta = ledger.get("metadata", {})
    mode = meta.get("run_mode", "unknown")

    # 1. Master Model Comparison Table
    models = ledger.get("models", {})
    rows = [
        f"> **Active Metrics Source:** `outputs/metrics/results.json` (`run_mode = {mode}`, updated `{meta.get('last_updated_utc', 'N/A')}`)",
        "",
        "| Model | Architecture / Backbone | LID Token Macro-F1 | LID Weighted-F1 | Sentiment Macro-F1 | Norm CER ↓ | Norm Exact Match ↑ | Params (M) | Train Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    model_order = [
        ("model1_scratch_norm", "Model 1A (Scratch Enc-Dec Norm)"),
        ("model1_scratch_lid", "Model 1B (Scratch Enc LID)"),
        ("model1_scratch_lid_char", "Model 1B + Char-CNN (Ablation 2)"),
        ("model1_scratch_lid_char_bilstm", "Model 1B + Char-BiLSTM (Ablation 2)"),
        ("model1_scratch_sent", "Model 1C (Scratch Enc Sentiment)"),
        ("model2_marbert_lid", "Model 2A (MARBERTv2 LID)"),
        ("model2_marbert_lid_char", "Model 2A + Char-CNN (Ablation 2)"),
        ("model2_marbert_sent", "Model 2B (MARBERTv2 Sentiment)"),
        ("model2_xlmr_lid", "Model 2A (XLM-R-large LID)"),
        ("model2_xlmr_sent", "Model 2B (XLM-R-large Sentiment)"),
        ("model3_multitask_marbert", "Model 3 (Joint Multitask MARBERTv2)"),
        ("model3_multitask_xlmr", "Model 3 (Joint Multitask XLM-R-large)"),
    ]
    for key, label in model_order:
        if key not in models:
            continue
        m = models[key]
        rows.append(
            f"| {label} | `{m.get('backbone', 'Scratch')}` | "
            f"{_fmt(m.get('lid_macro_f1'))} | {_fmt(m.get('lid_weighted_f1'))} | "
            f"{_fmt(m.get('sentiment_macro_f1'))} | {_fmt(m.get('norm_cer'))} | "
            f"{_fmt(m.get('norm_exact_match'))} | {_fmt(m.get('params_millions'), 2)} | "
            f"{_fmt(m.get('train_time_sec'), 1)} |"
        )
    master_table = "\n".join(rows)

    # 2. Ablation 1 (With vs Without Franco Normalization)
    ab1 = ledger.get("ablation_normalization", {})
    ab1_rows = [
        "| Evaluation Split / Model | Raw Text Macro-F1 | Franco-Normalized Macro-F1 | Δ Macro-F1 | Raw Franco Acc | Norm Franco Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, d in ab1.items():
        raw_f1 = d.get("raw_macro_f1")
        norm_f1 = d.get("norm_macro_f1")
        delta = round(norm_f1 - raw_f1, 4) if (raw_f1 is not None and norm_f1 is not None) else None
        ab1_rows.append(
            f"| {name} | {_fmt(raw_f1)} | {_fmt(norm_f1)} | "
            f"{('+' if isinstance(delta, float) and delta >= 0 else '') + _fmt(delta)} | "
            f"{_fmt(d.get('raw_franco_acc'))} | {_fmt(d.get('norm_franco_acc'))} |"
        )
    ablation1_table = "\n".join(ab1_rows) if len(ab1_rows) > 2 else "_Run ablation pipeline to populate._"

    # 3. Ablation 2 (With vs Without Character-Level Features)
    ab2 = ledger.get("ablation_char_features", {})
    ab2_rows = [
        "| Model Family | Without Char Features (Macro-F1) | With Char-CNN (Macro-F1) | With Char-BiLSTM (Macro-F1) | Best Δ Macro-F1 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, d in ab2.items():
        base = d.get("without_char_macro_f1")
        cnn = d.get("with_char_cnn_macro_f1")
        bilstm = d.get("with_char_bilstm_macro_f1")
        cands = [x for x in (cnn, bilstm) if isinstance(x, (int, float))]
        delta = round(max(cands) - base, 4) if (cands and isinstance(base, (int, float))) else None
        ab2_rows.append(
            f"| {name} | {_fmt(base)} | {_fmt(cnn)} | {_fmt(bilstm)} | "
            f"{('+' if isinstance(delta, float) and delta >= 0 else '') + _fmt(delta)} |"
        )
    ablation2_table = "\n".join(ab2_rows) if len(ab2_rows) > 2 else "_Run ablation pipeline to populate._"

    # 4. Error Analysis Summary Table (Switch Point / Script / Dialect)
    ea = ledger.get("error_analysis", {})
    ea_rows = [
        "| Dimension | Slice | Metric (Macro-F1 / Acc) | Support |",
        "| :--- | :--- | :---: | :---: |",
    ]
    lid_ea = ea.get("best_lid", {})
    for sw, vals in lid_ea.get("by_switch_sentence", {}).items():
        ea_rows.append(f"| Switch Pattern (Sentence) | `{sw}` | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    for bd, vals in lid_ea.get("by_switch_boundary", {}).items():
        ea_rows.append(f"| Switch Boundary (Token) | `{bd}` | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    for sc, vals in lid_ea.get("by_script", {}).items():
        ea_rows.append(f"| Script Type | `{sc}` | Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    sent_ea = ea.get("best_sentiment", {})
    for dl, vals in sent_ea.get("by_dialect", {}).items():
        ea_rows.append(f"| Dialect (Sentiment) | `{dl}` | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('support', 0)} tweets |")
    error_analysis_table = "\n".join(ea_rows) if len(ea_rows) > 2 else "_Run error analysis to populate._"

    # 5. Bonuses Summary (5.3a Zero-Shot, 5.3b Robustness, 5.3c IAA)
    bonuses = ledger.get("bonuses", {})
    zs = bonuses.get("zero_shot_hineng", {})
    zs_rows = [
        "| Model (Trained on AR–EN) | LinCE Hin–Eng Macro-F1 | EN F1 (Transferred) | OTHER F1 | L1/Hindi Slot F1 | Hindi -> Non-EN Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, d in zs.items():
        pc = d.get("metrics", {}).get("per_class", {})
        zs_rows.append(
            f"| {mname} | {_fmt(d.get('metrics', {}).get('macro_f1'))} | "
            f"{_fmt(pc.get('EN', {}).get('f1'))} | {_fmt(pc.get('OTHER', {}).get('f1'))} | "
            f"{_fmt(pc.get('AR', {}).get('f1'))} | {_fmt(d.get('hindi_slot_transfer', {}).get('mapped_to_non_en_slot_rate'))} |"
        )
    zero_shot_table = "\n".join(zs_rows) if len(zs_rows) > 2 else "_Run zero-shot transfer to populate._"

    rob = bonuses.get("robustness", {})
    rob_rows = [
        "| Model | Ratio 0.0 F1 | Ratio 0.2 F1 | Ratio 0.4 F1 | Ratio 0.6 F1 | Ratio 0.8 F1 | Ratio 1.0 F1 | Δ F1 (0→1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, d in rob.get("models", {}).items():
        by_r = {round(pt["swap_ratio"], 1): pt["macro_f1"] for pt in d.get("curve", [])}
        rob_rows.append(
            f"| {mname} | {_fmt(by_r.get(0.0))} | {_fmt(by_r.get(0.2))} | {_fmt(by_r.get(0.4))} | "
            f"{_fmt(by_r.get(0.6))} | {_fmt(by_r.get(0.8))} | {_fmt(by_r.get(1.0))} | {_fmt(d.get('f1_drop_0_to_1'))} |"
        )
    robustness_table = "\n".join(rob_rows) if len(rob_rows) > 2 else "_Run robustness study to populate._"

    iaa = bonuses.get("iaa", {})
    lid_i = iaa.get("lid_iaa", {})
    sent_i = iaa.get("sentiment_iaa", {})
    n_ann = iaa.get("num_annotators", lid_i.get("num_annotators", "N/A"))
    ck_hdr = "Cohen's $\\kappa$" if n_ann == 2 else "Mean Pairwise Cohen's $\\kappa$"
    iaa_table = "\n".join([
        f"| Task | Annotators | Items Evaluated | Raw Agreement | {ck_hdr} | Fleiss' $\\kappa$ | Krippendorff's $\\alpha$ | Disagreements |",
        "| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Word-Level LID (`AR`/`EN`/`OTHER`) | {n_ann} | {lid_i.get('tokens_evaluated', 'N/A')} tokens | {_fmt(lid_i.get('raw_agreement'))} | {_fmt(lid_i.get('cohen_kappa'))} | {_fmt(lid_i.get('fleiss_kappa'))} | {_fmt(lid_i.get('krippendorff_alpha'))} | {lid_i.get('num_disagreements', 'N/A')} |",
        f"| Sentence Sentiment (`NEG`/`NEU`/`POS`) | {n_ann} | {sent_i.get('sentences_evaluated', 'N/A')} sentences | {_fmt(sent_i.get('raw_agreement'))} | {_fmt(sent_i.get('cohen_kappa'))} | {_fmt(sent_i.get('fleiss_kappa'))} | {_fmt(sent_i.get('krippendorff_alpha'))} | {sent_i.get('num_disagreements', 'N/A')} |",
    ])

    # 6. Tokenizer Fertility Table
    tok_info = ledger.get("tokenizer_analysis", {}).get("tokenizers", {})
    tok_rows = [
        "| Tokenizer | Vocab Size | Arabic Script Fertility | Franco / Arabizi Fertility | English Fertility | Franco Split Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tname, td in tok_info.items():
        cf = td.get("corpus_fertility", {})
        dw = td.get("diagnostic_words", {})
        ar_f = cf.get("arabic_script", {}).get("mean_fertility", dw.get("arabic_script", {}).get("mean_subwords_per_word"))
        fr_f = cf.get("arabizi", {}).get("mean_fertility", dw.get("arabizi_franco", {}).get("mean_subwords_per_word"))
        en_f = cf.get("english", {}).get("mean_fertility", dw.get("english", {}).get("mean_subwords_per_word"))
        fr_sr = cf.get("arabizi", {}).get("split_rate", dw.get("arabizi_franco", {}).get("split_rate"))
        tok_rows.append(
            f"| `{tname}` | {td.get('vocab_size', 'N/A')} | {_fmt(ar_f, 3)} | {_fmt(fr_f, 3)} | {_fmt(en_f, 3)} | {_fmt(fr_sr, 3)} |"
        )
    tokenizer_table = "\n".join(tok_rows) if len(tok_rows) > 2 else "_Run tokenizer analysis to populate._"

    return {
        "MASTER_COMPARISON": master_table,
        "ABLATION_1": ablation1_table,
        "ABLATION_2": ablation2_table,
        "ERROR_ANALYSIS": error_analysis_table,
        "TOKENIZER_ANALYSIS": tokenizer_table,
        "ZERO_SHOT": zero_shot_table,
        "ROBUSTNESS": robustness_table,
        "IAA": iaa_table,
    }


def sync_report(
    metrics_path: str | Path = "outputs/metrics/results.json",
    report_path: str | Path = "docs/report.md",
) -> Path:
    """Replace all `<!-- AUTO_BLOCK:KEY -->...<!-- END_AUTO_BLOCK:KEY -->` blocks in report.md."""
    ledger = load_json(metrics_path)
    tables = build_summary_tables(ledger)

    rp = Path(report_path)
    if not rp.exists():
        raise FileNotFoundError(f"Report file not found at {rp}")
    text = rp.read_text(encoding="utf-8")

    for key, md_table in tables.items():
        pattern = re.compile(
            rf"(<!-- AUTO_BLOCK:{key} -->)(.*?)(<!-- END_AUTO_BLOCK:{key} -->)",
            re.DOTALL,
        )
        text = pattern.sub(lambda m, tbl=md_table: f"{m.group(1)}\n{tbl}\n{m.group(3)}", text)

    rp.write_text(text, encoding="utf-8")
    return rp
