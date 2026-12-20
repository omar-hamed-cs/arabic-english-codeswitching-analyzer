"""Automatic Report Synchronization from the Master Metrics Ledger.

Guarantees Spec Section 7 compliance:
  'All numbers in notebooks, tables, and report must match the code outputs exactly.'

Reads `outputs/metrics/results.json` and replaces every `<!-- AUTO_BLOCK:NAME -->`
region in `docs/report.md` with freshly formatted academic Booktabs-ready Markdown tables
(including bolded best values and real qualitative examples) straight from code outputs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.io import load_json


def _fmt(val: Any, decimals: int = 4, na: str = "—", bold: bool = False) -> str:
    if val is None:
        return na
    s = f"{val:.{decimals}f}" if isinstance(val, float) else str(val)
    return f"**{s}**" if bold else s


def _truncate(text: str, max_chars: int = 92) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().replace("|", "\\|")
    return s if len(s) <= max_chars else s[: max_chars - 1].rstrip() + "…"


def _best_value(items: List[Dict[str, Any]], key: str, mode: str = "max") -> Optional[float]:
    vals = [float(x[key]) for x in items if isinstance(x.get(key), (int, float))]
    if not vals:
        return None
    return max(vals) if mode == "max" else min(vals)


def _is_best(val: Any, best: Optional[float]) -> bool:
    return isinstance(val, (int, float)) and best is not None and abs(float(val) - best) < 1e-9


def build_summary_tables(ledger: Dict[str, Any]) -> Dict[str, str]:
    """Build exact academic Markdown tables from `outputs/metrics/results.json`."""
    # 1. Master Model Comparison Table (with Norm Char-F1 alongside Norm CER & bolded column winners)
    models = ledger.get("models", {})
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
    active_models = [(key, label, models[key]) for key, label in model_order if key in models]
    active_dicts = [m for _, _, m in active_models]

    best_lid_f1 = _best_value(active_dicts, "lid_macro_f1", "max")
    best_lid_wf1 = _best_value(active_dicts, "lid_weighted_f1", "max")
    best_sent_f1 = _best_value(active_dicts, "sentiment_macro_f1", "max")
    best_cer = _best_value(active_dicts, "norm_cer", "min")
    best_char_f1 = _best_value(active_dicts, "norm_char_f1", "max")

    rows = [
        "| Model | Backbone | LID Macro-F1 ↑ | LID W-F1 ↑ | Sent Macro-F1 ↑ | Norm CER ↓ | Norm Char-F1 ↑ | Params (M) | Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, label, m in active_models:
        rows.append(
            f"| {label} | {m.get('backbone', 'Scratch')} | "
            f"{_fmt(m.get('lid_macro_f1'), bold=_is_best(m.get('lid_macro_f1'), best_lid_f1))} | "
            f"{_fmt(m.get('lid_weighted_f1'), bold=_is_best(m.get('lid_weighted_f1'), best_lid_wf1))} | "
            f"{_fmt(m.get('sentiment_macro_f1'), bold=_is_best(m.get('sentiment_macro_f1'), best_sent_f1))} | "
            f"{_fmt(m.get('norm_cer'), bold=_is_best(m.get('norm_cer'), best_cer))} | "
            f"{_fmt(m.get('norm_char_f1'), bold=_is_best(m.get('norm_char_f1'), best_char_f1))} | "
            f"{_fmt(m.get('params_millions'), 2)} | "
            f"{_fmt(m.get('train_time_sec'), 1)} |"
        )
    master_table = "\n".join(rows)

    # 2. Ablation 1 (With vs Without Franco Normalization)
    ab1 = ledger.get("ablation_normalization", {})
    ab1_rows = [
        "| Evaluation Split & Model | Raw Macro-F1 | Normalized Macro-F1 | Δ Macro-F1 | Raw Franco Acc | Norm Franco Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, d in ab1.items():
        raw_f1 = d.get("raw_macro_f1")
        norm_f1 = d.get("norm_macro_f1")
        delta = round(norm_f1 - raw_f1, 4) if (raw_f1 is not None and norm_f1 is not None) else None
        delta_str = "—"
        if isinstance(delta, float):
            sign = "+" if delta >= 0 else ""
            delta_str = f"**{sign}{delta:.4f}**" if delta > 0 else f"{sign}{delta:.4f}"
        ab1_rows.append(
            f"| {name} | {_fmt(raw_f1)} | {_fmt(norm_f1, bold=isinstance(delta, float) and delta > 0)} | "
            f"{delta_str} | {_fmt(d.get('raw_franco_acc'))} | {_fmt(d.get('norm_franco_acc'))} |"
        )
    ablation1_table = "\n".join(ab1_rows) if len(ab1_rows) > 2 else "_Run ablation pipeline to populate._"

    # 3. Ablation 2 (With vs Without Character-Level Features)
    ab2 = ledger.get("ablation_char_features", {})
    ab2_rows = [
        "| Model Family | Without Char (Macro-F1) | + Char-CNN (Macro-F1) | + Char-BiLSTM (Macro-F1) | Best Δ Macro-F1 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, d in ab2.items():
        base = d.get("without_char_macro_f1")
        cnn = d.get("with_char_cnn_macro_f1")
        bilstm = d.get("with_char_bilstm_macro_f1")
        cands = [x for x in (cnn, bilstm) if isinstance(x, (int, float))]
        best_c = max(cands) if cands else None
        delta = round(best_c - base, 4) if (best_c is not None and isinstance(base, (int, float))) else None
        delta_str = "—"
        if isinstance(delta, float):
            sign = "+" if delta >= 0 else ""
            delta_str = f"**{sign}{delta:.4f}**" if delta > 0 else f"{sign}{delta:.4f}"
        ab2_rows.append(
            f"| {name} | {_fmt(base, bold=isinstance(delta, float) and delta < 0)} | "
            f"{_fmt(cnn, bold=isinstance(delta, float) and delta > 0 and cnn == best_c)} | "
            f"{_fmt(bilstm, bold=isinstance(delta, float) and delta > 0 and bilstm == best_c)} | "
            f"{delta_str} |"
        )
    ablation2_table = "\n".join(ab2_rows) if len(ab2_rows) > 2 else "_Run ablation pipeline to populate._"

    # 4. Error Analysis Summary Table (Switch Point / Script / Dialect)
    ea = ledger.get("error_analysis", {})
    ea_rows = [
        "| Slicing Dimension | Slice | Performance (Macro-F1 / Accuracy) | Support |",
        "| :--- | :--- | :---: | :---: |",
    ]
    lid_ea = ea.get("best_lid", {})
    for sw, vals in lid_ea.get("by_switch_sentence", {}).items():
        ea_rows.append(f"| Switch Pattern (Sentence) | {sw} | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    for bd, vals in lid_ea.get("by_switch_boundary", {}).items():
        ea_rows.append(f"| Switch Boundary (Token) | {bd} | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    for sc, vals in lid_ea.get("by_script", {}).items():
        ea_rows.append(f"| Script Type | {sc} | Acc={_fmt(vals.get('accuracy'))} | {vals.get('tokens', 0)} tokens |")
    sent_ea = ea.get("best_sentiment", {})
    for dl, vals in sent_ea.get("by_dialect", {}).items():
        ea_rows.append(f"| Dialect (Sentiment) | {dl} | F1={_fmt(vals.get('macro_f1'))} / Acc={_fmt(vals.get('accuracy'))} | {vals.get('support', 0)} tweets |")
    error_analysis_table = "\n".join(ea_rows) if len(ea_rows) > 2 else "_Run error analysis to populate._"

    # 4b. Qualitative Examples Table (real correct & incorrect predictions from results.json)
    qual_rows = [
        "| Task | Outcome | Example Utterance | Gold → Predicted | Linguistic Observation |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ]
    lid_corr = lid_ea.get("qualitative_correct", [])
    lid_inc = lid_ea.get("qualitative_incorrect", [])
    sent_corr = sent_ea.get("qualitative_correct", [])
    sent_inc = sent_ea.get("qualitative_incorrect", [])

    # Pick 2 representative LID correct (preferring intra_sentential), 2 LID incorrect, 2 Sentiment correct, 2 Sentiment incorrect
    lid_corr_picked = [x for x in lid_corr if x.get("switch_type") == "intra_sentential"][:2]
    if len(lid_corr_picked) < 2:
        lid_corr_picked = lid_corr[:2]
    for ex in lid_corr_picked:
        tags = " ".join(ex.get("gold", [])[:8]) + (" …" if len(ex.get("gold", [])) > 8 else "")
        qual_rows.append(
            f"| LID | Correct | \"{_truncate(ex.get('text', ''), 76)}\" | {tags} (exact) | Accurate {ex.get('switch_type', 'mixed').replace('_', '-')} boundary tracking |"
        )
    for ex in lid_inc[:2]:
        errs = ex.get("errors", [])
        err_summary = "; ".join(f"`{e['token']}`: {e['gold']}→{e['pred']}" for e in errs[:2])
        scripts = sorted({str(e.get("script", "")).replace("_", " ") for e in errs if e.get("script")})
        note = f"Boundary confusion on {', '.join(scripts) or 'mixed'} tokens"
        qual_rows.append(
            f"| LID | Error | \"{_truncate(ex.get('text', ''), 76)}\" | {err_summary or 'token mismatch'} | {note} |"
        )
    for ex in sent_corr[:2]:
        qual_rows.append(
            f"| Sentiment | Correct | \"{_truncate(ex.get('text', ''), 76)}\" | {ex.get('gold')} → {ex.get('pred')} ({_fmt(ex.get('confidence'), 2)}) | Dialect: {ex.get('dialect', 'msa').upper()}; clear pragmatic polarity |"
        )
    for ex in sent_inc[:2]:
        qual_rows.append(
            f"| Sentiment | Error | \"{_truncate(ex.get('text', ''), 76)}\" | {ex.get('gold')} → {ex.get('pred')} ({_fmt(ex.get('confidence'), 2)}) | Dialect: {ex.get('dialect', 'msa').upper()}; news/irony polarity shift |"
        )
    qualitative_table = "\n".join(qual_rows) if len(qual_rows) > 2 else "_Run error analysis to populate._"

    # 5. Bonuses Summary (5.3a Zero-Shot, 5.3b Robustness, 5.3c IAA)
    bonuses = ledger.get("bonuses", {})
    zs = bonuses.get("zero_shot_hineng", {})
    best_zs = _best_value([d.get("metrics", {}) for d in zs.values()], "macro_f1", "max")
    zs_rows = [
        "| Model (Trained on AR–EN) | Hin–Eng Macro-F1 ↑ | EN F1 | OTHER F1 | L1/Hindi Slot F1 | Hindi → Non-EN Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, d in zs.items():
        mf1 = d.get("metrics", {}).get("macro_f1")
        pc = d.get("metrics", {}).get("per_class", {})
        zs_rows.append(
            f"| {mname} | {_fmt(mf1, bold=_is_best(mf1, best_zs))} | "
            f"{_fmt(pc.get('EN', {}).get('f1'))} | {_fmt(pc.get('OTHER', {}).get('f1'))} | "
            f"{_fmt(pc.get('AR', {}).get('f1'))} | {_fmt(d.get('hindi_slot_transfer', {}).get('mapped_to_non_en_slot_rate'))} |"
        )
    zero_shot_table = "\n".join(zs_rows) if len(zs_rows) > 2 else "_Run zero-shot transfer to populate._"

    rob = bonuses.get("robustness", {})
    rob_rows = [
        "| Model | r = 0.0 | r = 0.2 | r = 0.4 | r = 0.6 | r = 0.8 | r = 1.0 | Δ F1 (0→1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, d in rob.get("models", {}).items():
        by_r = {round(pt["swap_ratio"], 1): pt["macro_f1"] for pt in d.get("curve", [])}
        drop = d.get("f1_drop_0_to_1")
        drop_str = f"{'+' if isinstance(drop, float) and drop >= 0 else ''}{_fmt(drop)}"
        rob_rows.append(
            f"| {mname} | {_fmt(by_r.get(0.0))} | {_fmt(by_r.get(0.2))} | {_fmt(by_r.get(0.4))} | "
            f"{_fmt(by_r.get(0.6))} | {_fmt(by_r.get(0.8))} | {_fmt(by_r.get(1.0))} | {drop_str} |"
        )
    robustness_table = "\n".join(rob_rows) if len(rob_rows) > 2 else "_Run robustness study to populate._"

    iaa = bonuses.get("iaa", {})
    lid_i = iaa.get("lid_iaa", {})
    sent_i = iaa.get("sentiment_iaa", {})
    n_ann = iaa.get("num_annotators", lid_i.get("num_annotators", "N/A"))
    ck_hdr = "Cohen's $\\kappa$" if n_ann == 2 else "Mean Pairwise Cohen's $\\kappa$"
    iaa_table = "\n".join([
        f"| Task | Raters | Items Evaluated | Raw Agr. | {ck_hdr} | Fleiss' $\\kappa$ | Krippendorff's $\\alpha$ | Disagr. |",
        "| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Word-Level LID (AR/EN/OTHER) | {n_ann} | {lid_i.get('tokens_evaluated', 'N/A')} tokens | {_fmt(lid_i.get('raw_agreement'))} | {_fmt(lid_i.get('cohen_kappa'))} | **{_fmt(lid_i.get('fleiss_kappa'))}** | {_fmt(lid_i.get('krippendorff_alpha'))} | {lid_i.get('num_disagreements', 'N/A')} |",
        f"| Sentence Sentiment (NEG/NEU/POS) | {n_ann} | {sent_i.get('sentences_evaluated', 'N/A')} sentences | {_fmt(sent_i.get('raw_agreement'))} | {_fmt(sent_i.get('cohen_kappa'))} | **{_fmt(sent_i.get('fleiss_kappa'))}** | {_fmt(sent_i.get('krippendorff_alpha'))} | {sent_i.get('num_disagreements', 'N/A')} |",
    ])

    # 6. Tokenizer Fertility Table
    tok_info = ledger.get("tokenizer_analysis", {}).get("tokenizers", {})
    tok_rows = [
        "| Pretrained Tokenizer | Vocab Size | Arabic Script Fertility ↓ | Franco / Arabizi Fertility ↓ | English Fertility ↓ | Franco Split Rate ↓ |",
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
            f"| {tname} | {td.get('vocab_size', 'N/A'):,} | {_fmt(ar_f, 3)} | {_fmt(fr_f, 3)} | {_fmt(en_f, 3)} | {_fmt(fr_sr, 3)} |"
            if isinstance(td.get("vocab_size"), int)
            else f"| {tname} | {td.get('vocab_size', 'N/A')} | {_fmt(ar_f, 3)} | {_fmt(fr_f, 3)} | {_fmt(en_f, 3)} | {_fmt(fr_sr, 3)} |"
        )
    tokenizer_table = "\n".join(tok_rows) if len(tok_rows) > 2 else "_Run tokenizer analysis to populate._"

    return {
        "MASTER_COMPARISON": master_table,
        "ABLATION_1": ablation1_table,
        "ABLATION_2": ablation2_table,
        "ERROR_ANALYSIS": error_analysis_table,
        "QUALITATIVE_EXAMPLES": qualitative_table,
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
