"""Structured error analysis across Switch Point, Script, and Dialect dimensions.

Directly implements Spec Section 5 mandatory error analysis:
  (a) Switch point: intra-sentential vs. inter-sentential vs. monolingual sentences,
      PLUS exact switch-boundary tokens vs. non-switch tokens.
  (b) Script: Arabic script vs. Franco/Arabizi vs. English vs. English-in-Arabic-script.
  (c) Dialect: MSA vs. Egyptian vs. Gulf vs. Levantine vs. Maghrebi (+ sarcasm slice).
  (d) Qualitative extraction of representative correct and incorrect predictions.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence

from src.data.loaders import LID_ID2LABEL, LID_LABELS, SENT_ID2LABEL, SENT_LABELS
from src.data.preprocessing import get_switch_point_mask
from src.evaluation.metrics import compute_lid_metrics, compute_sentiment_metrics


def analyze_lid_errors(sentence_predictions: Sequence[Dict[str, Any]], max_examples: int = 8) -> Dict[str, Any]:
    """Run sliced LID error analysis by switch point and script + extract qualitative examples.

    Each item in `sentence_predictions` must contain:
      - `tokens`: List[str]
      - `gold_ids`: List[int]
      - `pred_ids`: List[int]
      - `raw_scripts`: List[str] (e.g., 'arabizi', 'arabic_script', 'english', 'shared_ne', 'other_punct')
      - `switch_type`: str ('intra_sentential', 'inter_sentential', 'monolingual_ar', 'monolingual_en')
    """
    all_gold: List[int] = []
    all_pred: List[int] = []

    by_switch_sentence: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})
    by_boundary: Dict[str, Dict[str, List[int]]] = {
        "at_switch_point": {"y_true": [], "y_pred": []},
        "non_switch_token": {"y_true": [], "y_pred": []},
    }
    by_script: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})

    correct_examples: List[Dict[str, Any]] = []
    incorrect_examples: List[Dict[str, Any]] = []

    for item in sentence_predictions:
        tokens = item["tokens"]
        golds = item["gold_ids"]
        preds = item["pred_ids"]
        scripts = item.get("raw_scripts", ["unknown"] * len(tokens))
        sw_type = item.get("switch_type", "unknown")

        L = min(len(tokens), len(golds), len(preds))
        tokens = tokens[:L]
        golds = golds[:L]
        preds = preds[:L]
        scripts = scripts[:L]

        all_gold.extend(golds)
        all_pred.extend(preds)

        by_switch_sentence[sw_type]["y_true"].extend(golds)
        by_switch_sentence[sw_type]["y_pred"].extend(preds)

        gold_labels = [LID_ID2LABEL[g] for g in golds]
        pred_labels = [LID_ID2LABEL[p] for p in preds]
        sw_mask = get_switch_point_mask(gold_labels)

        for tok, g, p, sc, is_sw in zip(tokens, golds, preds, scripts, sw_mask):
            b_key = "at_switch_point" if is_sw else "non_switch_token"
            by_boundary[b_key]["y_true"].append(g)
            by_boundary[b_key]["y_pred"].append(p)

            # Group script cleanly: Arabic script vs Franco/Arabizi vs English/Other
            if sc in ("arabic_script", "arabizi", "ar_translit_en"):
                sc_group = sc
            elif sc in ("english", "latin"):
                sc_group = "latin_english"
            else:
                sc_group = "other_ne_punct"
            by_script[sc_group]["y_true"].append(g)
            by_script[sc_group]["y_pred"].append(p)

        # Qualitative sample selection (prefer interesting code-switched sentences)
        mismatches = [
            {"token": t, "gold": gl, "pred": pl, "script": sc}
            for t, gl, pl, sc in zip(tokens, gold_labels, pred_labels, scripts)
            if gl != pl
        ]
        sample_summary = {
            "text": " ".join(tokens),
            "switch_type": sw_type,
            "gold": gold_labels,
            "pred": pred_labels,
            "num_errors": len(mismatches),
            "errors": mismatches[:5],
        }
        if len(mismatches) == 0 and len(tokens) >= 4:
            if len(correct_examples) < max_examples and (sw_type == "intra_sentential" or len(correct_examples) < max_examples // 2):
                correct_examples.append(sample_summary)
        elif len(mismatches) > 0:
            if len(incorrect_examples) < max_examples:
                incorrect_examples.append(sample_summary)

    # Compute accuracy & F1 per slice
    switch_sentence_metrics = {
        k: {
            "macro_f1": compute_lid_metrics(v["y_true"], v["y_pred"])["macro_f1"],
            "weighted_f1": compute_lid_metrics(v["y_true"], v["y_pred"])["weighted_f1"],
            "accuracy": compute_lid_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "tokens": len(v["y_true"]),
        }
        for k, v in sorted(by_switch_sentence.items())
    }
    boundary_metrics = {
        k: {
            "macro_f1": compute_lid_metrics(v["y_true"], v["y_pred"])["macro_f1"],
            "accuracy": compute_lid_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "tokens": len(v["y_true"]),
        }
        for k, v in by_boundary.items()
    }
    script_metrics = {
        k: {
            "accuracy": compute_lid_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "ar_recall": round(
                sum(1 for g, p in zip(v["y_true"], v["y_pred"]) if g == 0 and p == 0)
                / max(1, sum(1 for g in v["y_true"] if g == 0)),
                4,
            )
            if any(g == 0 for g in v["y_true"])
            else None,
            "weighted_f1": compute_lid_metrics(v["y_true"], v["y_pred"])["weighted_f1"],
            "tokens": len(v["y_true"]),
        }
        for k, v in sorted(by_script.items())
    }

    return {
        "overall": compute_lid_metrics(all_gold, all_pred),
        "by_switch_sentence": switch_sentence_metrics,
        "by_switch_boundary": boundary_metrics,
        "by_script": script_metrics,
        "qualitative_correct": correct_examples,
        "qualitative_incorrect": incorrect_examples,
    }


def analyze_sentiment_errors(predictions: Sequence[Dict[str, Any]], max_examples: int = 8) -> Dict[str, Any]:
    """Run sliced Sentiment error analysis by dialect (+ sarcasm/script where available).

    Each item must contain: `text`, `gold_id`, `pred_id`, `dialect` (optional `sarcasm`, `has_franco`, `confidence`).
    """
    all_gold = [int(x["gold_id"]) for x in predictions]
    all_pred = [int(x["pred_id"]) for x in predictions]

    by_dialect: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})
    by_sarcasm: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})
    by_script_presence: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})

    correct_examples: List[Dict[str, Any]] = []
    incorrect_examples: List[Dict[str, Any]] = []

    for item in predictions:
        g = int(item["gold_id"])
        p = int(item["pred_id"])
        dialect = str(item.get("dialect", "unknown"))
        by_dialect[dialect]["y_true"].append(g)
        by_dialect[dialect]["y_pred"].append(p)

        if "sarcasm" in item and item["sarcasm"] is not None:
            s_key = "sarcastic" if int(item["sarcasm"]) == 1 else "non_sarcastic"
            by_sarcasm[s_key]["y_true"].append(g)
            by_sarcasm[s_key]["y_pred"].append(p)

        if "has_franco" in item:
            f_key = "with_franco" if item["has_franco"] else "arabic_and_en_only"
            by_script_presence[f_key]["y_true"].append(g)
            by_script_presence[f_key]["y_pred"].append(p)

        ex = {
            "text": item["text"],
            "dialect": dialect,
            "gold": SENT_ID2LABEL[g],
            "pred": SENT_ID2LABEL[p],
            "confidence": round(float(item.get("confidence", 0.0)), 4),
        }
        if g == p and len(correct_examples) < max_examples:
            correct_examples.append(ex)
        elif g != p and len(incorrect_examples) < max_examples:
            incorrect_examples.append(ex)

    dialect_metrics = {
        k: {
            "macro_f1": compute_sentiment_metrics(v["y_true"], v["y_pred"])["macro_f1"],
            "accuracy": compute_sentiment_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "support": len(v["y_true"]),
        }
        for k, v in sorted(by_dialect.items())
    }
    sarcasm_metrics = {
        k: {
            "macro_f1": compute_sentiment_metrics(v["y_true"], v["y_pred"])["macro_f1"],
            "accuracy": compute_sentiment_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "support": len(v["y_true"]),
        }
        for k, v in sorted(by_sarcasm.items())
    }
    script_metrics = {
        k: {
            "macro_f1": compute_sentiment_metrics(v["y_true"], v["y_pred"])["macro_f1"],
            "accuracy": compute_sentiment_metrics(v["y_true"], v["y_pred"])["accuracy"],
            "support": len(v["y_true"]),
        }
        for k, v in sorted(by_script_presence.items())
    }

    return {
        "overall": compute_sentiment_metrics(all_gold, all_pred),
        "by_dialect": dialect_metrics,
        "by_sarcasm": sarcasm_metrics,
        "by_script": script_metrics,
        "qualitative_correct": correct_examples,
        "qualitative_incorrect": incorrect_examples,
    }
