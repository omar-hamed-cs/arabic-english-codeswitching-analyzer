"""Bonus 5.3a — Zero-Shot Cross-Lingual Transfer Evaluation (Arabic–English -> Hindi–English).

Evaluates models trained strictly on Arabic/Arabizi–English LID directly (zero gradient steps)
on the unseen **LinCE Hindi–English (`lid_hineng`)** benchmark, where Romanized Hindi (`lang2`)
is mapped to Slot 0 (Non-English L1), English (`lang1`) to Slot 1 (`EN`), and `other/ne/mixed/fw`
to Slot 2 (`OTHER`).

Produces quantitative per-class transfer metrics and an analytical breakdown explaining WHAT
transfers cleanly (English lexical features, punctuation/mentions/NEs, non-English subword cues)
vs. WHAT degrades (Romanized Hindi phonology absent from Arabic/Arabizi training data).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence

from src.data.loaders import LID_ID2LABEL
from src.evaluation.metrics import compute_lid_metrics


def evaluate_zero_shot_transfer(
    hineng_records: Sequence[Dict[str, Any]],
    predict_fn: Callable[[Sequence[Dict[str, Any]]], List[List[int]]],
    model_name: str,
) -> Dict[str, Any]:
    """Run zero-shot evaluation on LinCE Hindi–English and analyze transfer behavior."""
    pred_seqs = predict_fn(hineng_records)

    all_gold: List[int] = []
    all_pred: List[int] = []
    hindi_as_ar = 0
    hindi_as_en = 0
    hindi_as_other = 0
    total_hindi = 0

    qualitative: List[Dict[str, Any]] = []

    for rec, preds in zip(hineng_records, pred_seqs):
        golds = rec["label_ids"]
        L = min(len(golds), len(preds))
        golds = golds[:L]
        preds = preds[:L]
        all_gold.extend(golds)
        all_pred.extend(preds)

        for g, p in zip(golds, preds):
            if g == 0:  # Romanized Hindi (unseen L1)
                total_hindi += 1
                if p == 0:
                    hindi_as_ar += 1
                elif p == 1:
                    hindi_as_en += 1
                else:
                    hindi_as_other += 1

        if len(qualitative) < 6 and any(g == 0 for g in golds) and any(g == 1 for g in golds):
            qualitative.append(
                {
                    "tokens": rec["tokens"][:L],
                    "gold_mapped": ["L1_HINDI" if g == 0 else LID_ID2LABEL[g] for g in golds],
                    "pred": ["L1_NON_EN" if p == 0 else LID_ID2LABEL[p] for p in preds],
                }
            )

    metrics = compute_lid_metrics(all_gold, all_pred)
    hindi_transfer_breakdown = {
        "total_romanized_hindi_tokens": total_hindi,
        "mapped_to_non_en_slot_rate": round(hindi_as_ar / max(1, total_hindi), 4),
        "misclassified_as_en_rate": round(hindi_as_en / max(1, total_hindi), 4),
        "misclassified_as_other_rate": round(hindi_as_other / max(1, total_hindi), 4),
    }

    return {
        "model": model_name,
        "source_pair": "Arabic / Arabizi – English",
        "target_pair": "Hindi (Romanized) – English (LinCE lid_hineng dev)",
        "metrics": metrics,
        "hindi_slot_transfer": hindi_transfer_breakdown,
        "qualitative_examples": qualitative,
    }
