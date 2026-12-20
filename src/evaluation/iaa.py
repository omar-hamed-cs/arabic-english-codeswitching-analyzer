"""Bonus 5.3c — Multi-Annotator Inter-Annotator Agreement (IAA) Calculator.

Supports both 2-annotator and N-annotator (e.g., 5-annotator Google Sheet overlap) passes:
  - Exact Fleiss' kappa across N >= 2 annotators
  - Exact Cohen's kappa (2-annotator direct score AND full pairwise Cohen's kappa matrix + mean for N >= 3)
  - Generalized multi-annotator nominal Krippendorff's alpha (handles N >= 2 & optional missing ratings)
  - Unanimous agreement, mean pairwise raw agreement, confusion matrix, and adjudication disagreement logs

Evaluates both:
  1. Word-level Language Identification (`AR`, `EN`, `OTHER`)
  2. Sentence-level Sentiment Classification (`NEG`, `NEU`, `POS`)
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.data.loaders import LID_LABELS, SENT_LABELS


def fleiss_kappa(ratings_by_item: Sequence[Sequence[str]], categories: Sequence[str]) -> float:
    """Compute exact Fleiss' kappa for N items each rated by a fixed number n >= 2 of annotators.

    Args:
        ratings_by_item: sequence of length N, where each element contains n category labels
            assigned to that item by the n annotators.
        categories: list of k valid category names.
    """
    valid_items = [list(r) for r in ratings_by_item if len(r) >= 2]
    if not valid_items:
        return 0.0

    # Fleiss' kappa requires uniform rater count n across items; enforce modal/max common n
    n_raters = len(valid_items[0])
    uniform_items = [r for r in valid_items if len(r) == n_raters]
    N = len(uniform_items)
    if N == 0 or n_raters < 2:
        return 0.0

    cat_to_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    M = np.zeros((N, k), dtype=np.float64)
    for i, item_ratings in enumerate(uniform_items):
        for lbl in item_ratings:
            if lbl in cat_to_idx:
                M[i, cat_to_idx[lbl]] += 1.0

    # Keep only rows where all n_raters fell in known categories
    row_totals = M.sum(axis=1)
    mask = row_totals == n_raters
    M = M[mask]
    N = M.shape[0]
    if N == 0:
        return 0.0

    # Per-item agreement P_i = (sum_j n_ij^2 - n) / (n * (n - 1))
    P_i = (np.sum(M * M, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = float(np.mean(P_i))

    # Category proportions p_j = (1 / (N * n)) * sum_i n_ij
    p_j = np.sum(M, axis=0) / (N * n_raters)
    P_e = float(np.sum(p_j * p_j))

    if abs(1.0 - P_e) < 1e-12:
        return 1.0 if abs(1.0 - P_bar) < 1e-12 else 0.0
    return float((P_bar - P_e) / (1.0 - P_e))


def krippendorff_alpha_nominal_multi(ratings_by_item: Sequence[Sequence[Optional[str]]]) -> float:
    """Compute exact nominal Krippendorff's alpha for N >= 2 annotators (supports missing ratings)."""
    # Filter each item to non-None labels; items need >= 2 ratings to contribute to coincidence matrix
    cleaned = [[lbl for lbl in item if lbl is not None] for item in ratings_by_item]
    cleaned = [item for item in cleaned if len(item) >= 2]
    if not cleaned:
        return 0.0

    total_pairable_units = sum(len(item) for item in cleaned)
    if total_pairable_units < 2:
        return 0.0

    # Observed disagreement D_o across within-item pairs weighted by 1 / (m_u - 1)
    # Using exact Krippendorff coincidence formulation:
    #   D_o = (1 / N_total) * sum_u (1 / (m_u - 1)) * sum_{c != k} n_{u,c} * n_{u,k}
    #       = (1 / N_total) * sum_u (m_u^2 - sum_c n_{u,c}^2) / (m_u - 1)
    disagreement_sum = 0.0
    global_counts: Counter = Counter()
    for item in cleaned:
        m_u = len(item)
        c_u = Counter(item)
        global_counts.update(item)
        sum_sq = sum(v * v for v in c_u.values())
        disagreement_sum += (m_u * m_u - sum_sq) / (m_u - 1)

    d_o = disagreement_sum / total_pairable_units

    # Expected disagreement D_e from marginal frequencies across all pairable units
    denom = total_pairable_units * (total_pairable_units - 1)
    if denom == 0:
        return 1.0
    d_e = 1.0 - sum(v * (v - 1) for v in global_counts.values()) / denom
    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return float(1.0 - (d_o / d_e))


def krippendorff_alpha_nominal(coder_a: Sequence[str], coder_b: Sequence[str]) -> float:
    """Backwards-compatible 2-annotator nominal Krippendorff's alpha wrapper."""
    return krippendorff_alpha_nominal_multi(list(zip(coder_a, coder_b)))


def _safe_cohen_kappa(seq_a: Sequence[str], seq_b: Sequence[str], categories: Sequence[str]) -> float:
    if not seq_a:
        return 0.0
    if list(seq_a) == list(seq_b):
        return 1.0
    val = float(cohen_kappa_score(seq_a, seq_b, labels=list(categories)))
    return 0.0 if np.isnan(val) else val


def _evaluate_multi_rater_task(
    annotator_names: List[str],
    per_annotator_seqs: Dict[str, List[str]],
    categories: Sequence[str],
    item_meta: List[Dict[str, Any]],
    unit_key: str,
) -> Dict[str, Any]:
    """Compute Fleiss' kappa, pairwise Cohen's kappa, Krippendorff's alpha, and disagreements."""
    n_items = len(item_meta)
    n_raters = len(annotator_names)
    ratings_by_item = [
        [per_annotator_seqs[name][i] for name in annotator_names]
        for i in range(n_items)
    ]

    fk = fleiss_kappa(ratings_by_item, categories)
    ka = krippendorff_alpha_nominal_multi(ratings_by_item)

    # All pairwise Cohen's kappa and pairwise % agreement
    pairwise_kappas: Dict[str, float] = {}
    pairwise_agreements: List[float] = []
    agg_cm = np.zeros((len(categories), len(categories)), dtype=int)

    for a_name, b_name in itertools.combinations(annotator_names, 2):
        sa = per_annotator_seqs[a_name]
        sb = per_annotator_seqs[b_name]
        ck = _safe_cohen_kappa(sa, sb, categories)
        pairwise_kappas[f"{a_name}__vs__{b_name}"] = round(ck, 4)
        pairwise_agreements.append(float(np.mean([x == y for x, y in zip(sa, sb)])) if sa else 0.0)
        if sa:
            agg_cm += confusion_matrix(sa, sb, labels=list(categories))

    mean_ck = float(np.mean(list(pairwise_kappas.values()))) if pairwise_kappas else 0.0
    mean_raw_agree = float(np.mean(pairwise_agreements)) if pairwise_agreements else 0.0
    unanimous = float(np.mean([len(set(r)) == 1 for r in ratings_by_item])) if ratings_by_item else 0.0

    # Collect disagreements with per-annotator breakdown + majority label
    disagreements: List[Dict[str, Any]] = []
    for meta, votes in zip(item_meta, ratings_by_item):
        if len(set(votes)) > 1:
            counts = Counter(votes)
            maj_lbl, maj_cnt = counts.most_common(1)[0]
            entry = dict(meta)
            entry["votes"] = {name: v for name, v in zip(annotator_names, votes)}
            entry["majority_vote"] = maj_lbl
            entry["agreement_count"] = f"{maj_cnt}/{n_raters}"
            if n_raters == 2:
                entry["annotator_a"] = votes[0]
                entry["annotator_b"] = votes[1]
            disagreements.append(entry)

    return {
        unit_key: n_items,
        "num_annotators": n_raters,
        "raw_agreement": round(mean_raw_agree, 4),
        "unanimous_agreement": round(unanimous, 4),
        "cohen_kappa": round(mean_ck, 4),
        "fleiss_kappa": round(fk, 4),
        "krippendorff_alpha": round(ka, 4),
        "pairwise_cohen_kappa": pairwise_kappas,
        "confusion_matrix": agg_cm.tolist(),
        "labels": list(categories),
        "num_disagreements": len(disagreements),
        "sample_disagreements": disagreements[:15],
    }


def _discover_annotator_files(self_annotated_dir: str | Path) -> List[Path]:
    d = Path(self_annotated_dir)
    return sorted(p for p in d.glob("annotator_*.jsonl") if p.is_file())


def compute_iaa_report(
    annotator_a_path: Optional[str | Path] = None,
    annotator_b_path: Optional[str | Path] = None,
    annotator_paths: Optional[Sequence[str | Path]] = None,
    self_annotated_dir: str | Path = "data/self_annotated",
) -> Dict[str, Any]:
    """Compute full 2-annotator or N-annotator (e.g., 5-annotator) IAA diagnostics.

    Priority of inputs:
      1. `annotator_paths` (explicit list of 2..N `.jsonl` files)
      2. `annotator_a_path` and `annotator_b_path` (explicit 2-rater pair)
      3. Auto-discovery of all `annotator_*.jsonl` inside `self_annotated_dir`
    """
    if annotator_paths is not None:
        paths = [Path(p) for p in annotator_paths]
    elif annotator_a_path is not None and annotator_b_path is not None:
        paths = [Path(annotator_a_path), Path(annotator_b_path)]
    else:
        paths = _discover_annotator_files(self_annotated_dir)

    if len(paths) < 2:
        raise ValueError(f"Need at least 2 annotator JSONL files to compute IAA; found {len(paths)}: {paths}")

    by_annotator: Dict[str, Dict[str, Dict[str, Any]]] = {}
    annotator_names: List[str] = []
    for p in paths:
        records: Dict[str, Dict[str, Any]] = {}
        inferred_name = p.stem
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                records[rec["id"]] = rec
                if rec.get("annotator"):
                    inferred_name = str(rec["annotator"])
        # Ensure unique annotator key
        if inferred_name in by_annotator:
            inferred_name = p.stem
        annotator_names.append(inferred_name)
        by_annotator[inferred_name] = records

    # Find overlapping sentences annotated by ALL annotators (overlap set)
    id_sets = [set(recs.keys()) for recs in by_annotator.values()]
    common_ids = sorted(set.intersection(*id_sets)) if id_sets else []

    lid_seqs: Dict[str, List[str]] = {name: [] for name in annotator_names}
    sent_seqs: Dict[str, List[str]] = {name: [] for name in annotator_names}
    lid_meta: List[Dict[str, Any]] = []
    sent_meta: List[Dict[str, Any]] = []

    skipped_misaligned = 0
    for sid in common_ids:
        first_rec = by_annotator[annotator_names[0]][sid]
        tokens = first_rec["tokens"]

        # Verify all annotators have matching token-level LID length for this sentence
        all_have_lid = all(
            len(by_annotator[name][sid].get("lid_labels", [])) == len(tokens)
            for name in annotator_names
        )
        if all_have_lid and len(tokens) > 0:
            for idx, tok in enumerate(tokens):
                lid_meta.append({"id": sid, "token": tok, "token_index": idx})
                for name in annotator_names:
                    lid_seqs[name].append(by_annotator[name][sid]["lid_labels"][idx])
        else:
            skipped_misaligned += 1

        # Sentence-level sentiment
        all_have_sent = all(by_annotator[name][sid].get("sentiment") in SENT_LABELS for name in annotator_names)
        if all_have_sent:
            sent_meta.append({"id": sid, "text": " ".join(tokens)})
            for name in annotator_names:
                sent_seqs[name].append(by_annotator[name][sid]["sentiment"])

    lid_report = _evaluate_multi_rater_task(annotator_names, lid_seqs, LID_LABELS, lid_meta, "tokens_evaluated")
    sent_report = _evaluate_multi_rater_task(annotator_names, sent_seqs, SENT_LABELS, sent_meta, "sentences_evaluated")

    return {
        "num_annotators": len(annotator_names),
        "annotator_names": annotator_names,
        "annotator_files": [str(p) for p in paths],
        "num_shared_sentences": len(common_ids),
        "skipped_misaligned_lid_sentences": skipped_misaligned,
        "lid_iaa": lid_report,
        "sentiment_iaa": sent_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 2-annotator or multi-annotator IAA (Cohen's & Fleiss' kappa)")
    parser.add_argument("--dir", default="data/self_annotated", help="Directory containing annotator_*.jsonl files")
    parser.add_argument("--files", nargs="*", default=None, help="Explicit list of annotator JSONL files")
    args = parser.parse_args()

    report = compute_iaa_report(annotator_paths=args.files, self_annotated_dir=args.dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
