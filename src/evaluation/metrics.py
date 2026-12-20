"""Core evaluation metrics and plotting utilities for LID, Sentiment, and Normalization."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data.loaders import LID_LABELS, SENT_LABELS


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute Macro-F1, Weighted-F1, Accuracy, per-class P/R/F1/support, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(label_names)))

    if len(y_true_arr) == 0:
        return {
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "accuracy": 0.0,
            "support": 0,
            "per_class": {},
            "confusion_matrix": [],
        }

    p, r, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, name in enumerate(label_names)
    }
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    return {
        "macro_f1": round(float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "support": int(len(y_true_arr)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_lid_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    """Token-level LID evaluation metrics (`AR`, `EN`, `OTHER`)."""
    return compute_classification_metrics(y_true, y_pred, LID_LABELS)


def compute_sentiment_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    """Sentence-level 3-class sentiment metrics (`NEG`, `NEU`, `POS`)."""
    return compute_classification_metrics(y_true, y_pred, SENT_LABELS)


def _levenshtein(seq1: Sequence[Any], seq2: Sequence[Any]) -> int:
    m, n = len(seq1), len(seq2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        a = seq1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if a == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def compute_normalization_metrics(preds: Sequence[str], refs: Sequence[str]) -> Dict[str, Any]:
    """Compute Character Error Rate (CER), Word Error Rate (WER), Exact Match, and Char-F1."""
    if not refs:
        return {"cer": 1.0, "wer": 1.0, "exact_match": 0.0, "char_f1": 0.0, "count": 0}

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact = 0
    char_f1s = []

    for pred, ref in zip(preds, refs):
        p = str(pred).strip()
        r = str(ref).strip()
        if p == r:
            exact += 1
        total_char_edits += _levenshtein(list(p), list(r))
        total_ref_chars += max(1, len(r))

        pw = p.split()
        rw = r.split()
        total_word_edits += _levenshtein(pw, rw)
        total_ref_words += max(1, len(rw))

        # Character-bag F1
        pc = Counter(p)
        rc = Counter(r)
        overlap = sum((pc & rc).values())
        prec = overlap / max(1, len(p))
        rec = overlap / max(1, len(r))
        char_f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)

    n = len(refs)
    return {
        "cer": round(total_char_edits / max(1, total_ref_chars), 4),
        "wer": round(total_word_edits / max(1, total_ref_words), 4),
        "exact_match": round(exact / n, 4),
        "char_f1": round(float(np.mean(char_f1s)), 4),
        "count": n,
    }


def plot_loss_curves(
    history: Dict[str, List[float]],
    title: str,
    save_path: str | Path,
    metric_key: str | None = None,
    metric_label: str = "Val Metric",
) -> Path:
    """Save clean publication-ready training/validation loss (and optional metric) curves."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    has_metric = metric_key is not None and metric_key in history and len(history[metric_key]) == len(epochs)

    fig, axes = plt.subplots(1, 2 if has_metric else 1, figsize=(11 if has_metric else 6, 4.2), dpi=150)
    if not has_metric:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(epochs, history.get("train_loss", []), marker="o", linewidth=2, label="Train Loss")
    if "val_loss" in history and history["val_loss"]:
        ax0.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Val Loss")
    ax0.set_title(f"{title} — Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Cross-Entropy Loss")
    ax0.grid(alpha=0.3)
    ax0.legend()

    if has_metric and metric_key is not None:
        ax1 = axes[1]
        ax1.plot(epochs, history[metric_key], marker="^", color="#2ca02c", linewidth=2, label=metric_label)
        ax1.set_title(f"{title} — {metric_label}")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel(metric_label)
        ax1.grid(alpha=0.3)
        ax1.legend()

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str],
    title: str,
    save_path: str | Path,
) -> Path:
    """Save annotated confusion matrix heatmap."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=float)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, np.where(row_sums == 0, 1, row_sums))

    annot = np.empty_like(arr, dtype=object)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            annot[i, j] = f"{int(arr[i, j])}\n({norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=150)
    sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels, vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
