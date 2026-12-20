"""Bonus 5.3b — Controlled Code-Switching Robustness Study.

Generates synthetic Arabic–English code-switched sentences at controlled word-swapping
ratios `r ∈ {0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0}` and measures how each sentiment model's
Macro-F1 and prediction consistency degrade as the switching ratio rises.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.preprocessing import normalize_arabic_orthography, tokenize_social_text
from src.evaluation.metrics import compute_sentiment_metrics

# Bilingual Arabic (MSA + Egyptian) <-> English content-word dictionary for controlled swapping
AR_TO_EN_SWAP_DICT: Dict[str, str] = {
    # Sentiment & evaluative adjectives
    "جميل": "beautiful", "جميلة": "beautiful", "رائع": "wonderful", "رائعة": "wonderful",
    "ممتاز": "excellent", "ممتازة": "excellent", "حلو": "nice", "حلوة": "nice",
    "جامد": "awesome", "جامدة": "awesome", "تحفة": "amazing", "مفيد": "useful",
    "سعيد": "happy", "مبسوط": "happy", "فرحان": "happy", "سريع": "fast", "سهل": "easy",
    "جديد": "new", "جديدة": "new", "كبير": "big", "كبيرة": "big", "صغير": "small",
    "مهم": "important", "مهمة": "important", "عظيم": "great", "أفضل": "better", "افضل": "better",
    "سيء": "bad", "سيئة": "bad", "وحش": "bad", "وحشة": "bad", "زفت": "terrible",
    "ممل": "boring", "فاشل": "failed", "فاشلة": "failed", "صعب": "difficult", "غالي": "expensive",
    "غالية": "expensive", "رخيص": "cheap", "بطيء": "slow", "بارد": "cold", "زعلان": "sad",
    "حزين": "sad", "مقرف": "disgusting", "مستفز": "annoying", "غلط": "wrong", "صح": "right",
    "حقيقي": "real", "طبيعي": "normal", "عادي": "normal", "قوي": "strong", "ضعيف": "weak",
    # Common nouns & social media vocabulary
    "فيلم": "movie", "الفيلم": "the movie", "كتاب": "book", "الكتاب": "the book",
    "موضوع": "topic", "الموضوع": "the topic", "مشكلة": "problem", "المشكلة": "the problem",
    "حاجة": "thing", "شغل": "work", "الشغل": "the work", "وقت": "time", "الوقت": "the time",
    "يوم": "day", "اليوم": "today", "النهاردة": "today", "بكرة": "tomorrow", "امبارح": "yesterday",
    "مكان": "place", "المكان": "the place", "خدمة": "service", "الخدمة": "the service",
    "أكل": "food", "الأكل": "the food", "اكل": "food", "الاكل": "the food",
    "سعر": "price", "السعر": "the price", "أسعار": "prices", "الأسعار": "the prices",
    "ناس": "people", "الناس": "the people", "شخص": "person", "صديق": "friend",
    "فكرة": "idea", "الفكرة": "the idea", "تجربة": "experience", "التجربة": "the experience",
    "حياة": "life", "الحياة": "life", "عالم": "world", "العالم": "the world",
    "مصر": "Egypt", "تطبيق": "app", "التطبيق": "the app", "برنامج": "program",
    "فيديو": "video", "صورة": "photo", "خبر": "news", "أخبار": "news", "كلام": "talk",
    "رأي": "opinion", "سؤال": "question", "جواب": "answer", "نتيجة": "result", "النتيجة": "the result",
    "جامعة": "university", "الجامعة": "the university", "امتحان": "exam", "الامتحان": "the exam",
    "شركة": "company", "الشركة": "the company", "حكومة": "government", "الحكومة": "the government",
    "رئيس": "president", "الرئيس": "the president", "سياسة": "politics", "اقتصاد": "economy",
    "فريق": "team", "الفريق": "the team", "مباراة": "match", "المباراة": "the match",
    # High-frequency verbs & adverbs
    "جدا": "very", "جداً": "very", "أوي": "very", "اوي": "very", "كتير": "a lot",
    "كثير": "a lot", "دائما": "always", "أبدا": "never", "فعلا": "really", "بجد": "seriously",
    "طبعا": "of course", "يمكن": "maybe", "ممكن": "possible", "لازم": "must",
    "أحب": "love", "بحب": "love", "أكره": "hate", "بكره": "hate", "أرى": "think",
    "أعتقد": "believe", "أريد": "want", "عايز": "want", "محتاج": "need",
    "كان": "was", "كانت": "was", "مش": "not", "ليس": "not", "لكن": "but", "بس": "but",
    "لأن": "because", "عشان": "because", "مع": "with", "بدون": "without",
    "كل": "every", "بعض": "some", "أكثر": "more", "أقل": "less", "هنا": "here", "هناك": "there",
    "شكرا": "thanks", "شكراً": "thanks", "مبروك": "congrats", "للأسف": "unfortunately",
}

# Normalized key lookup for Alef/Ya variation tolerance
_NORM_SWAP_DICT: Dict[str, str] = {normalize_arabic_orthography(k): v for k, v in AR_TO_EN_SWAP_DICT.items()}


def synthesize_code_switched_text(text: str, swap_ratio: float, rng: random.Random) -> Tuple[str, float]:
    """Replace a controlled fraction `swap_ratio` of swappable Arabic tokens with English equivalents.

    Returns `(perturbed_text, actual_token_swap_rate)`.
    """
    tokens = tokenize_social_text(text)
    if not tokens or swap_ratio <= 0.0:
        return text, 0.0

    swappable_indices: List[Tuple[int, str]] = []
    for i, tok in enumerate(tokens):
        if tok in AR_TO_EN_SWAP_DICT:
            swappable_indices.append((i, AR_TO_EN_SWAP_DICT[tok]))
        else:
            norm = normalize_arabic_orthography(tok)
            if norm in _NORM_SWAP_DICT:
                swappable_indices.append((i, _NORM_SWAP_DICT[norm]))

    if not swappable_indices:
        return text, 0.0

    n_swap = int(round(len(swappable_indices) * min(1.0, max(0.0, swap_ratio))))
    if swap_ratio > 0 and n_swap == 0:
        n_swap = 1
    chosen = set(idx for idx, _ in rng.sample(swappable_indices, k=min(n_swap, len(swappable_indices))))
    lookup = dict(swappable_indices)

    new_tokens = [lookup[i] if i in chosen else tok for i, tok in enumerate(tokens)]
    actual_rate = len(chosen) / max(1, len(tokens))
    return " ".join(new_tokens), actual_rate


def run_robustness_study(
    sentiment_records: Sequence[Dict[str, Any]],
    model_predict_fns: Dict[str, Callable[[Sequence[str]], List[int]]],
    swap_ratios: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    seed: int = 42,
    figure_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Evaluate all provided sentiment models across controlled synthetic code-switching ratios."""
    results: Dict[str, Any] = {"swap_ratios": list(swap_ratios), "models": {}, "sample_perturbations": []}
    gold_ids = [int(r["label_id"]) for r in sentiment_records]
    base_texts = [r["text"] for r in sentiment_records]

    # Pre-generate deterministic perturbed corpora for every ratio so all models face identical inputs
    perturbed_by_ratio: Dict[float, List[str]] = {}
    actual_rates_by_ratio: Dict[float, float] = {}
    for ratio in swap_ratios:
        rng = random.Random(seed + int(ratio * 1000))
        texts_r: List[str] = []
        rates_r: List[float] = []
        for t in base_texts:
            pt, ar = synthesize_code_switched_text(t, ratio, rng)
            texts_r.append(pt)
            rates_r.append(ar)
        perturbed_by_ratio[ratio] = texts_r
        actual_rates_by_ratio[ratio] = round(float(np.mean(rates_r)), 4)

    # Save concrete perturbation examples for the report
    for idx in range(min(3, len(base_texts))):
        results["sample_perturbations"].append(
            {
                "original": base_texts[idx],
                "ratio_0.4": perturbed_by_ratio.get(0.4, base_texts)[idx],
                "ratio_1.0": perturbed_by_ratio.get(1.0, base_texts)[idx],
            }
        )
    results["mean_actual_token_swap_rate"] = {str(r): actual_rates_by_ratio[r] for r in swap_ratios}

    for model_name, pred_fn in model_predict_fns.items():
        base_preds = pred_fn(perturbed_by_ratio[swap_ratios[0]])
        curve: List[Dict[str, Any]] = []
        for ratio in swap_ratios:
            preds = base_preds if ratio == swap_ratios[0] else pred_fn(perturbed_by_ratio[ratio])
            m = compute_sentiment_metrics(gold_ids, preds)
            flip_rate = float(np.mean([p != bp for p, bp in zip(preds, base_preds)]))
            curve.append(
                {
                    "swap_ratio": ratio,
                    "actual_token_swap_rate": actual_rates_by_ratio[ratio],
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "prediction_flip_rate": round(flip_rate, 4),
                }
            )
        delta_f1 = round(curve[-1]["macro_f1"] - curve[0]["macro_f1"], 4)
        results["models"][model_name] = {
            "curve": curve,
            "f1_drop_0_to_1": delta_f1,
        }

    if figure_path is not None and results["models"]:
        _plot_robustness_curve(results, Path(figure_path))

    return results


def _plot_robustness_curve(results: Dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    for model_name, data in results["models"].items():
        ratios = [pt["swap_ratio"] for pt in data["curve"]]
        f1s = [pt["macro_f1"] for pt in data["curve"]]
        flips = [pt["prediction_flip_rate"] * 100 for pt in data["curve"]]
        axes[0].plot(ratios, f1s, marker="o", linewidth=2, label=model_name)
        axes[1].plot(ratios, flips, marker="s", linewidth=2, label=model_name)

    axes[0].set_title("Sentiment Macro-F1 vs. Code-Switching Ratio")
    axes[0].set_xlabel("Controlled Word-Swapping Ratio")
    axes[0].set_ylabel("Macro-F1")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Prediction Flip Rate vs. Code-Switching Ratio")
    axes[1].set_xlabel("Controlled Word-Swapping Ratio")
    axes[1].set_ylabel("Predictions Flipped (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
