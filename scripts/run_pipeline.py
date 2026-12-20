"""Unified End-to-End Pipeline Runner (Smoke Local M1 & Full Colab/Kaggle GPU).

Usage:
  # Fast local verification (Apple M1 / CPU): trains real checkpoints on subsampled data,
  # executes all 3 models, both ablations, all 3 research bonuses, plots, and syncs report:
  python3 scripts/run_pipeline.py --mode smoke --stage all

  # Full GPU run (Google Colab T4/L4/A100 or Kaggle P100): trains full datasets including
  # both UBC-NLP/MARBERTv2 and FacebookAI/xlm-roberta-large:
  python3 scripts/run_pipeline.py --mode full --stage all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import (
    LID_ID2LABEL,
    LID_LABELS,
    SENT_LABELS,
    load_lid_dataset,
    load_normalization_dataset,
    load_self_annotated_dataset,
    load_sentiment_dataset,
    load_zero_shot_hineng_lid,
)
from src.data.normalizer import FrancoDialectNormalizer
from src.evaluation.error_analysis import analyze_lid_errors, analyze_sentiment_errors
from src.evaluation.iaa import compute_iaa_report
from src.evaluation.metrics import compute_lid_metrics, compute_sentiment_metrics, plot_confusion_matrix
from src.evaluation.report_sync import sync_report
from src.evaluation.robustness import run_robustness_study
from src.evaluation.tokenizer_analysis import inspect_tokenizer_splitting
from src.evaluation.zero_shot import evaluate_zero_shot_transfer
from src.training.trainer_multitask import (
    load_multitask_model,
    predict_multitask_lid_records,
    predict_multitask_sentiment_texts,
    train_multitask_model,
)
from src.training.trainer_pretrained import (
    load_pretrained_lid,
    load_pretrained_sentiment,
    predict_pretrained_lid_records,
    predict_pretrained_sentiment_texts,
    train_pretrained_lid,
    train_pretrained_sentiment,
)
from src.training.trainer_scratch import (
    load_scratch_lid,
    load_scratch_normalizer,
    predict_scratch_lid_tokens,
    predict_scratch_normalizer_single,
    train_scratch_lid,
    train_scratch_normalizer,
    train_scratch_sentiment,
)
from src.utils.config import ensure_dirs, load_config
from src.utils.io import load_json, update_metrics_ledger
from src.utils.seed import get_device, get_hardware_summary, set_seed


def _save_eda_plots(lid_eda: Dict[str, Any], sent_eda: Dict[str, Any], figures_dir: Path) -> None:
    """Generate publication-quality EDA figures for notebooks and report."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=150)

    # 1. LID unified label distribution
    lid_lbls = list(lid_eda["unified_label_counts"].keys())
    lid_vals = [lid_eda["unified_label_counts"][k] for k in lid_lbls]
    axes[0].bar(lid_lbls, lid_vals, color=["#1f77b4", "#ff7f0e", "#7f7f7f"])
    axes[0].set_title("LID Token Label Distribution")
    axes[0].set_ylabel("Token Count")
    axes[0].grid(axis="y", alpha=0.3)

    # 2. LID script breakdown (Arabic script vs Arabizi vs English)
    raw_sc = lid_eda["raw_script_counts"]
    sc_keys = list(raw_sc.keys())
    sc_vals = [raw_sc[k] for k in sc_keys]
    axes[1].barh(sc_keys, sc_vals, color="#2ca02c")
    axes[1].set_title("LID Script & Source Taxonomy")
    axes[1].set_xlabel("Token Count")
    axes[1].grid(axis="x", alpha=0.3)

    # 3. Sentiment dialect distribution
    dial = sent_eda["train_dialect_counts"]
    d_keys = list(dial.keys())
    d_vals = [dial[k] for k in d_keys]
    axes[2].bar(d_keys, d_vals, color="#9467bd")
    axes[2].set_title("ArSarcasm-v2 Train Dialect Distribution")
    axes[2].set_ylabel("Tweet Count")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(figures_dir / "eda_distributions.png", bbox_inches="tight")
    plt.close(fig)


def run_pipeline(mode: str = "smoke", stage: str = "all") -> None:
    cfg = load_config(mode=mode)
    ensure_dirs(cfg)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = get_device(prefer_mps=True)

    run_cfg = cfg["run"]
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    fig_dir = Path(cfg["resolved_paths"]["figures_dir"])
    metrics_path = Path(cfg["resolved_paths"]["metrics_file"])
    data_cache = Path(cfg["resolved_paths"]["data_dir"]) / "cache"
    self_ann_dir = Path(cfg["resolved_paths"]["self_annotated_dir"])

    print(f"=== Cross-Lingual Code-Switching Pipeline | mode={mode} | stage={stage} | device={device} ===")
    update_metrics_ledger(metrics_path, "hardware", get_hardware_summary(), mode=mode)

    # Load datasets
    print("[Data] Loading verified public & self-annotated datasets...")
    lid_splits, lid_eda = load_lid_dataset(
        cache_dir=data_cache, seed=seed, max_samples=run_cfg["max_lid_samples"]
    )
    norm_splits, norm_eda = load_normalization_dataset(
        seed=seed, max_train_samples=run_cfg["max_norm_samples"]
    )
    sent_splits, sent_eda = load_sentiment_dataset(
        seed=seed, val_ratio=cfg["datasets"]["sentiment_primary"]["val_ratio"], max_samples=run_cfg["max_sent_samples"]
    )
    self_records = load_self_annotated_dataset(self_ann_dir / "sample_gold.jsonl")

    # ------------------------------------------------------------------
    # STAGE: EDA + Tokenizer Analysis
    # ------------------------------------------------------------------
    if stage in ("all", "eda"):
        print("[Stage: EDA] Generating EDA figures and tokenizer fertility analysis...")
        _save_eda_plots(lid_eda, sent_eda, fig_dir)
        update_metrics_ledger(
            metrics_path,
            "eda",
            {
                "lid": lid_eda,
                "normalization": norm_eda,
                "sentiment": sent_eda,
                "self_annotated_count": len(self_records),
            },
            mode=mode,
        )
        tok_list = [cfg["models"]["marbert"], cfg["models"]["xlmr_large"]]
        tok_report = inspect_tokenizer_splitting(
            tokenizer_names=tok_list,
            lid_records=lid_splits["test"],
            figure_path=fig_dir / "tokenizer_fertility.png",
        )
        update_metrics_ledger(metrics_path, "tokenizer_analysis", tok_report, mode=mode)
        print("[Stage: EDA] Done.")

    # ------------------------------------------------------------------
    # STAGE: Model 1 (From-Scratch PyTorch Transformer)
    # ------------------------------------------------------------------
    if stage in ("all", "model1"):
        print("[Stage: Model 1] Training Scratch Seq2Seq Normalizer (Model 1A)...")
        m1_norm = train_scratch_normalizer(
            train_records=norm_splits["train"],
            val_records=norm_splits["val"],
            test_records=norm_splits["test"],
            cfg_norm=run_cfg["scratch_norm"],
            checkpoint_path=ckpt_dir / "model1_scratch_norm.pt",
            figure_path=fig_dir / "loss_model1_norm.png",
            device=device,
            run_mode=mode,
        )

        print("[Stage: Model 1] Training Scratch Encoder LID — WITHOUT Char features (Model 1B)...")
        m1_lid, m1_lid_preds = train_scratch_lid(
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_lid.pt",
            figure_path=fig_dir / "loss_model1_lid.png",
            device=device,
            use_char_features=False,
            run_mode=mode,
        )

        print("[Stage: Model 1] Training Scratch Encoder LID — WITH Char-CNN (Ablation 2)...")
        m1_lid_cnn, _ = train_scratch_lid(
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_lid_char_cnn.pt",
            figure_path=fig_dir / "loss_model1_lid_char_cnn.png",
            device=device,
            use_char_features=True,
            char_encoder_type="cnn",
            run_mode=mode,
        )

        print("[Stage: Model 1] Training Scratch Encoder LID — WITH Char-BiLSTM (Ablation 2)...")
        m1_lid_bilstm, _ = train_scratch_lid(
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_lid_char_bilstm.pt",
            figure_path=fig_dir / "loss_model1_lid_char_bilstm.png",
            device=device,
            use_char_features=True,
            char_encoder_type="bilstm",
            run_mode=mode,
        )

        print("[Stage: Model 1] Training Scratch Encoder Sentiment Baseline (Model 1C)...")
        m1_sent, _ = train_scratch_sentiment(
            train_records=sent_splits["train"],
            val_records=sent_splits["val"],
            test_records=sent_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_sent.pt",
            figure_path=fig_dir / "loss_model1_sent.png",
            device=device,
            run_mode=mode,
        )

        update_metrics_ledger(
            metrics_path,
            "models",
            {
                "model1_scratch_norm": m1_norm,
                "model1_scratch_lid": m1_lid,
                "model1_scratch_lid_char": m1_lid_cnn,
                "model1_scratch_lid_char_bilstm": m1_lid_bilstm,
                "model1_scratch_sent": m1_sent,
            },
            mode=mode,
        )
        update_metrics_ledger(
            metrics_path,
            "ablation_char_features",
            {
                "Model 1 — Scratch Encoder LID": {
                    "without_char_macro_f1": m1_lid["lid_macro_f1"],
                    "with_char_cnn_macro_f1": m1_lid_cnn["lid_macro_f1"],
                    "with_char_bilstm_macro_f1": m1_lid_bilstm["lid_macro_f1"],
                }
            },
            mode=mode,
        )
        print(f"[Stage: Model 1] Done. LID F1={m1_lid['lid_macro_f1']} -> CharCNN={m1_lid_cnn['lid_macro_f1']} | Norm CER={m1_norm['norm_cer']}")

    # ------------------------------------------------------------------
    # STAGE: Model 2 (Fine-Tuned Multilingual Encoders — Separate)
    # ------------------------------------------------------------------
    if stage in ("all", "model2"):
        marbert = cfg["models"]["marbert"]
        print(f"[Stage: Model 2] Fine-tuning {marbert} for Token LID (no char)...")
        m2_m_lid, m2_m_lid_preds = train_pretrained_lid(
            backbone_name=marbert,
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_pre=run_cfg["pretrained"],
            checkpoint_path=ckpt_dir / "model2_marbert_lid.pt",
            figure_path=fig_dir / "loss_model2_marbert_lid.png",
            device=device,
            use_char_features=False,
            run_mode=mode,
        )

        print(f"[Stage: Model 2] Fine-tuning {marbert} for Token LID + Char-CNN (Ablation 2)...")
        m2_m_lid_char, m2_m_lid_char_preds = train_pretrained_lid(
            backbone_name=marbert,
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_pre=run_cfg["pretrained"],
            checkpoint_path=ckpt_dir / "model2_marbert_lid_char_cnn.pt",
            figure_path=fig_dir / "loss_model2_marbert_lid_char_cnn.png",
            device=device,
            use_char_features=True,
            char_encoder_type="cnn",
            run_mode=mode,
        )

        print(f"[Stage: Model 2] Fine-tuning {marbert} for Sentiment...")
        m2_m_sent, m2_m_sent_preds = train_pretrained_sentiment(
            backbone_name=marbert,
            train_records=sent_splits["train"],
            val_records=sent_splits["val"],
            test_records=sent_splits["test"],
            cfg_pre=run_cfg["pretrained"],
            checkpoint_path=ckpt_dir / "model2_marbert_sent.pt",
            figure_path=fig_dir / "loss_model2_marbert_sent.png",
            device=device,
            use_char_features=False,
            run_mode=mode,
        )

        model2_updates: Dict[str, Any] = {
            "model2_marbert_lid": m2_m_lid,
            "model2_marbert_lid_char": m2_m_lid_char,
            "model2_marbert_sent": m2_m_sent,
        }

        # Error analysis on MARBERTv2 (overwritten later if XLM-R or Model 3 beats it)
        best_lid_ea = analyze_lid_errors(m2_m_lid_preds)
        best_sent_ea = analyze_sentiment_errors(m2_m_sent_preds)
        plot_confusion_matrix(m2_m_lid["lid_confusion_matrix"], LID_LABELS, "Model 2 (MARBERTv2) — LID Confusion Matrix", fig_dir / "cm_model2_marbert_lid.png")
        plot_confusion_matrix(m2_m_sent["sentiment_confusion_matrix"], SENT_LABELS, "Model 2 (MARBERTv2) — Sentiment Confusion Matrix", fig_dir / "cm_model2_marbert_sent.png")

        # Optional XLM-RoBERTa-large (enabled on Colab/Kaggle GPU full mode!)
        if run_cfg.get("run_xlmr_large", False):
            xlmr = cfg["models"]["xlmr_large"]
            print(f"[Stage: Model 2] Fine-tuning {xlmr} for Token LID (GPU)...")
            m2_x_lid, m2_x_lid_preds = train_pretrained_lid(
                backbone_name=xlmr,
                train_records=lid_splits["train"],
                val_records=lid_splits["val"],
                test_records=lid_splits["test"],
                cfg_pre=run_cfg["pretrained"],
                checkpoint_path=ckpt_dir / "model2_xlmr_lid.pt",
                figure_path=fig_dir / "loss_model2_xlmr_lid.png",
                device=device,
                use_char_features=False,
                run_mode=mode,
            )
            print(f"[Stage: Model 2] Fine-tuning {xlmr} for Sentiment (GPU)...")
            m2_x_sent, m2_x_sent_preds = train_pretrained_sentiment(
                backbone_name=xlmr,
                train_records=sent_splits["train"],
                val_records=sent_splits["val"],
                test_records=sent_splits["test"],
                cfg_pre=run_cfg["pretrained"],
                checkpoint_path=ckpt_dir / "model2_xlmr_sent.pt",
                figure_path=fig_dir / "loss_model2_xlmr_sent.png",
                device=device,
                use_char_features=False,
                run_mode=mode,
            )
            model2_updates["model2_xlmr_lid"] = m2_x_lid
            model2_updates["model2_xlmr_sent"] = m2_x_sent
            if m2_x_lid["lid_macro_f1"] > m2_m_lid["lid_macro_f1"]:
                best_lid_ea = analyze_lid_errors(m2_x_lid_preds)
            if m2_x_sent["sentiment_macro_f1"] > m2_m_sent["sentiment_macro_f1"]:
                best_sent_ea = analyze_sentiment_errors(m2_x_sent_preds)

        update_metrics_ledger(metrics_path, "models", model2_updates, mode=mode)
        update_metrics_ledger(
            metrics_path,
            "ablation_char_features",
            {
                "Model 2 — MARBERTv2 LID": {
                    "without_char_macro_f1": m2_m_lid["lid_macro_f1"],
                    "with_char_cnn_macro_f1": m2_m_lid_char["lid_macro_f1"],
                    "with_char_bilstm_macro_f1": None,
                }
            },
            mode=mode,
        )
        update_metrics_ledger(
            metrics_path,
            "error_analysis",
            {"best_lid": best_lid_ea, "best_sentiment": best_sent_ea},
            mode=mode,
        )
        print(f"[Stage: Model 2] Done. MARBERT LID F1={m2_m_lid['lid_macro_f1']} | Sent F1={m2_m_sent['sentiment_macro_f1']}")

    # ------------------------------------------------------------------
    # STAGE: Model 3 (Joint Multitask Shared Encoder)
    # ------------------------------------------------------------------
    if stage in ("all", "model3"):
        marbert = cfg["models"]["marbert"]
        print(f"[Stage: Model 3] Training Joint Multitask ({marbert})...")
        m3_m, m3_lid_preds, m3_sent_preds = train_multitask_model(
            backbone_name=marbert,
            lid_splits=lid_splits,
            sent_splits=sent_splits,
            cfg_mt=run_cfg["multitask"],
            checkpoint_path=ckpt_dir / "model3_multitask_marbert.pt",
            figure_path=fig_dir / "loss_model3_multitask_marbert.png",
            device=device,
            use_char_features=False,
            run_mode=mode,
        )
        m3_updates: Dict[str, Any] = {"model3_multitask_marbert": m3_m}
        plot_confusion_matrix(m3_m["lid_confusion_matrix"], LID_LABELS, "Model 3 (Multitask MARBERTv2) — LID", fig_dir / "cm_model3_lid.png")
        plot_confusion_matrix(m3_m["sentiment_confusion_matrix"], SENT_LABELS, "Model 3 (Multitask MARBERTv2) — Sentiment", fig_dir / "cm_model3_sent.png")

        if run_cfg.get("run_xlmr_large", False):
            xlmr = cfg["models"]["xlmr_large"]
            print(f"[Stage: Model 3] Training Joint Multitask ({xlmr}) on GPU...")
            m3_x, _, _ = train_multitask_model(
                backbone_name=xlmr,
                lid_splits=lid_splits,
                sent_splits=sent_splits,
                cfg_mt=run_cfg["multitask"],
                checkpoint_path=ckpt_dir / "model3_multitask_xlmr.pt",
                figure_path=fig_dir / "loss_model3_multitask_xlmr.png",
                device=device,
                use_char_features=False,
                run_mode=mode,
            )
            m3_updates["model3_multitask_xlmr"] = m3_x

        update_metrics_ledger(metrics_path, "models", m3_updates, mode=mode)
        print(f"[Stage: Model 3] Done. Multitask MARBERT LID F1={m3_m['lid_macro_f1']} | Sent F1={m3_m['sentiment_macro_f1']}")

    # ------------------------------------------------------------------
    # STAGE: Ablation 1 (With vs. Without Franco Normalization)
    # ------------------------------------------------------------------
    if stage in ("all", "ablations"):
        print("[Stage: Ablation 1] Evaluating With vs. Without Franco Normalization...")
        neural_fn = None
        if (ckpt_dir / "model1_scratch_norm.pt").exists():
            norm_model, src_v, tgt_v = load_scratch_normalizer(ckpt_dir / "model1_scratch_norm.pt", device)
            neural_fn = lambda w: predict_scratch_normalizer_single(norm_model, src_v, tgt_v, w, device, max_len=32)

        normalizer = FrancoDialectNormalizer(neural_transliterator=neural_fn, normalize_english_in_arabic=False)
        ab1_results: Dict[str, Any] = {}

        # Normalize LID test split and Self-Annotated sample
        def _normalize_lid_records(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for r in recs:
                ntoks, _ = normalizer.normalize_tokens(r["tokens"])
                nr = dict(r)
                nr["tokens"] = ntoks
                nr["text"] = " ".join(ntoks)
                out.append(nr)
            return out

        lid_test_norm = _normalize_lid_records(lid_splits["test"])
        self_as_lid = [
            {
                "id": r["id"],
                "tokens": r["tokens"],
                "label_ids": r["lid_label_ids"],
                "raw_scripts": r["scripts"],
                "switch_type": r["switch_type"],
            }
            for r in self_records
        ]
        self_as_lid_norm = _normalize_lid_records(self_as_lid)

        def _eval_lid_pair(name: str, recs_raw, recs_norm, pred_fn) -> Dict[str, Any]:
            p_raw = pred_fn(recs_raw)
            p_norm = pred_fn(recs_norm)
            g_flat = [g for r in recs_raw for g in r["label_ids"]]
            pr_flat = [p for r, seq in zip(recs_raw, p_raw) for p in seq[: len(r["label_ids"])]]
            pn_flat = [p for r, seq in zip(recs_norm, p_norm) for p in seq[: len(r["label_ids"])]]
            m_raw = compute_lid_metrics(g_flat, pr_flat)
            m_norm = compute_lid_metrics(g_flat, pn_flat)

            # Franco-only token accuracy
            fr_g, fr_pr, fr_pn = [], [], []
            for r, sr, sn in zip(recs_raw, p_raw, p_norm):
                for g, pr, pn, sc in zip(r["label_ids"], sr, sn, r.get("raw_scripts", [])):
                    if sc == "arabizi":
                        fr_g.append(g)
                        fr_pr.append(pr)
                        fr_pn.append(pn)
            return {
                "raw_macro_f1": m_raw["macro_f1"],
                "norm_macro_f1": m_norm["macro_f1"],
                "raw_franco_acc": round(float(np.mean([a == b for a, b in zip(fr_g, fr_pr)])), 4) if fr_g else None,
                "norm_franco_acc": round(float(np.mean([a == b for a, b in zip(fr_g, fr_pn)])), 4) if fr_g else None,
            }

        if (ckpt_dir / "model2_marbert_lid.pt").exists():
            m2_lid_m, m2_tok, m2_cv = load_pretrained_lid(ckpt_dir / "model2_marbert_lid.pt", device)
            pfn = lambda recs: predict_pretrained_lid_records(m2_lid_m, m2_tok, recs, device, m2_cv, max_len=run_cfg["pretrained"]["max_len"])
            ab1_results["Model 2 (MARBERTv2 LID) — HaifaCLG Test"] = _eval_lid_pair("haifa", lid_splits["test"], lid_test_norm, pfn)
            ab1_results["Model 2 (MARBERTv2 LID) — Self-Annotated"] = _eval_lid_pair("self", self_as_lid, self_as_lid_norm, pfn)
            del m2_lid_m
            from src.training.trainer_pretrained import _clear_device_cache
            _clear_device_cache(device)

        if (ckpt_dir / "model2_xlmr_lid.pt").exists():
            m2x_lid_m, m2x_tok, m2x_cv = load_pretrained_lid(ckpt_dir / "model2_xlmr_lid.pt", device)
            pfn_x = lambda recs: predict_pretrained_lid_records(m2x_lid_m, m2x_tok, recs, device, m2x_cv, max_len=run_cfg["pretrained"]["max_len"])
            ab1_results["Model 2 (XLM-R-large LID) — HaifaCLG Test"] = _eval_lid_pair("haifa_x", lid_splits["test"], lid_test_norm, pfn_x)
            ab1_results["Model 2 (XLM-R-large LID) — Self-Annotated"] = _eval_lid_pair("self_x", self_as_lid, self_as_lid_norm, pfn_x)
            del m2x_lid_m
            from src.training.trainer_pretrained import _clear_device_cache
            _clear_device_cache(device)

        if (ckpt_dir / "model2_marbert_sent.pt").exists():
            m2_sent_m, m2_stok, m2_scv = load_pretrained_sentiment(ckpt_dir / "model2_marbert_sent.pt", device)
            raw_texts = [r["text"] for r in self_records]
            norm_texts = [normalizer.normalize_text(r["text"])["normalized_text"] for r in self_records]
            g_sent = [r["sentiment_id"] for r in self_records]
            pr_sent, _ = predict_pretrained_sentiment_texts(m2_sent_m, m2_stok, raw_texts, device, m2_scv, max_len=run_cfg["pretrained"]["max_len"])
            pn_sent, _ = predict_pretrained_sentiment_texts(m2_sent_m, m2_stok, norm_texts, device, m2_scv, max_len=run_cfg["pretrained"]["max_len"])
            ab1_results["Model 2 (MARBERTv2 Sentiment) — Self-Annotated"] = {
                "raw_macro_f1": compute_sentiment_metrics(g_sent, pr_sent)["macro_f1"],
                "norm_macro_f1": compute_sentiment_metrics(g_sent, pn_sent)["macro_f1"],
                "raw_franco_acc": None,
                "norm_franco_acc": None,
            }
            del m2_sent_m
            from src.training.trainer_pretrained import _clear_device_cache
            _clear_device_cache(device)

        for mt_file, mt_label in [
            ("model3_multitask_marbert.pt", "Model 3 (Multitask MARBERTv2"),
            ("model3_multitask_xlmr.pt", "Model 3 (Multitask XLM-R-large"),
        ]:
            if (ckpt_dir / mt_file).exists():
                m3_m, m3_tok, m3_cv = load_multitask_model(ckpt_dir / mt_file, device)
                pfn3 = lambda recs: predict_multitask_lid_records(m3_m, m3_tok, recs, device, m3_cv, max_len=run_cfg["multitask"]["max_len"])
                ab1_results[f"{mt_label} LID) — Self-Annotated"] = _eval_lid_pair("m3_self", self_as_lid, self_as_lid_norm, pfn3)

                raw_texts = [r["text"] for r in self_records]
                norm_texts = [normalizer.normalize_text(r["text"])["normalized_text"] for r in self_records]
                g_sent = [r["sentiment_id"] for r in self_records]
                pr_s3, _ = predict_multitask_sentiment_texts(m3_m, m3_tok, raw_texts, device, m3_cv, max_len=run_cfg["multitask"]["max_len"])
                pn_s3, _ = predict_multitask_sentiment_texts(m3_m, m3_tok, norm_texts, device, m3_cv, max_len=run_cfg["multitask"]["max_len"])
                ab1_results[f"{mt_label} Sentiment) — Self-Annotated"] = {
                    "raw_macro_f1": compute_sentiment_metrics(g_sent, pr_s3)["macro_f1"],
                    "norm_macro_f1": compute_sentiment_metrics(g_sent, pn_s3)["macro_f1"],
                    "raw_franco_acc": None,
                    "norm_franco_acc": None,
                }
                del m3_m
                from src.training.trainer_pretrained import _clear_device_cache
                _clear_device_cache(device)

        update_metrics_ledger(metrics_path, "ablation_normalization", ab1_results, mode=mode)
        print("[Stage: Ablation 1] Done.")

    # ------------------------------------------------------------------
    # STAGE: Research Bonuses (5.3a Zero-Shot, 5.3b Robustness, 5.3c IAA)
    # ------------------------------------------------------------------
    if stage in ("all", "bonuses"):
        print("[Stage: Bonuses] Running 5.3a Zero-Shot, 5.3b Robustness, and 5.3c IAA...")
        from src.training.trainer_pretrained import _clear_device_cache

        # 5.3a Zero-Shot Transfer on LinCE Hindi-English LID
        hineng_recs, hineng_eda = load_zero_shot_hineng_lid(max_samples=run_cfg["max_zero_shot_samples"], seed=seed)
        zs_results: Dict[str, Any] = {}

        if (ckpt_dir / "model1_scratch_lid.pt").exists():
            m1_m, m1_wv, m1_cv = load_scratch_lid(ckpt_dir / "model1_scratch_lid.pt", device)
            zs_results["Model 1 (Scratch Encoder LID)"] = evaluate_zero_shot_transfer(
                hineng_recs,
                lambda recs: [predict_scratch_lid_tokens(m1_m, m1_wv, m1_cv, r["tokens"], device)[0] for r in recs],
                "Model 1 (Scratch Encoder LID)",
            )
            del m1_m
            _clear_device_cache(device)
        if (ckpt_dir / "model2_marbert_lid.pt").exists():
            m2_m, m2_tok, m2_cv = load_pretrained_lid(ckpt_dir / "model2_marbert_lid.pt", device)
            zs_results["Model 2 (MARBERTv2 LID)"] = evaluate_zero_shot_transfer(
                hineng_recs,
                lambda recs: predict_pretrained_lid_records(m2_m, m2_tok, recs, device, m2_cv, max_len=run_cfg["pretrained"]["max_len"]),
                "Model 2 (MARBERTv2 LID)",
            )
            del m2_m
            _clear_device_cache(device)
        if (ckpt_dir / "model2_xlmr_lid.pt").exists():
            m2x_m, m2x_tok, m2x_cv = load_pretrained_lid(ckpt_dir / "model2_xlmr_lid.pt", device)
            zs_results["Model 2 (XLM-R-large LID)"] = evaluate_zero_shot_transfer(
                hineng_recs,
                lambda recs: predict_pretrained_lid_records(m2x_m, m2x_tok, recs, device, m2x_cv, max_len=run_cfg["pretrained"]["max_len"]),
                "Model 2 (XLM-R-large LID)",
            )
            del m2x_m
            _clear_device_cache(device)
        if (ckpt_dir / "model3_multitask_marbert.pt").exists():
            m3_m, m3_tok, m3_cv = load_multitask_model(ckpt_dir / "model3_multitask_marbert.pt", device)
            zs_results["Model 3 (Multitask MARBERTv2)"] = evaluate_zero_shot_transfer(
                hineng_recs,
                lambda recs: predict_multitask_lid_records(m3_m, m3_tok, recs, device, m3_cv, max_len=run_cfg["multitask"]["max_len"]),
                "Model 3 (Multitask MARBERTv2)",
            )
            del m3_m
            _clear_device_cache(device)
        if (ckpt_dir / "model3_multitask_xlmr.pt").exists():
            m3x_m, m3x_tok, m3x_cv = load_multitask_model(ckpt_dir / "model3_multitask_xlmr.pt", device)
            zs_results["Model 3 (Multitask XLM-R-large)"] = evaluate_zero_shot_transfer(
                hineng_recs,
                lambda recs: predict_multitask_lid_records(m3x_m, m3x_tok, recs, device, m3x_cv, max_len=run_cfg["multitask"]["max_len"]),
                "Model 3 (Multitask XLM-R-large)",
            )
            del m3x_m
            _clear_device_cache(device)

        # 5.3b Controlled Synthetic Code-Switching Robustness Study (single-model lazy loading to prevent MPS/GPU OOM)
        active_holder: Dict[str, Any] = {"name": None, "bundle": None}

        def _make_lazy_sent_fn(name: str, loader_fn, ckpt_path: Path, is_mt: bool, max_l: int):
            def _predict(txts):
                if active_holder["name"] != name:
                    if active_holder["bundle"] is not None:
                        active_holder["bundle"] = None
                        _clear_device_cache(device)
                    active_holder["bundle"] = loader_fn(ckpt_path, device)
                    active_holder["name"] = name
                m, t, c = active_holder["bundle"]
                if is_mt:
                    return predict_multitask_sentiment_texts(m, t, txts, device, c, max_len=max_l)[0]
                return predict_pretrained_sentiment_texts(m, t, txts, device, c, max_len=max_l)[0]
            return _predict

        rob_pred_fns = {}
        if (ckpt_dir / "model2_marbert_sent.pt").exists():
            rob_pred_fns["Model 2 (MARBERTv2 Sentiment)"] = _make_lazy_sent_fn(
                "m2_m", load_pretrained_sentiment, ckpt_dir / "model2_marbert_sent.pt", False, run_cfg["pretrained"]["max_len"]
            )
        if (ckpt_dir / "model2_xlmr_sent.pt").exists():
            rob_pred_fns["Model 2 (XLM-R-large Sentiment)"] = _make_lazy_sent_fn(
                "m2_x", load_pretrained_sentiment, ckpt_dir / "model2_xlmr_sent.pt", False, run_cfg["pretrained"]["max_len"]
            )
        if (ckpt_dir / "model3_multitask_marbert.pt").exists():
            rob_pred_fns["Model 3 (Multitask MARBERTv2)"] = _make_lazy_sent_fn(
                "m3_m", load_multitask_model, ckpt_dir / "model3_multitask_marbert.pt", True, run_cfg["multitask"]["max_len"]
            )
        if (ckpt_dir / "model3_multitask_xlmr.pt").exists():
            rob_pred_fns["Model 3 (Multitask XLM-R-large)"] = _make_lazy_sent_fn(
                "m3_x", load_multitask_model, ckpt_dir / "model3_multitask_xlmr.pt", True, run_cfg["multitask"]["max_len"]
            )

        rob_subset = sent_splits["test"][: min(len(sent_splits["test"]), 120 if mode == "smoke" else 600)]
        rob_results = run_robustness_study(
            sentiment_records=rob_subset,
            model_predict_fns=rob_pred_fns,
            swap_ratios=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            seed=seed,
            figure_path=fig_dir / "robustness_degradation.png",
        )
        active_holder["bundle"] = None
        _clear_device_cache(device)

        # 5.3c Self-Annotated Dataset IAA (auto-discovers 2 or 5+ annotator_*.jsonl files!)
        iaa_results = compute_iaa_report(self_annotated_dir=self_ann_dir)

        update_metrics_ledger(
            metrics_path,
            "bonuses",
            {
                "zero_shot_hineng_eda": hineng_eda,
                "zero_shot_hineng": zs_results,
                "robustness": rob_results,
                "iaa": iaa_results,
            },
            mode=mode,
        )
        print("[Stage: Bonuses] Done.")

    # ------------------------------------------------------------------
    # STAGE: Sync Report Tables from Metrics Ledger
    # ------------------------------------------------------------------
    if stage in ("all", "report"):
        report_file = Path(cfg["resolved_paths"]["docs_dir"]) / "report.md"
        if report_file.exists():
            sync_report(metrics_path, report_file)
            print(f"[Stage: Report Sync] Synced exact code metrics into {report_file}")
        else:
            print(f"[Stage: Report Sync] Note: {report_file} not created yet; skipped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cross-Lingual Code-Switching NLP Pipeline")
    parser.add_argument("--mode", choices=["smoke", "full", "a100"], default="smoke", help="smoke (local M1), full (T4/P100 fp16), or a100 (A100 40GB/80GB bf16)")
    parser.add_argument(
        "--stage",
        choices=["all", "eda", "model1", "model2", "model3", "ablations", "bonuses", "report"],
        default="all",
    )
    args = parser.parse_args()
    run_pipeline(mode=args.mode, stage=args.stage)


if __name__ == "__main__":
    main()
