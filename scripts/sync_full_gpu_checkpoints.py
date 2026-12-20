"""Evaluate all Full-GPU Checkpoints on Full Test Splits & Rebuild Full Figures/Metrics.

1. Upgrades any remaining smoke checkpoints (`model1_scratch_lid_char_bilstm.pt`,
   `model1_scratch_sent.pt`, `model2_marbert_lid_char_cnn.pt`) to genuine `full`-dataset checkpoints.
2. Evaluates all 11 checkpoints in `checkpoints/` on the exact `--mode full` test splits.
3. Regenerates every `loss_*.png` curve directly from each checkpoint's real saved `history`
   and every `cm_*.png` confusion matrix from full test predictions.
4. Writes a clean `run_mode = "full"` ledger to `outputs/metrics/results.json`.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import (
    PretrainedLIDDataset,
    PretrainedSentimentDataset,
    ScratchLIDDataset,
    collate_pretrained_lid,
    collate_pretrained_sentiment,
    collate_scratch_lid,
)
from src.data.loaders import (
    LID_LABELS,
    SENT_LABELS,
    load_lid_dataset,
    load_normalization_dataset,
    load_self_annotated_dataset,
    load_sentiment_dataset,
)
from src.evaluation.error_analysis import analyze_lid_errors, analyze_sentiment_errors
from src.evaluation.metrics import (
    compute_normalization_metrics,
    plot_confusion_matrix,
    plot_loss_curves,
)
from src.evaluation.tokenizer_analysis import inspect_tokenizer_splitting
from src.training.trainer_multitask import (
    eval_multitask_lid_loader,
    eval_multitask_sentiment_loader,
    load_multitask_model,
)
from src.training.trainer_pretrained import (
    _clear_device_cache,
    eval_pretrained_lid_loader,
    eval_pretrained_sentiment_loader,
    load_pretrained_lid,
    load_pretrained_sentiment,
    train_pretrained_lid,
)
from src.training.trainer_scratch import (
    _count_params_millions,
    _eval_scratch_lid_loader,
    _eval_scratch_sent,
    load_scratch_lid,
    load_scratch_normalizer,
    load_scratch_sentiment,
    predict_scratch_normalizer_single,
    train_scratch_lid,
    train_scratch_sentiment,
)
from src.utils.config import ensure_dirs, load_config
from src.utils.io import save_json, update_metrics_ledger
from src.utils.seed import get_device, get_hardware_summary, set_seed
from scripts.run_pipeline import _save_eda_plots


def _ckpt_mode(path: Path) -> str:
    if not path.exists():
        return "missing"
    p = torch.load(path, map_location="cpu", weights_only=False)
    m = str(p.get("run_mode", "unknown"))
    del p
    return m


def main() -> None:
    cfg = load_config(mode="full")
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

    print(f"=== Full-GPU Checkpoint Evaluation & Ledger Rebuild | device={device} ===")
    lid_splits, lid_eda = load_lid_dataset(cache_dir=data_cache, seed=seed, max_samples=None)
    norm_splits, norm_eda = load_normalization_dataset(seed=seed, max_train_samples=run_cfg["max_norm_samples"])
    sent_splits, sent_eda = load_sentiment_dataset(
        seed=seed, val_ratio=cfg["datasets"]["sentiment_primary"]["val_ratio"], max_samples=None
    )
    self_records = load_self_annotated_dataset(self_ann_dir / "sample_gold.jsonl")

    # Reset ledger cleanly so zero stale smoke entries remain
    save_json({}, metrics_path)
    hw = get_hardware_summary()
    hw["training_checkpoint_origin"] = "Colab CUDA GPU (full) + local MPS full evaluation"
    update_metrics_ledger(metrics_path, "hardware", hw, mode="full")

    # 1. Full EDA + Tokenizer Analysis
    print("[1/4] Generating full-dataset EDA figures & tokenizer fertility analysis...")
    _save_eda_plots(lid_eda, sent_eda, fig_dir)
    update_metrics_ledger(
        metrics_path,
        "eda",
        {
            "lid": lid_eda,
            "normalization": norm_eda,
            "sentiment": sent_eda,
            "self_annotated_count": len(self_records),
            "self_annotated_tokens": sum(len(r["tokens"]) for r in self_records),
        },
        mode="full",
    )
    tok_report = inspect_tokenizer_splitting(
        tokenizer_names=[cfg["models"]["marbert"], cfg["models"]["xlmr_large"]],
        lid_records=lid_splits["test"],
        figure_path=fig_dir / "tokenizer_fertility.png",
    )
    update_metrics_ledger(metrics_path, "tokenizer_analysis", tok_report, mode="full")

    # 2. Upgrade any remaining smoke checkpoints to genuine full-dataset checkpoints
    if _ckpt_mode(ckpt_dir / "model1_scratch_lid_char_bilstm.pt") != "full":
        print("[2/4] Training full-dataset Model 1B + Char-BiLSTM...")
        train_scratch_lid(
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_lid_char_bilstm.pt",
            figure_path=fig_dir / "loss_model1_lid_char_bilstm.png",
            device=device,
            use_char_features=True,
            char_encoder_type="bilstm",
            run_mode="full",
        )
        _clear_device_cache(device)

    if _ckpt_mode(ckpt_dir / "model1_scratch_sent.pt") != "full":
        print("[2/4] Training full-dataset Model 1C Scratch Sentiment...")
        train_scratch_sentiment(
            train_records=sent_splits["train"],
            val_records=sent_splits["val"],
            test_records=sent_splits["test"],
            cfg_lid=run_cfg["scratch_lid"],
            checkpoint_path=ckpt_dir / "model1_scratch_sent.pt",
            figure_path=fig_dir / "loss_model1_sent.png",
            device=device,
            run_mode="full",
        )
        _clear_device_cache(device)

    if _ckpt_mode(ckpt_dir / "model2_marbert_lid_char_cnn.pt") != "full":
        print("[2/4] Training full-dataset Model 2A MARBERTv2 + Char-CNN (replacing truncated download)...")
        mps_safe_pre = dict(run_cfg["pretrained"])
        if device.type == "mps":
            mps_safe_pre["marbert_batch_size"] = 8
            mps_safe_pre["marbert_grad_accum"] = 4
            mps_safe_pre["epochs"] = 4
            mps_safe_pre["freeze_embeddings"] = True
            mps_safe_pre["freeze_bottom_layers"] = 6
        train_pretrained_lid(
            backbone_name=cfg["models"]["marbert"],
            train_records=lid_splits["train"],
            val_records=lid_splits["val"],
            test_records=lid_splits["test"],
            cfg_pre=mps_safe_pre,
            checkpoint_path=ckpt_dir / "model2_marbert_lid_char_cnn.pt",
            figure_path=fig_dir / "loss_model2_marbert_lid_char_cnn.png",
            device=device,
            use_char_features=True,
            char_encoder_type="cnn",
            run_mode="full",
        )
        _clear_device_cache(device)

    # 3. Evaluate every full checkpoint on full test sets & regenerate authentic loss/CM plots
    print("[3/4] Evaluating all full checkpoints on full test splits & regenerating figures...")
    models_ledger: Dict[str, Any] = {}

    # --- Model 1A: Scratch Seq2Seq Normalizer ---
    p_norm = ckpt_dir / "model1_scratch_norm.pt"
    pay = torch.load(p_norm, map_location="cpu", weights_only=False)
    hist = pay["history"]
    best_vl = float(pay["best_val_loss"])
    del pay
    plot_loss_curves(hist, "Model 1A — Scratch Seq2Seq Normalizer", fig_dir / "loss_model1_norm.png")
    m_norm, sv, tv = load_scratch_normalizer(p_norm, device)
    eval_sub = list(norm_splits["test"])
    preds = [predict_scratch_normalizer_single(m_norm, sv, tv, r["source"], device, max_len=run_cfg["scratch_norm"]["max_tgt_len"]) for r in eval_sub]
    nm = compute_normalization_metrics(preds, [r["target"] for r in eval_sub])
    models_ledger["model1_scratch_norm"] = {
        "backbone": "From-Scratch Transformer Enc-Dec",
        "params_millions": _count_params_millions(m_norm),
        "epochs_ran": len(hist["train_loss"]),
        "best_val_loss": round(best_vl, 4),
        "norm_cer": nm["cer"],
        "norm_wer": nm["wer"],
        "norm_exact_match": nm["exact_match"],
        "norm_char_f1": nm["char_f1"],
        "history": hist,
        "checkpoint": str(p_norm),
        "figure": str(fig_dir / "loss_model1_norm.png"),
        "sample_predictions": [{"source": r["source"], "reference": r["target"], "prediction": p} for r, p in zip(eval_sub[:8], preds[:8])],
    }
    del m_norm
    _clear_device_cache(device)

    # --- Model 1B variants: Scratch LID, +CharCNN, +CharBiLSTM ---
    for key, fname, fig_name, title in [
        ("model1_scratch_lid", "model1_scratch_lid.pt", "loss_model1_lid.png", "Model 1B — Scratch Encoder LID"),
        ("model1_scratch_lid_char", "model1_scratch_lid_char_cnn.pt", "loss_model1_lid_char_cnn.png", "Model 1B — Scratch Encoder LID + Char-CNN"),
        ("model1_scratch_lid_char_bilstm", "model1_scratch_lid_char_bilstm.pt", "loss_model1_lid_char_bilstm.png", "Model 1B — Scratch Encoder LID + Char-BILSTM"),
    ]:
        cp = ckpt_dir / fname
        pay = torch.load(cp, map_location="cpu", weights_only=False)
        hist = pay["history"]
        best_f1 = float(pay["best_val_macro_f1"])
        del pay
        plot_loss_curves(hist, title, fig_dir / fig_name, metric_key="val_macro_f1", metric_label="Val Token Macro-F1")
        m_lid, wv, cv = load_scratch_lid(cp, device)
        ds = ScratchLIDDataset(lid_splits["test"], wv, cv, max_len=run_cfg["scratch_lid"]["max_len"])
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=partial(collate_scratch_lid, pad_id=wv.pad_id, char_pad_id=cv.pad_id))
        _, tm, _ = _eval_scratch_lid_loader(m_lid, loader, device, m_lid.use_char_features)
        suffix = f" + Char-{str(m_lid.config.get('char_encoder_type', '')).upper()}" if m_lid.use_char_features else ""
        models_ledger[key] = {
            "backbone": f"From-Scratch Encoder{suffix}",
            "use_char_features": m_lid.use_char_features,
            "char_encoder_type": m_lid.config.get("char_encoder_type") if m_lid.use_char_features else None,
            "params_millions": _count_params_millions(m_lid),
            "epochs_ran": len(hist["train_loss"]),
            "best_val_macro_f1": round(best_f1, 4),
            "lid_macro_f1": tm["macro_f1"],
            "lid_weighted_f1": tm["weighted_f1"],
            "lid_accuracy": tm["accuracy"],
            "lid_per_class": tm["per_class"],
            "lid_confusion_matrix": tm["confusion_matrix"],
            "history": hist,
            "checkpoint": str(cp),
            "figure": str(fig_dir / fig_name),
        }
        del m_lid
        _clear_device_cache(device)

    # --- Model 1C: Scratch Sentiment ---
    cp_s1 = ckpt_dir / "model1_scratch_sent.pt"
    pay = torch.load(cp_s1, map_location="cpu", weights_only=False)
    hist = pay["history"]
    best_f1 = float(pay["best_val_macro_f1"])
    del pay
    plot_loss_curves(hist, "Model 1C — Scratch Encoder Sentiment", fig_dir / "loss_model1_sent.png", metric_key="val_macro_f1", metric_label="Val Macro-F1")
    m_s1, wv_s1 = load_scratch_sentiment(cp_s1, device)
    _, tm_s1, _ = _eval_scratch_sent(m_s1, sent_splits["test"], wv_s1, run_cfg["scratch_lid"]["max_len"], 64, device)
    models_ledger["model1_scratch_sent"] = {
        "backbone": "From-Scratch Encoder (Sentiment)",
        "params_millions": _count_params_millions(m_s1),
        "epochs_ran": len(hist["train_loss"]),
        "best_val_macro_f1": round(best_f1, 4),
        "sentiment_macro_f1": tm_s1["macro_f1"],
        "sentiment_accuracy": tm_s1["accuracy"],
        "sentiment_per_class": tm_s1["per_class"],
        "history": hist,
        "checkpoint": str(cp_s1),
        "figure": str(fig_dir / "loss_model1_sent.png"),
    }
    del m_s1
    _clear_device_cache(device)

    best_lid_f1_overall = -1.0
    best_lid_ea: Dict[str, Any] = {}
    best_sent_f1_overall = -1.0
    best_sent_ea: Dict[str, Any] = {}

    # --- Model 2A LID Checkpoints (MARBERTv2, MARBERTv2+CharCNN, XLM-R-large) ---
    for key, fname, fig_name, cm_name, title in [
        ("model2_marbert_lid", "model2_marbert_lid.pt", "loss_model2_marbert_lid.png", "cm_model2_marbert_lid.png", "Model 2A — MARBERTv2 LID"),
        ("model2_marbert_lid_char", "model2_marbert_lid_char_cnn.pt", "loss_model2_marbert_lid_char_cnn.png", "cm_model2_marbert_lid_char.png", "Model 2A — MARBERTv2 LID + Char-CNN"),
        ("model2_xlmr_lid", "model2_xlmr_lid.pt", "loss_model2_xlmr_lid.png", "cm_model2_xlmr_lid.png", "Model 2A — xlm-roberta-large LID"),
    ]:
        cp = ckpt_dir / fname
        if not cp.exists():
            continue
        print(f"  -> Evaluating {fname}...")
        pay = torch.load(cp, map_location="cpu", weights_only=False)
        hist = pay["history"]
        best_f1 = float(pay["best_val_macro_f1"])
        del pay
        plot_loss_curves(hist, title, fig_dir / fig_name, metric_key="val_macro_f1", metric_label="Val Token Macro-F1")
        m, tok, cv = load_pretrained_lid(cp, device)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        c_pad = cv.pad_id if cv is not None else 0
        ds = PretrainedLIDDataset(lid_splits["test"], tok, char_vocab=cv, max_len=run_cfg["pretrained"]["max_len"])
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad))
        _, tm, spreds = eval_pretrained_lid_loader(m, loader, device, m.use_char_features)
        plot_confusion_matrix(tm["confusion_matrix"], LID_LABELS, f"{title} — Confusion Matrix", fig_dir / cm_name)

        if tm["macro_f1"] > best_lid_f1_overall:
            best_lid_f1_overall = tm["macro_f1"]
            best_lid_ea = analyze_lid_errors(spreds)
            best_lid_ea["model_key"] = key

        models_ledger[key] = {
            "backbone": m.backbone_name,
            "use_char_features": m.use_char_features,
            "char_encoder_type": m.config.get("char_encoder_type") if m.use_char_features else None,
            "params_millions": round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
            "epochs_ran": len(hist["train_loss"]),
            "best_val_macro_f1": round(best_f1, 4),
            "lid_macro_f1": tm["macro_f1"],
            "lid_weighted_f1": tm["weighted_f1"],
            "lid_accuracy": tm["accuracy"],
            "lid_per_class": tm["per_class"],
            "lid_confusion_matrix": tm["confusion_matrix"],
            "history": hist,
            "checkpoint": str(cp),
            "figure": str(fig_dir / fig_name),
        }
        del m
        _clear_device_cache(device)

    # --- Model 2B Sentiment Checkpoints (MARBERTv2, optional XLM-R-large) ---
    for key, fname, fig_name, cm_name, title in [
        ("model2_marbert_sent", "model2_marbert_sent.pt", "loss_model2_marbert_sent.png", "cm_model2_marbert_sent.png", "Model 2B — MARBERTv2 Sentiment"),
        ("model2_xlmr_sent", "model2_xlmr_sent.pt", "loss_model2_xlmr_sent.png", "cm_model2_xlmr_sent.png", "Model 2B — xlm-roberta-large Sentiment"),
    ]:
        cp = ckpt_dir / fname
        if not cp.exists():
            continue
        print(f"  -> Evaluating {fname}...")
        pay = torch.load(cp, map_location="cpu", weights_only=False)
        hist = pay["history"]
        best_f1 = float(pay["best_val_macro_f1"])
        del pay
        plot_loss_curves(hist, title, fig_dir / fig_name, metric_key="val_macro_f1", metric_label="Val Macro-F1")
        m, tok, cv = load_pretrained_sentiment(cp, device)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        c_pad = cv.pad_id if cv is not None else 0
        ds = PretrainedSentimentDataset(sent_splits["test"], tok, char_vocab=cv, max_len=run_cfg["pretrained"]["max_len"])
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad))
        _, tm, dpreds = eval_pretrained_sentiment_loader(m, loader, device, m.use_char_features)
        for det, rec in zip(dpreds, sent_splits["test"]):
            det["sarcasm"] = rec.get("sarcasm")
            det["has_franco"] = rec.get("has_franco", False)
        plot_confusion_matrix(tm["confusion_matrix"], SENT_LABELS, f"{title} — Confusion Matrix", fig_dir / cm_name)

        if tm["macro_f1"] > best_sent_f1_overall:
            best_sent_f1_overall = tm["macro_f1"]
            best_sent_ea = analyze_sentiment_errors(dpreds)
            best_sent_ea["model_key"] = key

        models_ledger[key] = {
            "backbone": m.backbone_name,
            "use_char_features": m.use_char_features,
            "params_millions": round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
            "epochs_ran": len(hist["train_loss"]),
            "best_val_macro_f1": round(best_f1, 4),
            "sentiment_macro_f1": tm["macro_f1"],
            "sentiment_weighted_f1": tm["weighted_f1"],
            "sentiment_accuracy": tm["accuracy"],
            "sentiment_per_class": tm["per_class"],
            "sentiment_confusion_matrix": tm["confusion_matrix"],
            "history": hist,
            "checkpoint": str(cp),
            "figure": str(fig_dir / fig_name),
        }
        del m
        _clear_device_cache(device)

    # --- Model 3 Joint Multitask Checkpoints (MARBERTv2 & XLM-R-large) ---
    for key, fname, fig_name, cm_lid_name, cm_sent_name, title in [
        ("model3_multitask_marbert", "model3_multitask_marbert.pt", "loss_model3_multitask_marbert.png", "cm_model3_lid.png", "cm_model3_sent.png", "Model 3 — Joint Multitask (MARBERTv2)"),
        ("model3_multitask_xlmr", "model3_multitask_xlmr.pt", "loss_model3_multitask_xlmr.png", "cm_model3_xlmr_lid.png", "cm_model3_xlmr_sent.png", "Model 3 — Joint Multitask (xlm-roberta-large)"),
    ]:
        cp = ckpt_dir / fname
        if not cp.exists():
            continue
        print(f"  -> Evaluating {fname}...")
        pay = torch.load(cp, map_location="cpu", weights_only=False)
        hist = pay["history"]
        best_comb = float(pay["best_val_combined_f1"])
        del pay
        plot_loss_curves(hist, title, fig_dir / fig_name, metric_key="val_combined_f1", metric_label="Val Combined Macro-F1")
        m, tok, cv = load_multitask_model(cp, device)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        c_pad = cv.pad_id if cv is not None else 0

        lid_ds = PretrainedLIDDataset(lid_splits["test"], tok, char_vocab=cv, max_len=run_cfg["multitask"]["max_len"])
        lid_loader = DataLoader(lid_ds, batch_size=32, shuffle=False, collate_fn=partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad))
        _, tm_lid, spreds = eval_multitask_lid_loader(m, lid_loader, device, m.use_char_features)

        sent_ds = PretrainedSentimentDataset(sent_splits["test"], tok, char_vocab=cv, max_len=run_cfg["multitask"]["max_len"])
        sent_loader = DataLoader(sent_ds, batch_size=32, shuffle=False, collate_fn=partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad))
        _, tm_sent, dpreds = eval_multitask_sentiment_loader(m, sent_loader, device, m.use_char_features)
        for det, rec in zip(dpreds, sent_splits["test"]):
            det["sarcasm"] = rec.get("sarcasm")
            det["has_franco"] = rec.get("has_franco", False)

        plot_confusion_matrix(tm_lid["confusion_matrix"], LID_LABELS, f"{title} — LID Confusion Matrix", fig_dir / cm_lid_name)
        plot_confusion_matrix(tm_sent["confusion_matrix"], SENT_LABELS, f"{title} — Sentiment Confusion Matrix", fig_dir / cm_sent_name)

        if tm_lid["macro_f1"] > best_lid_f1_overall:
            best_lid_f1_overall = tm_lid["macro_f1"]
            best_lid_ea = analyze_lid_errors(spreds)
            best_lid_ea["model_key"] = key
        if tm_sent["macro_f1"] > best_sent_f1_overall:
            best_sent_f1_overall = tm_sent["macro_f1"]
            best_sent_ea = analyze_sentiment_errors(dpreds)
            best_sent_ea["model_key"] = key

        models_ledger[key] = {
            "backbone": m.backbone_name,
            "use_char_features": m.use_char_features,
            "params_millions": round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
            "epochs_ran": len(hist["train_loss"]),
            "best_val_combined_f1": round(best_comb, 4),
            "lid_macro_f1": tm_lid["macro_f1"],
            "lid_weighted_f1": tm_lid["weighted_f1"],
            "lid_accuracy": tm_lid["accuracy"],
            "lid_per_class": tm_lid["per_class"],
            "lid_confusion_matrix": tm_lid["confusion_matrix"],
            "sentiment_macro_f1": tm_sent["macro_f1"],
            "sentiment_weighted_f1": tm_sent["weighted_f1"],
            "sentiment_accuracy": tm_sent["accuracy"],
            "sentiment_per_class": tm_sent["per_class"],
            "sentiment_confusion_matrix": tm_sent["confusion_matrix"],
            "history": hist,
            "checkpoint": str(cp),
            "figure": str(fig_dir / fig_name),
        }
        del m
        _clear_device_cache(device)

    update_metrics_ledger(metrics_path, "models", models_ledger, mode="full")
    update_metrics_ledger(
        metrics_path,
        "ablation_char_features",
        {
            "Model 1 — Scratch Encoder LID": {
                "without_char_macro_f1": models_ledger["model1_scratch_lid"]["lid_macro_f1"],
                "with_char_cnn_macro_f1": models_ledger["model1_scratch_lid_char"]["lid_macro_f1"],
                "with_char_bilstm_macro_f1": models_ledger["model1_scratch_lid_char_bilstm"]["lid_macro_f1"],
            },
            "Model 2 — MARBERTv2 LID": {
                "without_char_macro_f1": models_ledger["model2_marbert_lid"]["lid_macro_f1"],
                "with_char_cnn_macro_f1": models_ledger["model2_marbert_lid_char"]["lid_macro_f1"],
                "with_char_bilstm_macro_f1": None,
            },
        },
        mode="full",
    )
    update_metrics_ledger(
        metrics_path,
        "error_analysis",
        {"best_lid": best_lid_ea, "best_sentiment": best_sent_ea},
        mode="full",
    )
    print("[4/4] All full-GPU checkpoints evaluated and written to outputs/metrics/results.json!")


if __name__ == "__main__":
    main()
