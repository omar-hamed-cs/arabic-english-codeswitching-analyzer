"""Training & inference pipeline for Model 3 — Joint Multitask Shared Encoder.

Jointly optimizes ONE shared multilingual encoder (`UBC-NLP/MARBERTv2` or
`FacebookAI/xlm-roberta-large`) across two heterogeneous datasets:
  - Token-level LID (`HaifaCLG/Arabizi`)
  - Sentence-level Sentiment (`arbml/ArSarcasm_v2`)

Uses balanced interleaved task steps: every optimization step accumulates gradients
from both a LID mini-batch and a Sentiment mini-batch before calling `optimizer.step()`,
eliminating catastrophic forgetting of either task while maintaining identical batch
budgets for clean head-to-head comparison against Model 2.
"""

from __future__ import annotations

import itertools
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.data.datasets import (
    PretrainedLIDDataset,
    PretrainedSentimentDataset,
    collate_pretrained_lid,
    collate_pretrained_sentiment,
)
from src.data.tokenizers import CharVocab
from src.evaluation.metrics import compute_lid_metrics, compute_sentiment_metrics, plot_loss_curves
from src.models.multitask_model import JointMultitaskAnalyzer
from src.training.trainer_pretrained import (
    _apply_optional_freezing,
    _build_adamw,
    _clear_device_cache,
    _compute_class_weights,
)
from src.utils.seed import resolve_amp_config


def train_multitask_model(
    backbone_name: str,
    lid_splits: Dict[str, List[Dict[str, Any]]],
    sent_splits: Dict[str, List[Dict[str, Any]]],
    cfg_mt: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    use_char_features: bool = False,
    char_encoder_type: str = "cnn",
    use_uncertainty_weighting: bool = False,
    run_mode: str = "full",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Train Model 3 jointly on LID and Sentiment, returning metrics and detailed predictions."""
    is_large = "large" in backbone_name.lower()
    bsz = max(4, cfg_mt["batch_size"] // 2) if is_large else cfg_mt["batch_size"]
    grad_accum = cfg_mt["grad_accum"] * (2 if is_large else 1)
    lr = cfg_mt["lr"] * (0.6 if is_large else 1.0)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    char_vocab: Optional[CharVocab] = None
    if use_char_features:
        corpus = [" ".join(r["tokens"]) for r in lid_splits["train"]] + [r["text"] for r in sent_splits["train"]]
        char_vocab = CharVocab.build(corpus)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0

    lid_train_ds = PretrainedLIDDataset(lid_splits["train"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])
    lid_val_ds = PretrainedLIDDataset(lid_splits["val"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])
    lid_test_ds = PretrainedLIDDataset(lid_splits["test"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])

    sent_train_ds = PretrainedSentimentDataset(sent_splits["train"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])
    sent_val_ds = PretrainedSentimentDataset(sent_splits["val"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])
    sent_test_ds = PretrainedSentimentDataset(sent_splits["test"], tokenizer, char_vocab=char_vocab, max_len=cfg_mt["max_len"])

    lid_collate = partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad)
    sent_collate = partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad)

    lid_train_loader = DataLoader(lid_train_ds, batch_size=bsz, shuffle=True, collate_fn=lid_collate)
    lid_val_loader = DataLoader(lid_val_ds, batch_size=bsz * 2, shuffle=False, collate_fn=lid_collate)
    lid_test_loader = DataLoader(lid_test_ds, batch_size=bsz * 2, shuffle=False, collate_fn=lid_collate)

    sent_train_loader = DataLoader(sent_train_ds, batch_size=bsz, shuffle=True, collate_fn=sent_collate)
    sent_val_loader = DataLoader(sent_val_ds, batch_size=bsz * 2, shuffle=False, collate_fn=sent_collate)
    sent_test_loader = DataLoader(sent_test_ds, batch_size=bsz * 2, shuffle=False, collate_fn=sent_collate)

    sent_class_weights = _compute_class_weights([int(r["label_id"]) for r in sent_splits["train"]], 3, device)

    gc_opt = cfg_mt.get("gradient_checkpointing", None)
    use_grad_ckpt = bool(gc_opt) if gc_opt is not None else bool(is_large and device.type == "cuda")

    model = JointMultitaskAnalyzer(
        backbone_name=backbone_name,
        num_lid_labels=3,
        num_sentiment_labels=3,
        dropout=0.2,
        use_char_features=use_char_features,
        char_vocab_size=len(char_vocab) if char_vocab is not None else 0,
        char_dim=cfg_mt.get("char_dim", 64),
        char_encoder_type=char_encoder_type,
        char_pad_idx=c_pad,
        use_uncertainty_weighting=use_uncertainty_weighting,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device)
    _apply_optional_freezing(
        model,
        freeze_embeddings=bool(cfg_mt.get("freeze_embeddings", False)),
        freeze_bottom_layers=int(cfg_mt.get("freeze_bottom_layers", 0)),
    )

    steps_per_epoch = max(len(lid_train_loader), len(sent_train_loader))
    total_opt_steps = max(1, (steps_per_epoch // grad_accum + 1) * cfg_mt["epochs"])

    optimizer = _build_adamw(model, lr=lr, weight_decay=cfg_mt["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(cfg_mt["warmup_ratio"] * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_mt, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    w_lid = float(cfg_mt.get("lid_loss_weight", 1.0))
    w_sent = float(cfg_mt.get("sent_loss_weight", 1.0))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_lid_f1": [],
        "val_sent_f1": [],
        "val_combined_f1": [],
    }
    best_combined = -1.0
    stale = 0
    patience = cfg_mt.get("patience", 2)
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, cfg_mt["epochs"] + 1):
        model.train()
        tr_losses = []
        optimizer.zero_grad()

        lid_iter = itertools.cycle(lid_train_loader) if len(lid_train_loader) < steps_per_epoch else iter(lid_train_loader)
        sent_iter = itertools.cycle(sent_train_loader) if len(sent_train_loader) < steps_per_epoch else iter(sent_train_loader)

        for step in range(1, steps_per_epoch + 1):
            lid_b = next(lid_iter)
            sent_b = next(sent_iter)

            # Task 1: Token-level LID forward & backward
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_lid = model(
                    input_ids=lid_b["input_ids"].to(device),
                    attention_mask=lid_b["attention_mask"].to(device),
                    task="lid",
                    char_ids=lid_b["char_ids"].to(device) if (use_char_features and "char_ids" in lid_b) else None,
                    lid_labels=lid_b["labels"].to(device),
                    lid_loss_weight=w_lid,
                )
                loss_lid = out_lid["loss"] / grad_accum
            if use_scaler:
                scaler.scale(loss_lid).backward()
            else:
                loss_lid.backward()

            # Task 2: Sentence-level Sentiment forward & backward
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_sent = model(
                    input_ids=sent_b["input_ids"].to(device),
                    attention_mask=sent_b["attention_mask"].to(device),
                    task="sentiment",
                    char_ids=sent_b["char_ids"].to(device) if (use_char_features and "char_ids" in sent_b) else None,
                    sentiment_labels=sent_b["labels"].to(device),
                    sentiment_class_weights=sent_class_weights,
                    sentiment_loss_weight=w_sent,
                )
                loss_sent = out_sent["loss"] / grad_accum
            if use_scaler:
                scaler.scale(loss_sent).backward()
            else:
                loss_sent.backward()

            tr_losses.append(float(out_lid["loss"].item() + out_sent["loss"].item()))

            if step % grad_accum == 0 or step == steps_per_epoch:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_lid_loss, val_lid_m, _ = eval_multitask_lid_loader(model, lid_val_loader, device, use_char_features)
        val_sent_loss, val_sent_m, _ = eval_multitask_sentiment_loader(model, sent_val_loader, device, use_char_features)
        combined = round(0.5 * (val_lid_m["macro_f1"] + val_sent_m["macro_f1"]), 4)

        history["train_loss"].append(round(float(np.mean(tr_losses)), 4))
        history["val_loss"].append(round(val_lid_loss + val_sent_loss, 4))
        history["val_lid_f1"].append(val_lid_m["macro_f1"])
        history["val_sent_f1"].append(val_sent_m["macro_f1"])
        history["val_combined_f1"].append(combined)

        if combined > best_combined:
            best_combined = combined
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "char_vocab": char_vocab.to_dict() if char_vocab is not None else None,
                    "best_val_combined_f1": best_combined,
                    "history": history,
                    "run_mode": run_mode,
                },
                ckpt,
            )
        else:
            stale += 1
            if stale >= patience:
                break

    train_time = round(time.time() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else None
    short_name = backbone_name.split("/")[-1]
    plot_loss_curves(
        history,
        f"Model 3 — Joint Multitask ({short_name})",
        figure_path,
        metric_key="val_combined_f1",
        metric_label="Val Combined Macro-F1",
    )

    best_model, _, _ = load_multitask_model(ckpt, device=device)
    _, test_lid_m, lid_sentence_preds = eval_multitask_lid_loader(best_model, lid_test_loader, device, use_char_features)
    _, test_sent_m, sent_detailed_preds = eval_multitask_sentiment_loader(best_model, sent_test_loader, device, use_char_features)
    params_m = round(sum(p.numel() for p in best_model.parameters()) / 1e6, 2)
    del model, best_model, optimizer
    _clear_device_cache(device)

    for det, rec in zip(sent_detailed_preds, sent_splits["test"]):
        det["sarcasm"] = rec.get("sarcasm")
        det["has_franco"] = rec.get("has_franco", False)

    summary = {
        "backbone": backbone_name,
        "precision": precision_label,
        "use_char_features": use_char_features,
        "char_encoder_type": char_encoder_type if use_char_features else None,
        "params_millions": params_m,
        "train_time_sec": train_time,
        "peak_vram_gb": peak_vram_gb,
        "epochs_ran": len(history["train_loss"]),
        "best_val_combined_f1": best_combined,
        "lid_macro_f1": test_lid_m["macro_f1"],
        "lid_weighted_f1": test_lid_m["weighted_f1"],
        "lid_accuracy": test_lid_m["accuracy"],
        "lid_per_class": test_lid_m["per_class"],
        "lid_confusion_matrix": test_lid_m["confusion_matrix"],
        "sentiment_macro_f1": test_sent_m["macro_f1"],
        "sentiment_weighted_f1": test_sent_m["weighted_f1"],
        "sentiment_accuracy": test_sent_m["accuracy"],
        "sentiment_per_class": test_sent_m["per_class"],
        "sentiment_confusion_matrix": test_sent_m["confusion_matrix"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
    }
    return summary, lid_sentence_preds, sent_detailed_preds


@torch.no_grad()
def eval_multitask_lid_loader(
    model: JointMultitaskAnalyzer,
    loader: DataLoader,
    device: torch.device,
    use_char_features: bool = False,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    losses = []
    all_true: List[int] = []
    all_pred: List[int] = []
    sentence_preds: List[Dict[str, Any]] = []

    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            task="lid",
            char_ids=batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None,
            lid_labels=batch["labels"].to(device),
        )
        losses.append(float(out["lid_loss"].item()))
        preds = out["lid_logits"].argmax(dim=-1).cpu().tolist()
        golds = batch["labels"].tolist()

        for i in range(len(preds)):
            toks = batch["tokens"][i]
            raw_sc = batch["raw_scripts"][i]
            sw_type = batch["switch_types"][i]
            g_seq, p_seq, a_toks, a_sc = [], [], [], []
            for pos, wid in enumerate(batch["word_indices"][i]):
                if wid != -1 and golds[i][pos] != -100 and wid < len(toks):
                    g_seq.append(int(golds[i][pos]))
                    p_seq.append(int(preds[i][pos]))
                    a_toks.append(toks[wid])
                    a_sc.append(raw_sc[wid] if wid < len(raw_sc) else "unknown")
            all_true.extend(g_seq)
            all_pred.extend(p_seq)
            sentence_preds.append(
                {"tokens": a_toks, "gold_ids": g_seq, "pred_ids": p_seq, "raw_scripts": a_sc, "switch_type": sw_type}
            )
    return float(np.mean(losses)), compute_lid_metrics(all_true, all_pred), sentence_preds


@torch.no_grad()
def eval_multitask_sentiment_loader(
    model: JointMultitaskAnalyzer,
    loader: DataLoader,
    device: torch.device,
    use_char_features: bool = False,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    losses = []
    y_true: List[int] = []
    y_pred: List[int] = []
    detailed: List[Dict[str, Any]] = []

    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            task="sentiment",
            char_ids=batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None,
            sentiment_labels=batch["labels"].to(device),
        )
        losses.append(float(out["sentiment_loss"].item()))
        probs = torch.softmax(out["sentiment_logits"], dim=-1).cpu()
        preds = probs.argmax(dim=-1).tolist()
        golds = batch["labels"].tolist()
        for txt, dial, g, p, pr in zip(batch["texts"], batch["dialects"], golds, preds, probs.tolist()):
            y_true.append(int(g))
            y_pred.append(int(p))
            detailed.append(
                {
                    "text": txt,
                    "dialect": dial,
                    "gold_id": int(g),
                    "pred_id": int(p),
                    "confidence": float(max(pr)),
                    "probs": pr,
                }
            )
    return float(np.mean(losses)), compute_sentiment_metrics(y_true, y_pred), detailed


def load_multitask_model(checkpoint_path: str | Path, device: torch.device) -> Tuple[JointMultitaskAnalyzer, Any, Optional[CharVocab]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = payload["model_config"]
    model = JointMultitaskAnalyzer(
        backbone_name=cfg["backbone_name"],
        num_lid_labels=cfg["num_lid_labels"],
        num_sentiment_labels=cfg["num_sentiment_labels"],
        dropout=cfg["dropout"],
        use_char_features=cfg["use_char_features"],
        char_vocab_size=cfg["char_vocab_size"],
        char_dim=cfg["char_dim"],
        char_encoder_type=cfg["char_encoder_type"],
        char_pad_idx=cfg["char_pad_idx"],
        use_uncertainty_weighting=cfg.get("use_uncertainty_weighting", False),
        load_pretrained=False,
    )
    model.load_state_dict(payload["model_state_dict"])
    cv = CharVocab.from_dict(payload["char_vocab"]) if payload.get("char_vocab") is not None else None
    del payload
    if device.type == "mps" and "large" in cfg["backbone_name"].lower():
        model = model.half()
    model = model.to(device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(cfg["backbone_name"])
    return model, tok, cv


@torch.no_grad()
def predict_multitask_lid_records(
    model: JointMultitaskAnalyzer,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    char_vocab: Optional[CharVocab] = None,
    max_len: int = 128,
    batch_size: int = 32,
) -> List[List[int]]:
    model.eval()
    ds = PretrainedLIDDataset(records, tokenizer, char_vocab=char_vocab if model.use_char_features else None, max_len=max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad))

    all_preds: List[List[int]] = []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            task="lid",
            char_ids=batch["char_ids"].to(device) if (model.use_char_features and "char_ids" in batch) else None,
        )
        preds = out["lid_logits"].argmax(dim=-1).cpu().tolist()
        for i, word_indices in enumerate(batch["word_indices"]):
            n_words = len(batch["tokens"][i])
            w_preds = [2] * n_words
            for pos, wid in enumerate(word_indices):
                if wid != -1 and wid < n_words:
                    w_preds[wid] = int(preds[i][pos])
            all_preds.append(w_preds)
    return all_preds


@torch.no_grad()
def predict_multitask_sentiment_texts(
    model: JointMultitaskAnalyzer,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    char_vocab: Optional[CharVocab] = None,
    max_len: int = 128,
    batch_size: int = 32,
) -> Tuple[List[int], List[List[float]]]:
    model.eval()
    dummy = [{"text": t, "label_id": 0, "dialect": "unknown"} for t in texts]
    ds = PretrainedSentimentDataset(dummy, tokenizer, char_vocab=char_vocab if model.use_char_features else None, max_len=max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad))

    all_preds: List[int] = []
    all_probs: List[List[float]] = []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            task="sentiment",
            char_ids=batch["char_ids"].to(device) if (model.use_char_features and "char_ids" in batch) else None,
        )
        probs = torch.softmax(out["sentiment_logits"], dim=-1).cpu()
        all_preds.extend(probs.argmax(dim=-1).tolist())
        all_probs.extend(probs.tolist())
    return all_preds, all_probs
