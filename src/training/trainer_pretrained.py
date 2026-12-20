"""Training & inference pipelines for Model 2 — Fine-Tuned Multilingual Encoders (Separate).

Supports both `UBC-NLP/MARBERTv2` and `FacebookAI/xlm-roberta-large` for:
  - Model 2A: Token-level Language Identification (with optional Char-CNN / Char-BiLSTM)
  - Model 2B: Sentence-level 3-class Sentiment Analysis (with optional Char-CNN / Char-BiLSTM)

GPU-optimized for Colab T4 / L4 / A100 and Kaggle P100:
  - Automatic CUDA mixed-precision (fp16) with GradScaler
  - Gradient accumulation + gradient checkpointing for `xlm-roberta-large`
  - AdamW with decoupled weight decay (excluding biases & LayerNorm)
  - Linear warmup + cosine learning rate decay + early stopping + peak VRAM logging
"""

from __future__ import annotations

import time
from collections import Counter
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
from src.data.tokenizers import CharVocab, encode_word_chars
from src.evaluation.metrics import compute_lid_metrics, compute_sentiment_metrics, plot_loss_curves
from src.models.pretrained_separate import PretrainedSentimentClassifier, PretrainedTokenLID
from src.utils.seed import resolve_amp_config


def _apply_optional_freezing(model: nn.Module, freeze_embeddings: bool = False, freeze_bottom_layers: int = 0) -> None:
    """Optionally freeze embeddings and bottom encoder layers (used for 8GB M1 smoke runs; 0 in full GPU mode)."""
    enc = getattr(model, "encoder", None)
    if enc is None:
        return
    if freeze_embeddings and hasattr(enc, "embeddings"):
        for p in enc.embeddings.parameters():
            p.requires_grad = False
    if freeze_bottom_layers > 0 and hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):
        for layer in enc.encoder.layer[:freeze_bottom_layers]:
            for p in layer.parameters():
                p.requires_grad = False


def _clear_device_cache(device: torch.device) -> None:
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight", "norm.bias")
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(grouped, lr=lr)


def _compute_class_weights(label_ids: Sequence[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = Counter(label_ids)
    total = sum(counts.values())
    weights = [total / max(1, num_classes * counts.get(c, 1)) for c in range(num_classes)]
    # Dampen extreme weights with sqrt for smooth calibration
    weights = [float(np.sqrt(w)) for w in weights]
    return torch.tensor(weights, dtype=torch.float, device=device)


# ======================================================================================
# MODEL 2A: Fine-Tuned Multilingual Encoder — Token-Level LID
# ======================================================================================
def train_pretrained_lid(
    backbone_name: str,
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    cfg_pre: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    use_char_features: bool = False,
    char_encoder_type: str = "cnn",
    run_mode: str = "full",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Fine-tune MARBERTv2 or XLM-RoBERTa-large for Token-Level LID."""
    is_large = "large" in backbone_name.lower()
    bsz = cfg_pre["xlmr_batch_size"] if is_large else cfg_pre["marbert_batch_size"]
    grad_accum = cfg_pre["xlmr_grad_accum"] if is_large else cfg_pre["marbert_grad_accum"]
    lr = cfg_pre["xlmr_lr"] if is_large else cfg_pre["marbert_lr"]

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    char_vocab = CharVocab.build([" ".join(r["tokens"]) for r in train_records]) if use_char_features else None

    train_ds = PretrainedLIDDataset(train_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])
    val_ds = PretrainedLIDDataset(val_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])
    test_ds = PretrainedLIDDataset(test_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    collate = partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad)

    train_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=bsz * 2, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=bsz * 2, shuffle=False, collate_fn=collate)

    gc_opt = cfg_pre.get("gradient_checkpointing", None)
    use_grad_ckpt = bool(gc_opt) if gc_opt is not None else bool(is_large and device.type == "cuda")

    model = PretrainedTokenLID(
        backbone_name=backbone_name,
        num_labels=3,
        dropout=0.15,
        use_char_features=use_char_features,
        char_vocab_size=len(char_vocab) if char_vocab is not None else 0,
        char_dim=cfg_pre.get("char_dim", 64),
        char_encoder_type=char_encoder_type,
        char_pad_idx=c_pad,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device)
    _apply_optional_freezing(
        model,
        freeze_embeddings=bool(cfg_pre.get("freeze_embeddings", False)),
        freeze_bottom_layers=int(cfg_pre.get("freeze_bottom_layers", 0)),
    )

    optimizer = _build_adamw(model, lr=lr, weight_decay=cfg_pre["weight_decay"])
    num_update_steps = max(1, (len(train_loader) // grad_accum + 1) * cfg_pre["epochs"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(cfg_pre["warmup_ratio"] * num_update_steps)),
        num_training_steps=num_update_steps,
    )

    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_pre, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    stale = 0
    patience = cfg_pre.get("patience", 2)
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, cfg_pre["epochs"] + 1):
        model.train()
        tr_losses = []
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            char_ids = batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids, labels=labels)
                loss = out["loss"] / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            tr_losses.append(float(out["loss"].item()))

            if step % grad_accum == 0 or step == len(train_loader):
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

        val_loss, val_m, _ = eval_pretrained_lid_loader(model, val_loader, device, use_char_features)
        history["train_loss"].append(round(float(np.mean(tr_losses)), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_macro_f1"].append(val_m["macro_f1"])

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "char_vocab": char_vocab.to_dict() if char_vocab is not None else None,
                    "best_val_macro_f1": best_val_f1,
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
    suffix = f" + Char-{char_encoder_type.upper()}" if use_char_features else ""
    plot_loss_curves(
        history, f"Model 2A — {short_name} LID{suffix}", figure_path, metric_key="val_macro_f1", metric_label="Val Token Macro-F1"
    )

    best_model, _, c_v = load_pretrained_lid(ckpt, device=device)
    _, test_m, sentence_preds = eval_pretrained_lid_loader(best_model, test_loader, device, use_char_features)
    params_m = round(sum(p.numel() for p in best_model.parameters()) / 1e6, 2)
    del model, best_model, optimizer
    _clear_device_cache(device)

    summary = {
        "backbone": backbone_name,
        "precision": precision_label,
        "use_char_features": use_char_features,
        "char_encoder_type": char_encoder_type if use_char_features else None,
        "params_millions": params_m,
        "train_time_sec": train_time,
        "peak_vram_gb": peak_vram_gb,
        "epochs_ran": len(history["train_loss"]),
        "best_val_macro_f1": best_val_f1,
        "lid_macro_f1": test_m["macro_f1"],
        "lid_weighted_f1": test_m["weighted_f1"],
        "lid_accuracy": test_m["accuracy"],
        "lid_per_class": test_m["per_class"],
        "lid_confusion_matrix": test_m["confusion_matrix"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
    }
    return summary, sentence_preds


@torch.no_grad()
def eval_pretrained_lid_loader(
    model: PretrainedTokenLID,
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
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        char_ids = batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None

        out = model(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids, labels=labels)
        losses.append(float(out["loss"].item()))
        preds = out["logits"].argmax(dim=-1).cpu().tolist()
        golds = labels.cpu().tolist()

        for i in range(len(preds)):
            toks = batch["tokens"][i]
            raw_sc = batch["raw_scripts"][i]
            sw_type = batch["switch_types"][i]
            word_indices = batch["word_indices"][i]

            g_seq: List[int] = []
            p_seq: List[int] = []
            aligned_toks: List[str] = []
            aligned_sc: List[str] = []
            for pos, wid in enumerate(word_indices):
                if wid != -1 and golds[i][pos] != -100 and wid < len(toks):
                    g_seq.append(int(golds[i][pos]))
                    p_seq.append(int(preds[i][pos]))
                    aligned_toks.append(toks[wid])
                    aligned_sc.append(raw_sc[wid] if wid < len(raw_sc) else "unknown")

            all_true.extend(g_seq)
            all_pred.extend(p_seq)
            sentence_preds.append(
                {
                    "tokens": aligned_toks,
                    "gold_ids": g_seq,
                    "pred_ids": p_seq,
                    "raw_scripts": aligned_sc,
                    "switch_type": sw_type,
                }
            )
    return float(np.mean(losses)), compute_lid_metrics(all_true, all_pred), sentence_preds


def load_pretrained_lid(checkpoint_path: str | Path, device: torch.device) -> Tuple[PretrainedTokenLID, Any, Optional[CharVocab]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = payload["model_config"]
    model = PretrainedTokenLID(
        backbone_name=cfg["backbone_name"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        use_char_features=cfg["use_char_features"],
        char_vocab_size=cfg["char_vocab_size"],
        char_dim=cfg["char_dim"],
        char_encoder_type=cfg["char_encoder_type"],
        char_pad_idx=cfg["char_pad_idx"],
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
def predict_pretrained_lid_records(
    model: PretrainedTokenLID,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    char_vocab: Optional[CharVocab] = None,
    max_len: int = 128,
    batch_size: int = 32,
) -> List[List[int]]:
    """Predict word-level LID IDs for arbitrary token lists (used in Zero-Shot & Ablation 1)."""
    model.eval()
    ds = PretrainedLIDDataset(records, tokenizer, char_vocab=char_vocab if model.use_char_features else None, max_len=max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=partial(collate_pretrained_lid, pad_token_id=pad_id, char_pad_id=c_pad))

    all_word_preds: List[List[int]] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        char_ids = batch["char_ids"].to(device) if (model.use_char_features and "char_ids" in batch) else None
        logits = model(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids)["logits"]
        preds = logits.argmax(dim=-1).cpu().tolist()
        for i, word_indices in enumerate(batch["word_indices"]):
            n_words = len(batch["tokens"][i])
            w_preds = [2] * n_words  # default OTHER if truncated beyond max_len
            for pos, wid in enumerate(word_indices):
                if wid != -1 and wid < n_words:
                    w_preds[wid] = int(preds[i][pos])
            all_word_preds.append(w_preds)
    return all_word_preds


# ======================================================================================
# MODEL 2B: Fine-Tuned Multilingual Encoder — Sentence-Level 3-Class Sentiment
# ======================================================================================
def train_pretrained_sentiment(
    backbone_name: str,
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    cfg_pre: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    use_char_features: bool = False,
    char_encoder_type: str = "cnn",
    run_mode: str = "full",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Fine-tune MARBERTv2 or XLM-RoBERTa-large for 3-class Sentiment (`NEG`, `NEU`, `POS`)."""
    is_large = "large" in backbone_name.lower()
    bsz = cfg_pre["xlmr_batch_size"] if is_large else cfg_pre["marbert_batch_size"]
    grad_accum = cfg_pre["xlmr_grad_accum"] if is_large else cfg_pre["marbert_grad_accum"]
    lr = cfg_pre["xlmr_lr"] if is_large else cfg_pre["marbert_lr"]

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    char_vocab = CharVocab.build([r["text"] for r in train_records]) if use_char_features else None

    train_ds = PretrainedSentimentDataset(train_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])
    val_ds = PretrainedSentimentDataset(val_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])
    test_ds = PretrainedSentimentDataset(test_records, tokenizer, char_vocab=char_vocab, max_len=cfg_pre["max_len"])

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    collate = partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad)

    train_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=bsz * 2, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=bsz * 2, shuffle=False, collate_fn=collate)

    class_weights = _compute_class_weights([int(r["label_id"]) for r in train_records], 3, device)

    gc_opt = cfg_pre.get("gradient_checkpointing", None)
    use_grad_ckpt = bool(gc_opt) if gc_opt is not None else bool(is_large and device.type == "cuda")

    model = PretrainedSentimentClassifier(
        backbone_name=backbone_name,
        num_labels=3,
        dropout=0.2,
        use_char_features=use_char_features,
        char_vocab_size=len(char_vocab) if char_vocab is not None else 0,
        char_dim=cfg_pre.get("char_dim", 64),
        char_encoder_type=char_encoder_type,
        char_pad_idx=c_pad,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device)
    _apply_optional_freezing(
        model,
        freeze_embeddings=bool(cfg_pre.get("freeze_embeddings", False)),
        freeze_bottom_layers=int(cfg_pre.get("freeze_bottom_layers", 0)),
    )

    optimizer = _build_adamw(model, lr=lr, weight_decay=cfg_pre["weight_decay"])
    num_update_steps = max(1, (len(train_loader) // grad_accum + 1) * cfg_pre["epochs"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(cfg_pre["warmup_ratio"] * num_update_steps)),
        num_training_steps=num_update_steps,
    )

    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_pre, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    stale = 0
    patience = cfg_pre.get("patience", 2)
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, cfg_pre["epochs"] + 1):
        model.train()
        tr_losses = []
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            char_ids = batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    char_ids=char_ids,
                    labels=labels,
                    class_weights=class_weights,
                )
                loss = out["loss"] / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            tr_losses.append(float(out["loss"].item()))

            if step % grad_accum == 0 or step == len(train_loader):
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

        val_loss, val_m, _ = eval_pretrained_sentiment_loader(model, val_loader, device, use_char_features)
        history["train_loss"].append(round(float(np.mean(tr_losses)), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_macro_f1"].append(val_m["macro_f1"])

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "char_vocab": char_vocab.to_dict() if char_vocab is not None else None,
                    "best_val_macro_f1": best_val_f1,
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
    suffix = f" + Char-{char_encoder_type.upper()}" if use_char_features else ""
    plot_loss_curves(
        history, f"Model 2B — {short_name} Sentiment{suffix}", figure_path, metric_key="val_macro_f1", metric_label="Val Macro-F1"
    )

    best_model, _, _ = load_pretrained_sentiment(ckpt, device=device)
    _, test_m, detailed_preds = eval_pretrained_sentiment_loader(best_model, test_loader, device, use_char_features)
    params_m = round(sum(p.numel() for p in best_model.parameters()) / 1e6, 2)
    del model, best_model, optimizer
    _clear_device_cache(device)

    # Attach sarcasm metadata from test_records for error analysis
    for det, rec in zip(detailed_preds, test_records):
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
        "best_val_macro_f1": best_val_f1,
        "sentiment_macro_f1": test_m["macro_f1"],
        "sentiment_weighted_f1": test_m["weighted_f1"],
        "sentiment_accuracy": test_m["accuracy"],
        "sentiment_per_class": test_m["per_class"],
        "sentiment_confusion_matrix": test_m["confusion_matrix"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
    }
    return summary, detailed_preds


@torch.no_grad()
def eval_pretrained_sentiment_loader(
    model: PretrainedSentimentClassifier,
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
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        char_ids = batch["char_ids"].to(device) if (use_char_features and "char_ids" in batch) else None

        out = model(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids, labels=labels)
        losses.append(float(out["loss"].item()))
        probs = torch.softmax(out["logits"], dim=-1).cpu()
        preds = probs.argmax(dim=-1).tolist()
        golds = labels.cpu().tolist()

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


def load_pretrained_sentiment(checkpoint_path: str | Path, device: torch.device) -> Tuple[PretrainedSentimentClassifier, Any, Optional[CharVocab]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = payload["model_config"]
    model = PretrainedSentimentClassifier(
        backbone_name=cfg["backbone_name"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        use_char_features=cfg["use_char_features"],
        char_vocab_size=cfg["char_vocab_size"],
        char_dim=cfg["char_dim"],
        char_encoder_type=cfg["char_encoder_type"],
        char_pad_idx=cfg["char_pad_idx"],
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
def predict_pretrained_sentiment_texts(
    model: PretrainedSentimentClassifier,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    char_vocab: Optional[CharVocab] = None,
    max_len: int = 128,
    batch_size: int = 32,
) -> Tuple[List[int], List[List[float]]]:
    """Predict sentiment IDs and class probabilities for a list of raw strings."""
    model.eval()
    dummy_records = [{"text": t, "label_id": 0, "dialect": "unknown"} for t in texts]
    ds = PretrainedSentimentDataset(dummy_records, tokenizer, char_vocab=char_vocab if model.use_char_features else None, max_len=max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    c_pad = char_vocab.pad_id if char_vocab is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=partial(collate_pretrained_sentiment, pad_token_id=pad_id, char_pad_id=c_pad))

    all_preds: List[int] = []
    all_probs: List[List[float]] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        char_ids = batch["char_ids"].to(device) if (model.use_char_features and "char_ids" in batch) else None
        logits = model(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids)["logits"]
        probs = torch.softmax(logits, dim=-1).cpu()
        all_preds.extend(probs.argmax(dim=-1).tolist())
        all_probs.extend(probs.tolist())
    return all_preds, all_probs
