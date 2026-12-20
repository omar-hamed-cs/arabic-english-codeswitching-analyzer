"""Training & inference pipelines for Model 1 — From-Scratch PyTorch Transformer.

Includes:
  - `train_scratch_normalizer`: Full Encoder-Decoder Seq2Seq Franco -> Arabic normalizer
  - `train_scratch_lid`: Scratch Encoder + Token Classification head (+ optional CharCNN/BiLSTM)
  - `train_scratch_sentiment`: Scratch Encoder + Pooled Sentiment head (baseline comparison)
  - Inference/checkpoint loaders for evaluation, Ablation 1, and Streamlit App
"""

from __future__ import annotations

import math
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.datasets import (
    ScratchLIDDataset,
    Seq2SeqNormDataset,
    collate_scratch_lid,
    collate_seq2seq,
)
from src.data.preprocessing import tokenize_social_text
from src.data.tokenizers import CharVocab, ScratchWordVocab, encode_word_chars
from src.evaluation.metrics import (
    compute_lid_metrics,
    compute_normalization_metrics,
    compute_sentiment_metrics,
    plot_loss_curves,
)
from src.models.scratch_transformer import (
    ScratchEncoderLID,
    ScratchEncoderSentiment,
    ScratchSeq2SeqNormalizer,
)
from src.utils.seed import resolve_amp_config


def _count_params_millions(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def _cosine_warmup_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))


# ======================================================================================
# MODEL 1A: From-Scratch Encoder-Decoder Seq2Seq Normalizer
# ======================================================================================
def train_scratch_normalizer(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    cfg_norm: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    run_mode: str = "full",
) -> Dict[str, Any]:
    """Train Model 1A (Full From-Scratch Transformer Encoder-Decoder) for Franco -> Arabic."""
    src_vocab = CharVocab.build([r["source"] for r in train_records])
    tgt_vocab = CharVocab.build([r["target"] for r in train_records])

    train_ds = Seq2SeqNormDataset(
        train_records, src_vocab, tgt_vocab, cfg_norm["max_src_len"], cfg_norm["max_tgt_len"]
    )
    val_ds = Seq2SeqNormDataset(
        val_records, src_vocab, tgt_vocab, cfg_norm["max_src_len"], cfg_norm["max_tgt_len"]
    )

    collate = partial(collate_seq2seq, src_pad_id=src_vocab.pad_id, tgt_pad_id=tgt_vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=cfg_norm["batch_size"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg_norm["batch_size"], shuffle=False, collate_fn=collate)

    model = ScratchSeq2SeqNormalizer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg_norm["d_model"],
        num_heads=cfg_norm["num_heads"],
        num_encoder_layers=cfg_norm["num_encoder_layers"],
        num_decoder_layers=cfg_norm["num_decoder_layers"],
        d_ff=cfg_norm["d_ff"],
        max_src_len=cfg_norm["max_src_len"] + 8,
        max_tgt_len=cfg_norm["max_tgt_len"] + 8,
        src_pad_idx=src_vocab.pad_id,
        tgt_pad_idx=tgt_vocab.pad_id,
        dropout=cfg_norm["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg_norm["lr"], weight_decay=cfg_norm["weight_decay"])
    total_steps = max(1, len(train_loader) * cfg_norm["epochs"])
    warmup_ratio = float(cfg_norm.get("warmup_ratio", 0.1))
    warmup_steps = max(1, int(warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _cosine_warmup_lambda(step, warmup_steps, total_steps)
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id, label_smoothing=cfg_norm.get("label_smoothing", 0.1))
    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_norm, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    val_cer_samples = int(cfg_norm.get("val_cer_eval_samples", 0))
    val_cer_subset = list(val_records)[:val_cer_samples] if val_cer_samples > 0 else []
    beam_size = int(cfg_norm.get("beam_size", 4))
    length_penalty = float(cfg_norm.get("length_penalty", 0.6))

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    if val_cer_subset:
        history["val_cer"] = []

    best_val_loss = float("inf")
    best_val_cer = float("inf")
    best_monitor = float("inf")
    patience = int(cfg_norm.get("patience", 6))
    stale_epochs = 0
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for epoch in range(1, cfg_norm["epochs"] + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            src_ids = batch["src_ids"].to(device)
            tgt_in = batch["tgt_in"].to(device)
            tgt_out = batch["tgt_out"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(src_ids, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].to(device)
                tgt_in = batch["tgt_in"].to(device)
                tgt_out = batch["tgt_out"].to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits, _ = model(src_ids, tgt_in)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                va_losses.append(float(loss.item()))

        mean_tr = float(np.mean(tr_losses))
        mean_va = float(np.mean(va_losses))
        history["train_loss"].append(round(mean_tr, 4))
        history["val_loss"].append(round(mean_va, 4))

        cur_val_cer = None
        if val_cer_subset:
            val_preds = [
                predict_scratch_normalizer_single(
                    model, src_vocab, tgt_vocab, r["source"], device,
                    max_len=cfg_norm["max_tgt_len"], beam_size=1,
                )
                for r in val_cer_subset
            ]
            cur_val_cer = float(compute_normalization_metrics(val_preds, [r["target"] for r in val_cer_subset])["cer"])
            history["val_cer"].append(round(cur_val_cer, 4))

        # Early stopping tracks combined validation CER (when enabled) or validation loss
        improved = False
        if cur_val_cer is not None:
            if cur_val_cer < best_val_cer - 1e-4 or (abs(cur_val_cer - best_val_cer) <= 1e-4 and mean_va < best_val_loss):
                improved = True
                best_val_cer = min(best_val_cer, cur_val_cer)
                best_val_loss = min(best_val_loss, mean_va)
                best_monitor = best_val_cer
        elif mean_va < best_val_loss:
            improved = True
            best_val_loss = mean_va
            best_monitor = best_val_loss

        if improved:
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "src_vocab": src_vocab.to_dict(),
                    "tgt_vocab": tgt_vocab.to_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_cer": None if cur_val_cer is None else best_val_cer,
                    "beam_size": beam_size,
                    "length_penalty": length_penalty,
                    "history": history,
                    "run_mode": run_mode,
                },
                ckpt,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    train_time = round(time.time() - t0, 2)
    plot_loss_curves(
        history,
        "Model 1A — Scratch Seq2Seq Normalizer",
        figure_path,
        metric_key="val_cer" if "val_cer" in history else None,
        metric_label="Val CER ↓",
    )

    # Reload best checkpoint and evaluate beam search (and greedy baseline) on test set
    best_model, src_v, tgt_v = load_scratch_normalizer(ckpt, device=device)
    eval_subset = list(test_records)[:100]
    refs = [r["target"] for r in eval_subset]

    beam_preds = [
        predict_scratch_normalizer_single(
            best_model, src_v, tgt_v, r["source"], device,
            max_len=cfg_norm["max_tgt_len"], beam_size=beam_size, length_penalty=length_penalty,
        )
        for r in eval_subset
    ]
    norm_metrics = compute_normalization_metrics(beam_preds, refs)

    greedy_preds = (
        beam_preds
        if beam_size <= 1
        else [
            predict_scratch_normalizer_single(
                best_model, src_v, tgt_v, r["source"], device,
                max_len=cfg_norm["max_tgt_len"], beam_size=1,
            )
            for r in eval_subset
        ]
    )
    greedy_metrics = compute_normalization_metrics(greedy_preds, refs)

    samples = [
        {"source": r["source"], "reference": r["target"], "prediction": p}
        for r, p in zip(eval_subset[:8], beam_preds[:8])
    ]
    return {
        "backbone": "From-Scratch Transformer Enc-Dec",
        "precision": precision_label,
        "params_millions": _count_params_millions(best_model),
        "train_pairs_used": len(train_records),
        "train_time_sec": train_time,
        "epochs_ran": len(history["train_loss"]),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_cer": round(best_val_cer, 4) if best_val_cer < float("inf") else None,
        "decoding": f"beam_search(k={beam_size}, lp={length_penalty})" if beam_size > 1 else "greedy",
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "norm_cer": norm_metrics["cer"],
        "norm_wer": norm_metrics["wer"],
        "norm_exact_match": norm_metrics["exact_match"],
        "norm_ortho_exact_match": norm_metrics["ortho_exact_match"],
        "norm_ortho_cer": norm_metrics["ortho_cer"],
        "norm_word_accuracy": norm_metrics["word_accuracy"],
        "norm_ortho_word_accuracy": norm_metrics["ortho_word_accuracy"],
        "norm_char_f1": norm_metrics["char_f1"],
        "greedy_norm_cer": greedy_metrics["cer"],
        "greedy_norm_char_f1": greedy_metrics["char_f1"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
        "sample_predictions": samples,
    }


def load_scratch_normalizer(checkpoint_path: str | Path, device: torch.device) -> Tuple[ScratchSeq2SeqNormalizer, CharVocab, CharVocab]:
    """Load saved Model 1A Seq2Seq checkpoint and its source/target character vocabularies."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ScratchSeq2SeqNormalizer(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, CharVocab.from_dict(payload["src_vocab"]), CharVocab.from_dict(payload["tgt_vocab"])


@torch.no_grad()
def predict_scratch_normalizer_single(
    model: ScratchSeq2SeqNormalizer,
    src_vocab: CharVocab,
    tgt_vocab: CharVocab,
    text: str,
    device: torch.device,
    max_len: int = 64,
    beam_size: int = 1,
    length_penalty: float = 0.6,
) -> str:
    src_ids = src_vocab.encode(text, add_bos=True, add_eos=True, max_len=model.config["max_src_len"])
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    if beam_size > 1:
        gen = model.beam_search_decode(
            src_tensor,
            bos_id=tgt_vocab.bos_id,
            eos_id=tgt_vocab.eos_id,
            max_len=max_len,
            beam_size=beam_size,
            length_penalty=length_penalty,
        )
    else:
        gen = model.greedy_decode(src_tensor, bos_id=tgt_vocab.bos_id, eos_id=tgt_vocab.eos_id, max_len=max_len)
    return tgt_vocab.decode(gen[0].tolist(), skip_special=True)


# ======================================================================================
# MODEL 1B: From-Scratch Encoder + Token Classification Head for Word-Level LID
# ======================================================================================
def train_scratch_lid(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    cfg_lid: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    use_char_features: bool = False,
    char_encoder_type: str = "cnn",
    run_mode: str = "full",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Train Model 1B (Scratch Encoder LID) with or without CharCNN / CharBiLSTM features."""
    word_vocab = ScratchWordVocab.build([r["tokens"] for r in train_records], min_freq=1)
    char_vocab = CharVocab.build([" ".join(r["tokens"]) for r in train_records], min_freq=1)

    train_ds = ScratchLIDDataset(train_records, word_vocab, char_vocab, max_len=cfg_lid["max_len"])
    val_ds = ScratchLIDDataset(val_records, word_vocab, char_vocab, max_len=cfg_lid["max_len"])
    test_ds = ScratchLIDDataset(test_records, word_vocab, char_vocab, max_len=cfg_lid["max_len"])

    collate = partial(collate_scratch_lid, pad_id=word_vocab.pad_id, char_pad_id=char_vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=cfg_lid["batch_size"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg_lid["batch_size"], shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=cfg_lid["batch_size"], shuffle=False, collate_fn=collate)

    model = ScratchEncoderLID(
        vocab_size=len(word_vocab),
        num_labels=3,
        d_model=cfg_lid["d_model"],
        num_heads=cfg_lid["num_heads"],
        num_layers=cfg_lid["num_encoder_layers"],
        d_ff=cfg_lid["d_ff"],
        max_len=cfg_lid["max_len"] + 8,
        pad_idx=word_vocab.pad_id,
        dropout=cfg_lid["dropout"],
        use_char_features=use_char_features,
        char_vocab_size=len(char_vocab),
        char_dim=cfg_lid.get("char_dim", 64),
        char_encoder_type=char_encoder_type,
        char_pad_idx=char_vocab.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg_lid["lr"], weight_decay=cfg_lid["weight_decay"])
    total_steps = max(1, len(train_loader) * cfg_lid["epochs"])
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _cosine_warmup_lambda(step, warmup_steps, total_steps)
    )
    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_lid, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    patience = cfg_lid.get("patience", 5)
    stale = 0
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for epoch in range(1, cfg_lid["epochs"] + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            char_ids = batch["char_ids"].to(device) if use_char_features else None
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, char_ids=char_ids, labels=labels)
            if use_scaler:
                scaler.scale(out["loss"]).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out["loss"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            tr_losses.append(float(out["loss"].item()))

        val_loss, val_metrics, _ = _eval_scratch_lid_loader(model, val_loader, device, use_char_features)
        history["train_loss"].append(round(float(np.mean(tr_losses)), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "word_vocab": word_vocab.to_dict(),
                    "char_vocab": char_vocab.to_dict(),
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
    suffix = f" + Char-{char_encoder_type.upper()}" if use_char_features else ""
    plot_loss_curves(
        history, f"Model 1B — Scratch Encoder LID{suffix}", figure_path, metric_key="val_macro_f1", metric_label="Val Token Macro-F1"
    )

    best_model, w_v, c_v = load_scratch_lid(ckpt, device=device)
    _, test_metrics, sentence_preds = _eval_scratch_lid_loader(best_model, test_loader, device, use_char_features)

    summary = {
        "backbone": f"From-Scratch Encoder{suffix}",
        "precision": precision_label,
        "use_char_features": use_char_features,
        "char_encoder_type": char_encoder_type if use_char_features else None,
        "params_millions": _count_params_millions(best_model),
        "train_time_sec": train_time,
        "epochs_ran": len(history["train_loss"]),
        "best_val_macro_f1": best_val_f1,
        "lid_macro_f1": test_metrics["macro_f1"],
        "lid_weighted_f1": test_metrics["weighted_f1"],
        "lid_accuracy": test_metrics["accuracy"],
        "lid_per_class": test_metrics["per_class"],
        "lid_confusion_matrix": test_metrics["confusion_matrix"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
    }
    return summary, sentence_preds


@torch.no_grad()
def _eval_scratch_lid_loader(
    model: ScratchEncoderLID,
    loader: DataLoader,
    device: torch.device,
    use_char_features: bool,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    losses = []
    all_true: List[int] = []
    all_pred: List[int] = []
    sentence_preds: List[Dict[str, Any]] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        char_ids = batch["char_ids"].to(device) if use_char_features else None
        labels = batch["labels"].to(device)

        out = model(input_ids=input_ids, char_ids=char_ids, labels=labels)
        losses.append(float(out["loss"].item()))
        preds = out["logits"].argmax(dim=-1).cpu().tolist()
        golds = labels.cpu().tolist()

        for i in range(len(preds)):
            toks = batch["tokens"][i]
            L = len(toks)
            g_seq = [g for g in golds[i][:L] if g != -100]
            p_seq = [preds[i][j] for j in range(L) if golds[i][j] != -100]
            all_true.extend(g_seq)
            all_pred.extend(p_seq)
            sentence_preds.append(
                {
                    "tokens": toks,
                    "gold_ids": g_seq,
                    "pred_ids": p_seq,
                    "raw_scripts": batch["raw_scripts"][i],
                    "switch_type": batch["switch_types"][i],
                }
            )
    return float(np.mean(losses)), compute_lid_metrics(all_true, all_pred), sentence_preds


def load_scratch_lid(checkpoint_path: str | Path, device: torch.device) -> Tuple[ScratchEncoderLID, ScratchWordVocab, CharVocab]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ScratchEncoderLID(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, ScratchWordVocab.from_dict(payload["word_vocab"]), CharVocab.from_dict(payload["char_vocab"])


@torch.no_grad()
def predict_scratch_lid_tokens(
    model: ScratchEncoderLID,
    word_vocab: ScratchWordVocab,
    char_vocab: CharVocab,
    tokens: Sequence[str],
    device: torch.device,
) -> Tuple[List[int], List[List[float]]]:
    model.eval()
    max_len = int(model.config["max_len"]) - 2
    toks = list(tokens)[:max_len]
    if not toks:
        return [], []
    w_ids = torch.tensor([word_vocab.encode_tokens(toks)], dtype=torch.long, device=device)
    c_ids = torch.tensor([encode_word_chars(toks, char_vocab)], dtype=torch.long, device=device) if model.use_char_features else None
    logits = model(input_ids=w_ids, char_ids=c_ids)["logits"][0]
    probs = torch.softmax(logits, dim=-1).cpu().tolist()
    preds = logits.argmax(dim=-1).cpu().tolist()
    return preds, probs


# ======================================================================================
# MODEL 1C: From-Scratch Encoder Sentiment Baseline (enables full 3-model sentiment comparison)
# ======================================================================================
def train_scratch_sentiment(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    cfg_lid: Dict[str, Any],
    checkpoint_path: str | Path,
    figure_path: str | Path,
    device: torch.device,
    run_mode: str = "full",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Train a From-Scratch Encoder baseline on 3-class Sentiment for direct comparison vs Models 2 & 3."""
    tr_toks = [tokenize_social_text(r["text"]) for r in train_records]
    word_vocab = ScratchWordVocab.build(tr_toks, min_freq=1, max_size=20000)
    max_len = cfg_lid["max_len"]

    def _make_batch_tensors(recs: Sequence[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = [word_vocab.encode_tokens(tokenize_social_text(r["text"]) or ["<UNK>"], max_len=max_len) for r in recs]
        L = max(1, max(len(x) for x in encoded))
        x = torch.full((len(recs), L), word_vocab.pad_id, dtype=torch.long)
        for i, seq in enumerate(encoded):
            x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([int(r["label_id"]) for r in recs], dtype=torch.long)
        return x, y

    model = ScratchEncoderSentiment(
        vocab_size=len(word_vocab),
        num_labels=3,
        d_model=cfg_lid["d_model"],
        num_heads=cfg_lid["num_heads"],
        num_layers=cfg_lid["num_encoder_layers"],
        d_ff=cfg_lid["d_ff"],
        max_len=max_len + 8,
        pad_idx=word_vocab.pad_id,
        dropout=cfg_lid["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg_lid["lr"], weight_decay=cfg_lid["weight_decay"])
    use_amp, amp_dtype, use_scaler, precision_label = resolve_amp_config(cfg_lid, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    bsz = cfg_lid["batch_size"]
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    stale = 0
    patience = cfg_lid.get("patience", 5)
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = np.random.default_rng(42)
    for epoch in range(1, cfg_lid["epochs"] + 1):
        model.train()
        order = rng.permutation(len(train_records))
        tr_losses = []
        for start in range(0, len(order), bsz):
            batch_recs = [train_records[i] for i in order[start : start + bsz]]
            x, y = _make_batch_tensors(batch_recs)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x, labels=y)
            if use_scaler:
                scaler.scale(out["loss"]).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out["loss"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            tr_losses.append(float(out["loss"].item()))

        val_loss, val_m, _ = _eval_scratch_sent(model, val_records, word_vocab, max_len, bsz, device)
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
                    "word_vocab": word_vocab.to_dict(),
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
    plot_loss_curves(history, "Model 1C — Scratch Encoder Sentiment", figure_path, metric_key="val_macro_f1", metric_label="Val Macro-F1")

    best_model, w_v = load_scratch_sentiment(ckpt, device)
    _, test_m, test_preds = _eval_scratch_sent(best_model, test_records, w_v, max_len, bsz, device)

    return {
        "backbone": "From-Scratch Encoder (Sentiment)",
        "precision": precision_label,
        "params_millions": _count_params_millions(best_model),
        "train_time_sec": train_time,
        "epochs_ran": len(history["train_loss"]),
        "best_val_macro_f1": best_val_f1,
        "sentiment_macro_f1": test_m["macro_f1"],
        "sentiment_accuracy": test_m["accuracy"],
        "sentiment_per_class": test_m["per_class"],
        "history": history,
        "checkpoint": str(ckpt),
        "figure": str(figure_path),
    }, test_preds


@torch.no_grad()
def _eval_scratch_sent(
    model: ScratchEncoderSentiment,
    records: Sequence[Dict[str, Any]],
    word_vocab: ScratchWordVocab,
    max_len: int,
    bsz: int,
    device: torch.device,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    losses, y_true, y_pred, detailed = [], [], [], []
    for start in range(0, len(records), bsz):
        batch = records[start : start + bsz]
        encoded = [word_vocab.encode_tokens(tokenize_social_text(r["text"]) or ["<UNK>"], max_len=max_len) for r in batch]
        L = max(1, max(len(x) for x in encoded))
        x = torch.full((len(batch), L), word_vocab.pad_id, dtype=torch.long)
        for i, seq in enumerate(encoded):
            x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([int(r["label_id"]) for r in batch], dtype=torch.long)
        out = model(x.to(device), labels=y.to(device))
        losses.append(float(out["loss"].item()))
        probs = torch.softmax(out["logits"], dim=-1).cpu()
        preds = probs.argmax(dim=-1).tolist()
        for r, p, pr in zip(batch, preds, probs.tolist()):
            y_true.append(int(r["label_id"]))
            y_pred.append(int(p))
            detailed.append(
                {
                    "text": r["text"],
                    "dialect": r.get("dialect", "unknown"),
                    "sarcasm": r.get("sarcasm"),
                    "gold_id": int(r["label_id"]),
                    "pred_id": int(p),
                    "confidence": max(pr),
                }
            )
    return float(np.mean(losses)), compute_sentiment_metrics(y_true, y_pred), detailed


def load_scratch_sentiment(checkpoint_path: str | Path, device: torch.device) -> Tuple[ScratchEncoderSentiment, ScratchWordVocab]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ScratchEncoderSentiment(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, ScratchWordVocab.from_dict(payload["word_vocab"])
