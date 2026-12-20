"""Model 2 — Fine-Tuned Multilingual Encoders (Separate Models for LID and Sentiment).

Supports both required pretrained backbones:
  - `UBC-NLP/MARBERTv2` (163M params, Arabic dialect + MSA specialist)
  - `FacebookAI/xlm-roberta-large` (560M params, 100-language SentencePiece encoder)

Both `PretrainedTokenLID` and `PretrainedSentimentClassifier` optionally integrate
`CharFeatureFusion` (Char-CNN or Char-BiLSTM) for Ablation 2 and support gradient
checkpointing for large-model GPU training on Colab T4 / Kaggle P100.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.models.char_features import CharFeatureFusion


def masked_mean_cls_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Blend `[CLS]` / `<s>` representation with attention-masked mean pooling."""
    cls_repr = hidden[:, 0, :]
    mask = attention_mask.unsqueeze(-1).float()
    mean_repr = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return 0.5 * (cls_repr + mean_repr)


class PretrainedTokenLID(nn.Module):
    """Model 2A: Fine-tuned multilingual encoder for word-level Language Identification."""

    def __init__(
        self,
        backbone_name: str = "UBC-NLP/MARBERTv2",
        num_labels: int = 3,
        dropout: float = 0.15,
        use_char_features: bool = False,
        char_vocab_size: int = 0,
        char_dim: int = 64,
        char_encoder_type: str = "cnn",
        char_pad_idx: int = 0,
        gradient_checkpointing: bool = False,
        load_pretrained: bool = True,
        backbone_config: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.use_char_features = use_char_features

        if load_pretrained:
            self.encoder = AutoModel.from_pretrained(backbone_name)
        else:
            cfg = backbone_config if backbone_config is not None else AutoConfig.from_pretrained(backbone_name)
            self.encoder = AutoModel.from_config(cfg)

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(self.encoder.config.hidden_size)
        self.config: Dict[str, Any] = {
            "backbone_name": backbone_name,
            "num_labels": num_labels,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "use_char_features": use_char_features,
            "char_vocab_size": char_vocab_size,
            "char_dim": char_dim,
            "char_encoder_type": char_encoder_type,
            "char_pad_idx": char_pad_idx,
        }

        self.char_fusion: Optional[CharFeatureFusion] = None
        if use_char_features:
            if char_vocab_size <= 0:
                raise ValueError("char_vocab_size must be > 0 when use_char_features=True")
            self.char_fusion = CharFeatureFusion(
                token_dim=hidden_size,
                char_vocab_size=char_vocab_size,
                char_dim=char_dim,
                encoder_type=char_encoder_type,
                pad_idx=char_pad_idx,
                dropout=dropout,
            )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = enc_out.last_hidden_state
        if self.char_fusion is not None and char_ids is not None:
            hidden = self.char_fusion(hidden, char_ids)
        logits = self.classifier(self.dropout(hidden))

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            logits_f = logits.float()
            w = class_weights.float() if class_weights is not None else None
            out["loss"] = F.cross_entropy(
                logits_f.view(-1, logits_f.size(-1)),
                labels.view(-1),
                weight=w,
                ignore_index=-100,
            )
        return out


class PretrainedSentimentClassifier(nn.Module):
    """Model 2B: Fine-tuned multilingual encoder for 3-class Sentiment Analysis (`NEG`, `NEU`, `POS`)."""

    def __init__(
        self,
        backbone_name: str = "UBC-NLP/MARBERTv2",
        num_labels: int = 3,
        dropout: float = 0.2,
        use_char_features: bool = False,
        char_vocab_size: int = 0,
        char_dim: int = 64,
        char_encoder_type: str = "cnn",
        char_pad_idx: int = 0,
        gradient_checkpointing: bool = False,
        load_pretrained: bool = True,
        backbone_config: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.use_char_features = use_char_features

        if load_pretrained:
            self.encoder = AutoModel.from_pretrained(backbone_name)
        else:
            cfg = backbone_config if backbone_config is not None else AutoConfig.from_pretrained(backbone_name)
            self.encoder = AutoModel.from_config(cfg)

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(self.encoder.config.hidden_size)
        self.config: Dict[str, Any] = {
            "backbone_name": backbone_name,
            "num_labels": num_labels,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "use_char_features": use_char_features,
            "char_vocab_size": char_vocab_size,
            "char_dim": char_dim,
            "char_encoder_type": char_encoder_type,
            "char_pad_idx": char_pad_idx,
        }

        self.char_fusion: Optional[CharFeatureFusion] = None
        if use_char_features:
            if char_vocab_size <= 0:
                raise ValueError("char_vocab_size must be > 0 when use_char_features=True")
            self.char_fusion = CharFeatureFusion(
                token_dim=hidden_size,
                char_vocab_size=char_vocab_size,
                char_dim=char_dim,
                encoder_type=char_encoder_type,
                pad_idx=char_pad_idx,
                dropout=dropout,
            )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = enc_out.last_hidden_state
        if self.char_fusion is not None and char_ids is not None:
            hidden = self.char_fusion(hidden, char_ids)
        pooled = masked_mean_cls_pool(hidden, attention_mask)
        logits = self.classifier(pooled)

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            w = class_weights.float() if class_weights is not None else None
            out["loss"] = F.cross_entropy(logits.float(), labels, weight=w)
        return out
