"""Model 3 — Joint Multitask Model (One Shared Pretrained Encoder + Two Task Heads).

Shares a single multilingual encoder (`UBC-NLP/MARBERTv2` or `FacebookAI/xlm-roberta-large`)
across two simultaneously trained heads:
  1. Token-level Language Identification head (`AR`, `EN`, `OTHER`)
  2. Sentence-level Sentiment Classification head (`NEG`, `NEU`, `POS`)

Optionally integrates shared `CharFeatureFusion` (Char-CNN / Char-BiLSTM) for Ablation 2,
and supports both fixed loss weighting and Kendall et al. (2018) homoscedastic uncertainty
weighting across heterogeneous multi-task batches.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.models.char_features import CharFeatureFusion
from src.models.pretrained_separate import masked_mean_cls_pool


class JointMultitaskAnalyzer(nn.Module):
    """Model 3: Single shared pretrained encoder with Token-LID + Sentence-Sentiment heads."""

    def __init__(
        self,
        backbone_name: str = "UBC-NLP/MARBERTv2",
        num_lid_labels: int = 3,
        num_sentiment_labels: int = 3,
        dropout: float = 0.2,
        use_char_features: bool = False,
        char_vocab_size: int = 0,
        char_dim: int = 64,
        char_encoder_type: str = "cnn",
        char_pad_idx: int = 0,
        use_uncertainty_weighting: bool = False,
        gradient_checkpointing: bool = False,
        load_pretrained: bool = True,
        backbone_config: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.use_char_features = use_char_features
        self.use_uncertainty_weighting = use_uncertainty_weighting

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
            "num_lid_labels": num_lid_labels,
            "num_sentiment_labels": num_sentiment_labels,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "use_char_features": use_char_features,
            "char_vocab_size": char_vocab_size,
            "char_dim": char_dim,
            "char_encoder_type": char_encoder_type,
            "char_pad_idx": char_pad_idx,
            "use_uncertainty_weighting": use_uncertainty_weighting,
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

        # Task-specific bottleneck projections improve representation disentanglement
        self.lid_dropout = nn.Dropout(dropout)
        self.lid_head = nn.Linear(hidden_size, num_lid_labels)

        self.sentiment_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_sentiment_labels),
        )

        # Optional learned log-variance weights for homoscedastic uncertainty loss balancing
        if use_uncertainty_weighting:
            self.log_var_lid = nn.Parameter(torch.zeros(1))
            self.log_var_sent = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("log_var_lid", None)
            self.register_parameter("log_var_sent", None)

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.char_fusion is not None and char_ids is not None:
            hidden = self.char_fusion(hidden, char_ids)
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "both",
        char_ids: Optional[torch.Tensor] = None,
        lid_labels: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
        lid_class_weights: Optional[torch.Tensor] = None,
        sentiment_class_weights: Optional[torch.Tensor] = None,
        lid_loss_weight: float = 1.0,
        sentiment_loss_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Run shared encoder and compute requested head(s): `'lid'`, `'sentiment'`, or `'both'`."""
        hidden = self.encode(input_ids=input_ids, attention_mask=attention_mask, char_ids=char_ids)
        out: Dict[str, torch.Tensor] = {}
        total_loss: Optional[torch.Tensor] = None

        if task in ("lid", "both"):
            lid_logits = self.lid_head(self.lid_dropout(hidden))
            out["lid_logits"] = lid_logits
            if lid_labels is not None:
                logits_f = lid_logits.float()
                w_l = lid_class_weights.float() if lid_class_weights is not None else None
                lid_loss = F.cross_entropy(
                    logits_f.view(-1, logits_f.size(-1)),
                    lid_labels.view(-1),
                    weight=w_l,
                    ignore_index=-100,
                )
                out["lid_loss"] = lid_loss
                if self.use_uncertainty_weighting and self.log_var_lid is not None:
                    weighted = torch.exp(-self.log_var_lid) * lid_loss + 0.5 * self.log_var_lid
                else:
                    weighted = lid_loss_weight * lid_loss
                total_loss = weighted if total_loss is None else total_loss + weighted

        if task in ("sentiment", "both"):
            pooled = masked_mean_cls_pool(hidden, attention_mask)
            sent_logits = self.sentiment_head(pooled)
            out["sentiment_logits"] = sent_logits
            if sentiment_labels is not None:
                w_s = sentiment_class_weights.float() if sentiment_class_weights is not None else None
                sent_loss = F.cross_entropy(sent_logits.float(), sentiment_labels, weight=w_s)
                out["sentiment_loss"] = sent_loss
                if self.use_uncertainty_weighting and self.log_var_sent is not None:
                    weighted = torch.exp(-self.log_var_sent) * sent_loss + 0.5 * self.log_var_sent
                else:
                    weighted = sentiment_loss_weight * sent_loss
                total_loss = weighted if total_loss is None else total_loss + weighted

        if total_loss is not None:
            out["loss"] = total_loss
        return out
