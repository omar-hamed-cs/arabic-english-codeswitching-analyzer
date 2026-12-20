"""Character-level representation modules for Ablation 2 (Char-CNN and Char-BiLSTM).

Captures sub-lexical morphological & script cues critical for code-switching:
- Franco phoneme digits (`2, 3, 5, 6, 7, 8, 9`) inside Latin tokens
- Arabic script character ranges vs. Latin character ranges
- Egyptian prefixes/suffixes (`el-`, `bi-`, `ha-`, `-een`) and English affixes (`-ing`, `-ed`, `-tion`)
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharCNNEncoder(nn.Module):
    """Multi-kernel 1D CNN over per-token characters with max-over-time pooling."""

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 32,
        out_dim: int = 64,
        kernel_sizes: Tuple[int, ...] = (2, 3, 4, 5),
        num_filters: int = 32,
        pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(char_emb_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.proj = nn.Linear(num_filters * len(kernel_sizes), out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """Encode character IDs `(B, L, W)` -> per-token features `(B, L, out_dim)`."""
        bsz, seq_len, word_len = char_ids.shape
        flat = char_ids.reshape(bsz * seq_len, word_len)
        emb = self.dropout(self.char_emb(flat))  # (B*L, W, C)
        x = emb.transpose(1, 2)  # (B*L, C, W)

        pooled = []
        for conv in self.convs:
            h = F.relu(conv(x))  # (B*L, F, W')
            h = h.max(dim=-1).values  # (B*L, F)
            pooled.append(h)

        cat = torch.cat(pooled, dim=-1)  # (B*L, F * K)
        out = self.norm(self.proj(self.dropout(cat)))
        return out.reshape(bsz, seq_len, -1)


class CharBiLSTMEncoder(nn.Module):
    """Bidirectional character LSTM producing per-token morphological embeddings."""

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 32,
        out_dim: int = 64,
        pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=pad_idx)
        hidden = max(16, out_dim // 2)
        self.bilstm = nn.LSTM(
            input_size=char_emb_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(hidden * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """Encode character IDs `(B, L, W)` -> per-token features `(B, L, out_dim)`."""
        bsz, seq_len, word_len = char_ids.shape
        flat = char_ids.reshape(bsz * seq_len, word_len)
        emb = self.dropout(self.char_emb(flat))  # (B*L, W, C)

        # Mask out padded characters via masked mean + last-state combo (safe on MPS/CUDA for all-pad tokens)
        outputs, (h_n, _) = self.bilstm(emb)  # h_n: (2, B*L, hidden)
        h_cat = torch.cat([h_n[0], h_n[1]], dim=-1)  # (B*L, 2*hidden)
        mask = (flat != self.pad_idx).unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (outputs * mask).sum(dim=1) / denom
        combined = 0.5 * (h_cat + mean_pool)
        out = self.norm(self.proj(self.dropout(combined)))
        return out.reshape(bsz, seq_len, -1)


class CharFeatureFusion(nn.Module):
    """Gated fusion combining contextual token embeddings with character-level features.

    Projects `[token_repr ; char_repr]` back into `token_dim` with a learned residual gate
    so pretrained models keep their initial representations at step 0 and smoothly absorb
    character cues during fine-tuning.
    """

    def __init__(
        self,
        token_dim: int,
        char_vocab_size: int,
        char_dim: int = 64,
        encoder_type: str = "cnn",
        pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type.lower()
        if self.encoder_type == "cnn":
            self.char_encoder: nn.Module = CharCNNEncoder(
                char_vocab_size=char_vocab_size,
                out_dim=char_dim,
                pad_idx=pad_idx,
                dropout=dropout,
            )
        elif self.encoder_type == "bilstm":
            self.char_encoder = CharBiLSTMEncoder(
                char_vocab_size=char_vocab_size,
                out_dim=char_dim,
                pad_idx=pad_idx,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported char encoder_type='{encoder_type}'. Use 'cnn' or 'bilstm'.")

        self.proj = nn.Linear(token_dim + char_dim, token_dim)
        self.gate = nn.Linear(token_dim + char_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_repr: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        """Fuse token representations `(B, L, D)` with char IDs `(B, L, W)` -> `(B, L, D)`."""
        char_repr = self.char_encoder(char_ids)
        cat = torch.cat([token_repr, char_repr], dim=-1)
        delta = self.proj(self.dropout(cat))
        g = torch.sigmoid(self.gate(cat))
        return self.norm(token_repr + g * delta)
