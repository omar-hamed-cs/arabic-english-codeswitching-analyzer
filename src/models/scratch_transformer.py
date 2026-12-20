"""Model 1 — 100% From-Scratch PyTorch Transformer (Encoder + Decoder).

Every Transformer building block is implemented manually using basic PyTorch primitives
(`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `torch.matmul`, `torch.softmax`):
  - Padding masks (`make_padding_mask`) and look-ahead causal masks (`make_causal_mask`)
  - Sinusoidal positional encoding (`SinusoidalPositionalEncoding`)
  - Scaled dot-product attention (`ScaledDotProductAttention`)
  - Multi-head attention (`ScratchMultiHeadAttention`)
  - Position-wise feed-forward network (`PositionwiseFeedForward`)
  - Pre-LN Encoder layers & stack (`ScratchEncoderLayer`, `ScratchTransformerEncoder`)
  - Pre-LN Decoder layers & stack (`ScratchDecoderLayer`, `ScratchTransformerDecoder`)

Task heads built on this architecture:
  1. `ScratchSeq2SeqNormalizer`: Full Encoder-Decoder for Franco/Arabizi -> Arabic normalization
  2. `ScratchEncoderLID`: Token-classification head on the Scratch Encoder for word-level LID
     (supports optional CharCNN / CharBiLSTM fusion for Ablation 2)
  3. `ScratchEncoderSentiment`: Pooled sentence-level sentiment baseline on the Scratch Encoder
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.char_features import CharFeatureFusion


def make_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Create broadcastable padding mask `(B, 1, 1, L)` where True = valid token, False = PAD."""
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Create lower-triangular look-ahead mask `(1, 1, L, L)` preventing attention to future positions."""
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def make_target_mask(tgt_seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Combine target padding mask `(B, 1, 1, L_tgt)` and causal mask `(1, 1, L_tgt, L_tgt)`."""
    pad_mask = make_padding_mask(tgt_seq, pad_idx)
    causal_mask = make_causal_mask(tgt_seq.size(1), tgt_seq.device)
    return pad_mask & causal_mask


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed Vaswani et al. (2017) sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    """Manual scaled dot-product attention: softmax((Q K^T) / sqrt(d_k)) V."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attention output and weights.

        Args:
            q: `(B, H, L_q, d_k)`
            k: `(B, H, L_k, d_k)`
            v: `(B, H, L_k, d_v)`
            mask: broadcastable boolean tensor where True = attend, False = mask out.
        """
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # Use dtype-safe negative sentinel so fp16/bf16 AMP never overflows to NaN
            neg_val = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(~mask, neg_val)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, v)
        return context, attn_weights


class ScratchMultiHeadAttention(nn.Module):
    """Manual multi-head attention with explicit Q, K, V, and output projections."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))
        context, attn_weights = self.attention(q, k, v, mask=mask)
        output = self.w_o(self._merge_heads(context))
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise FFN with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class ScratchEncoderLayer(nn.Module):
    """Pre-LayerNorm Transformer encoder block built solely from scratch modules."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ScratchMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(norm_x, norm_x, norm_x, mask=src_mask)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn_weights


class ScratchDecoderLayer(nn.Module):
    """Pre-LayerNorm Transformer decoder block with masked self-attention and cross-attention."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ScratchMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = ScratchMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_t = self.norm1(tgt)
        self_out, self_attn_w = self.self_attn(norm_t, norm_t, norm_t, mask=tgt_mask)
        tgt = tgt + self.drop1(self_out)

        norm_t2 = self.norm2(tgt)
        cross_out, cross_attn_w = self.cross_attn(norm_t2, memory, memory, mask=src_mask)
        tgt = tgt + self.drop2(cross_out)

        tgt = tgt + self.drop3(self.ffn(self.norm3(tgt)))
        return tgt, self_attn_w, cross_attn_w


class ScratchTransformerEncoder(nn.Module):
    """Stack of N manual encoder layers with embeddings & sinusoidal positional encoding."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 256,
        pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [ScratchEncoderLayer(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        extra_embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if src_mask is None:
            src_mask = make_padding_mask(src_ids, self.pad_idx)
        x = self.embedding(src_ids) * math.sqrt(self.d_model)
        if extra_embeddings is not None:
            x = x + extra_embeddings
        x = self.pos_encoding(x)

        attn_maps: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn_w = layer(x, src_mask=src_mask)
            attn_maps.append(attn_w)
        return self.final_norm(x), attn_maps


class ScratchTransformerDecoder(nn.Module):
    """Stack of N manual decoder layers with target embedding, positional encoding, and cross-attention."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 256,
        pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [ScratchDecoderLayer(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if tgt_mask is None:
            tgt_mask = make_target_mask(tgt_ids, self.pad_idx)
        x = self.embedding(tgt_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        cross_maps: List[torch.Tensor] = []
        for layer in self.layers:
            x, _, cross_w = layer(x, memory, tgt_mask=tgt_mask, src_mask=src_mask)
            cross_maps.append(cross_w)
        return self.final_norm(x), cross_maps


class ScratchSeq2SeqNormalizer(nn.Module):
    """Model 1A: Full From-Scratch Encoder-Decoder for Franco/Dialect Script Normalization."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 512,
        max_src_len: int = 128,
        max_tgt_len: int = 128,
        src_pad_idx: int = 0,
        tgt_pad_idx: int = 0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx
        self.config = {
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "d_ff": d_ff,
            "max_src_len": max_src_len,
            "max_tgt_len": max_tgt_len,
            "src_pad_idx": src_pad_idx,
            "tgt_pad_idx": tgt_pad_idx,
            "dropout": dropout,
        }
        self.encoder = ScratchTransformerEncoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            max_len=max_src_len,
            pad_idx=src_pad_idx,
            dropout=dropout,
        )
        self.decoder = ScratchTransformerDecoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_decoder_layers,
            d_ff=d_ff,
            max_len=max_tgt_len,
            pad_idx=tgt_pad_idx,
            dropout=dropout,
        )
        self.lm_head = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src_ids: torch.Tensor, tgt_in: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        src_mask = make_padding_mask(src_ids, self.src_pad_idx)
        tgt_mask = make_target_mask(tgt_in, self.tgt_pad_idx)
        memory, _ = self.encoder(src_ids, src_mask=src_mask)
        dec_out, cross_maps = self.decoder(tgt_in, memory, tgt_mask=tgt_mask, src_mask=src_mask)
        logits = self.lm_head(dec_out)
        return logits, cross_maps

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 64,
    ) -> torch.Tensor:
        """Autoregressive greedy decoding from `<BOS>` until `<EOS>` or `max_len`."""
        self.eval()
        device = src_ids.device
        bsz = src_ids.size(0)
        src_mask = make_padding_mask(src_ids, self.src_pad_idx)
        memory, _ = self.encoder(src_ids, src_mask=src_mask)

        generated = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_mask = make_target_mask(generated, self.tgt_pad_idx)
            dec_out, _ = self.decoder(generated, memory, tgt_mask=tgt_mask, src_mask=src_mask)
            next_logits = self.lm_head(dec_out[:, -1, :])
            next_tok = next_logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, eos_id), next_tok)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break
        return generated

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 96,
        beam_size: int = 4,
        length_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Autoregressive length-penalized beam search decoding using manual decoder primitives."""
        if beam_size <= 1:
            return self.greedy_decode(src_ids, bos_id=bos_id, eos_id=eos_id, max_len=max_len)

        self.eval()
        device = src_ids.device
        bsz = src_ids.size(0)
        src_mask = make_padding_mask(src_ids, self.src_pad_idx)
        memory, _ = self.encoder(src_ids, src_mask=src_mask)

        def _norm_score(log_prob: float, seq_len: int) -> float:
            lp = ((5.0 + float(seq_len)) / 6.0) ** length_penalty
            return log_prob / max(1e-6, lp)

        best_sequences: List[List[int]] = []
        for b in range(bsz):
            mem_b = memory[b : b + 1]       # (1, L_src, d_model)
            mask_b = src_mask[b : b + 1]    # (1, 1, 1, L_src)

            # Each beam entry: (token_ids_list, cumulative_log_prob)
            active: List[Tuple[List[int], float]] = [([bos_id], 0.0)]
            completed: List[Tuple[List[int], float]] = []

            for _ in range(max_len - 1):
                if not active:
                    break
                cur_k = len(active)
                tgt_batch = torch.tensor([seq for seq, _ in active], dtype=torch.long, device=device)
                mem_exp = mem_b.expand(cur_k, -1, -1)
                mask_exp = mask_b.expand(cur_k, -1, -1, -1)

                tgt_mask = make_target_mask(tgt_batch, self.tgt_pad_idx)
                dec_out, _ = self.decoder(tgt_batch, mem_exp, tgt_mask=tgt_mask, src_mask=mask_exp)
                next_logits = self.lm_head(dec_out[:, -1, :]).float()
                log_probs = F.log_softmax(next_logits, dim=-1)

                vocab_k = min(beam_size, log_probs.size(-1))
                topk_lp, topk_ids = torch.topk(log_probs, k=vocab_k, dim=-1)

                candidates: List[Tuple[List[int], float]] = []
                for beam_idx, (seq, cum_lp) in enumerate(active):
                    for j in range(vocab_k):
                        tok_id = int(topk_ids[beam_idx, j].item())
                        new_lp = cum_lp + float(topk_lp[beam_idx, j].item())
                        new_seq = seq + [tok_id]
                        if tok_id == eos_id:
                            completed.append((new_seq, new_lp))
                        else:
                            candidates.append((new_seq, new_lp))

                candidates.sort(key=lambda item: _norm_score(item[1], len(item[0])), reverse=True)
                active = candidates[:beam_size]
                if len(completed) >= beam_size and (
                    not active
                    or max(_norm_score(lp, len(s)) for s, lp in completed)
                    >= _norm_score(active[0][1], len(active[0][0]))
                ):
                    break

            pool = completed if completed else active
            best_seq = max(pool, key=lambda item: _norm_score(item[1], len(item[0])))[0]
            best_sequences.append(best_seq)

        out_len = max(len(s) for s in best_sequences)
        out = torch.full((bsz, out_len), eos_id, dtype=torch.long, device=device)
        for b, seq in enumerate(best_sequences):
            out[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        return out


class ScratchEncoderLID(nn.Module):
    """Model 1B: Token-classification head on the From-Scratch Encoder for word-level LID.

    Optionally fuses character-level representations (`CharCNN` or `CharBiLSTM`) for Ablation 2.
    """

    def __init__(
        self,
        vocab_size: int,
        num_labels: int = 3,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 128,
        pad_idx: int = 0,
        dropout: float = 0.2,
        use_char_features: bool = False,
        char_vocab_size: int = 0,
        char_dim: int = 64,
        char_encoder_type: str = "cnn",
        char_pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.use_char_features = use_char_features
        self.config: Dict[str, object] = {
            "vocab_size": vocab_size,
            "num_labels": num_labels,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "d_ff": d_ff,
            "max_len": max_len,
            "pad_idx": pad_idx,
            "dropout": dropout,
            "use_char_features": use_char_features,
            "char_vocab_size": char_vocab_size,
            "char_dim": char_dim,
            "char_encoder_type": char_encoder_type,
            "char_pad_idx": char_pad_idx,
        }
        self.encoder = ScratchTransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=max_len,
            pad_idx=pad_idx,
            dropout=dropout,
        )
        self.char_fusion: Optional[CharFeatureFusion] = None
        if use_char_features:
            if char_vocab_size <= 0:
                raise ValueError("char_vocab_size must be > 0 when use_char_features=True")
            self.char_fusion = CharFeatureFusion(
                token_dim=d_model,
                char_vocab_size=char_vocab_size,
                char_dim=char_dim,
                encoder_type=char_encoder_type,
                pad_idx=char_pad_idx,
                dropout=dropout,
            )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_labels),
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1 and "char_fusion" not in name:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        input_ids: torch.Tensor,
        char_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        src_mask = make_padding_mask(input_ids, self.pad_idx)
        hidden, attn_maps = self.encoder(input_ids, src_mask=src_mask)
        if self.char_fusion is not None and char_ids is not None:
            hidden = self.char_fusion(hidden, char_ids)
        logits = self.classifier(hidden)

        out: Dict[str, torch.Tensor] = {"logits": logits, "last_attn": attn_maps[-1]}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return out


class ScratchEncoderSentiment(nn.Module):
    """Optional Model 1C: Pooled From-Scratch Encoder baseline for sentence-level sentiment."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int = 3,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_len: int = 128,
        pad_idx: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.config = {
            "vocab_size": vocab_size,
            "num_labels": num_labels,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "d_ff": d_ff,
            "max_len": max_len,
            "pad_idx": pad_idx,
            "dropout": dropout,
        }
        self.encoder = ScratchTransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=max_len,
            pad_idx=pad_idx,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_labels),
        )

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        src_mask = make_padding_mask(input_ids, self.pad_idx)
        hidden, _ = self.encoder(input_ids, src_mask=src_mask)
        valid = (input_ids != self.pad_idx).unsqueeze(-1).float()
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        logits = self.classifier(pooled)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits, labels)
        return out
