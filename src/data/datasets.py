"""PyTorch Dataset classes and DataCollators for Models 1, 2, 3, and Ablations 1 & 2.

Includes:
- `Seq2SeqNormDataset`: character-level Franco -> Arabic seq2seq pairs for Model 1 Encoder-Decoder.
- `ScratchLIDDataset`: word-level token IDs + char-level matrices `(L, W_char)` for Model 1 Encoder LID.
- `PretrainedLIDDataset`: HuggingFace subword tokenization with proper first-subword label alignment
  (`-100` on continuation subwords & special tokens) PLUS aligned char-level word matrices for Ablation 2.
- `PretrainedSentimentDataset`: HuggingFace sentence tokenization + aligned char-level matrices for Ablation 2.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import torch
from torch.utils.data import Dataset

from src.data.tokenizers import CharVocab, ScratchWordVocab, encode_word_chars


class Seq2SeqNormDataset(Dataset):
    """Character-level seq2seq dataset for Model 1 Franco/Arabizi -> Arabic normalization."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        src_vocab: CharVocab,
        tgt_vocab: CharVocab,
        max_src_len: int = 96,
        max_tgt_len: int = 96,
    ) -> None:
        self.records = list(records)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        src_ids = self.src_vocab.encode(rec["source"], add_bos=True, add_eos=True, max_len=self.max_src_len)
        tgt_ids = self.tgt_vocab.encode(rec["target"], add_bos=True, add_eos=True, max_len=self.max_tgt_len)
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "source_text": rec["source"],
            "target_text": rec["target"],
        }


def collate_seq2seq(batch: List[Dict[str, Any]], src_pad_id: int, tgt_pad_id: int) -> Dict[str, Any]:
    max_src = max(len(x["src_ids"]) for x in batch)
    max_tgt = max(len(x["tgt_ids"]) for x in batch)
    bsz = len(batch)

    src_tensor = torch.full((bsz, max_src), src_pad_id, dtype=torch.long)
    tgt_tensor = torch.full((bsz, max_tgt), tgt_pad_id, dtype=torch.long)

    for i, item in enumerate(batch):
        s = item["src_ids"]
        t = item["tgt_ids"]
        src_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_tensor[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    return {
        "src_ids": src_tensor,
        "tgt_in": tgt_tensor[:, :-1],
        "tgt_out": tgt_tensor[:, 1:],
        "source_texts": [x["source_text"] for x in batch],
        "target_texts": [x["target_text"] for x in batch],
    }


class ScratchLIDDataset(Dataset):
    """Word-level LID dataset for Model 1 From-Scratch Encoder (+ optional CharCNN/CharBiLSTM)."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        word_vocab: ScratchWordVocab,
        char_vocab: CharVocab,
        max_len: int = 128,
        max_word_chars: int = 16,
    ) -> None:
        self.records = list(records)
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.max_len = max_len
        self.max_word_chars = max_word_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        tokens = rec["tokens"][: self.max_len]
        label_ids = rec["label_ids"][: self.max_len]
        word_ids = self.word_vocab.encode_tokens(tokens, max_len=self.max_len)
        char_ids = encode_word_chars(tokens, self.char_vocab, max_word_chars=self.max_word_chars)
        return {
            "input_ids": word_ids,
            "char_ids": char_ids,
            "labels": label_ids,
            "tokens": tokens,
            "raw_scripts": rec.get("raw_scripts", ["unknown"] * len(tokens))[: self.max_len],
            "switch_type": rec.get("switch_type", "unknown"),
        }


def collate_scratch_lid(batch: List[Dict[str, Any]], pad_id: int, char_pad_id: int) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    max_chars = len(batch[0]["char_ids"][0]) if batch and batch[0]["char_ids"] else 16
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    char_ids = torch.full((bsz, max_len, max_chars), char_pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        char_ids[i, :L, :] = torch.tensor(item["char_ids"], dtype=torch.long)
        labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        attention_mask[i, :L] = 1

    return {
        "input_ids": input_ids,
        "char_ids": char_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "tokens": [x["tokens"] for x in batch],
        "raw_scripts": [x["raw_scripts"] for x in batch],
        "switch_types": [x["switch_type"] for x in batch],
    }


class PretrainedLIDDataset(Dataset):
    """Subword-aligned token-classification dataset for MARBERTv2, XLM-R-large, and Model 3.

    Aligns word-level labels cleanly:
      - First subword of each word receives the true LID label ID.
      - Subsequent subwords of the same word and special tokens receive `-100` (ignored in loss).
      - Also builds an aligned character-ID tensor `(L_subword, max_word_chars)` for Ablation 2!
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        char_vocab: Optional[CharVocab] = None,
        max_len: int = 128,
        max_word_chars: int = 16,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.char_vocab = char_vocab
        self.max_len = max_len
        self.max_word_chars = max_word_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        tokens = rec["tokens"]
        word_labels = rec["label_ids"]

        enc = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
        )
        word_ids = enc.word_ids()

        aligned_labels: List[int] = []
        aligned_word_indices: List[int] = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                aligned_labels.append(-100)
                aligned_word_indices.append(-1)
            elif wid != prev_wid:
                aligned_labels.append(word_labels[wid] if wid < len(word_labels) else -100)
                aligned_word_indices.append(wid)
            else:
                aligned_labels.append(-100)
                aligned_word_indices.append(-1)
            prev_wid = wid

        item: Dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": aligned_labels,
            "word_indices": aligned_word_indices,
            "tokens": tokens,
            "raw_scripts": rec.get("raw_scripts", ["unknown"] * len(tokens)),
            "switch_type": rec.get("switch_type", "unknown"),
        }

        if self.char_vocab is not None:
            pad_char_row = [self.char_vocab.pad_id] * self.max_word_chars
            word_char_mat = encode_word_chars(tokens, self.char_vocab, self.max_word_chars)
            subword_chars: List[List[int]] = []
            for wid in word_ids:
                if wid is None or wid >= len(word_char_mat):
                    subword_chars.append(pad_char_row)
                else:
                    subword_chars.append(word_char_mat[wid])
            item["char_ids"] = subword_chars

        return item


def collate_pretrained_lid(batch: List[Dict[str, Any]], pad_token_id: int, char_pad_id: int = 0) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    has_chars = "char_ids" in batch[0]
    max_chars = len(batch[0]["char_ids"][0]) if has_chars else 16

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    char_ids = torch.full((bsz, max_len, max_chars), char_pad_id, dtype=torch.long) if has_chars else None

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        if has_chars and char_ids is not None:
            char_ids[i, :L, :] = torch.tensor(item["char_ids"], dtype=torch.long)

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "word_indices": [x["word_indices"] for x in batch],
        "tokens": [x["tokens"] for x in batch],
        "raw_scripts": [x["raw_scripts"] for x in batch],
        "switch_types": [x["switch_type"] for x in batch],
    }
    if char_ids is not None:
        out["char_ids"] = char_ids
    return out


class PretrainedSentimentDataset(Dataset):
    """Sentence-level 3-class sentiment dataset for MARBERTv2, XLM-R-large, and Model 3."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        char_vocab: Optional[CharVocab] = None,
        max_len: int = 128,
        max_word_chars: int = 16,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.char_vocab = char_vocab
        self.max_len = max_len
        self.max_word_chars = max_word_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        text = rec["text"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
        )
        item: Dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": int(rec["label_id"]),
            "text": text,
            "dialect": rec.get("dialect", "unknown"),
        }
        if self.char_vocab is not None:
            sub_tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"])
            cleaned_subs = [t.lstrip("▁#") if isinstance(t, str) else "" for t in sub_tokens]
            item["char_ids"] = encode_word_chars(cleaned_subs, self.char_vocab, self.max_word_chars)
        return item


def collate_pretrained_sentiment(batch: List[Dict[str, Any]], pad_token_id: int, char_pad_id: int = 0) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    has_chars = "char_ids" in batch[0]
    max_chars = len(batch[0]["char_ids"][0]) if has_chars else 16

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    char_ids = torch.full((bsz, max_len, max_chars), char_pad_id, dtype=torch.long) if has_chars else None

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        if has_chars and char_ids is not None:
            char_ids[i, :L, :] = torch.tensor(item["char_ids"], dtype=torch.long)

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "texts": [x["text"] for x in batch],
        "dialects": [x["dialect"] for x in batch],
    }
    if char_ids is not None:
        out["char_ids"] = char_ids
    return out
