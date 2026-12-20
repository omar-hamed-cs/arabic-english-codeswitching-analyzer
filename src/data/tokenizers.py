"""Tokenizers and vocabularies for Model 1 (scratch) and Models 2 & 3 (pretrained).

- `CharVocab`: Character vocabulary with `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>` for:
  (a) Model 1 From-Scratch Encoder-Decoder Seq2Seq Franco normalization
  (b) Ablation 2 CharCNN / CharBiLSTM character-level word representations
- `ScratchVocab`: Word/subword vocabulary with `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>` for
  Model 1 From-Scratch Encoder LID (optionally backed by Hugging Face `tokenizers` BPE).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


class CharVocab:
    """Character-level vocabulary for Seq2Seq transliteration and CharCNN/CharBiLSTM."""

    def __init__(self, tokens: Optional[Sequence[str]] = None) -> None:
        self.itos: List[str] = list(SPECIAL_TOKENS)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        if tokens:
            for ch in tokens:
                self.add_char(ch)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def add_char(self, ch: str) -> int:
        if ch not in self.stoi:
            self.stoi[ch] = len(self.itos)
            self.itos.append(ch)
        return self.stoi[ch]

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1) -> "CharVocab":
        counts: Counter = Counter()
        for t in texts:
            counts.update(list(str(t)))
        vocab = cls()
        for ch, freq in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if freq >= min_freq:
                vocab.add_char(ch)
        return vocab

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, max_len: Optional[int] = None) -> List[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in str(text)]
        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            ids = ids[: max(0, max_len - reserve)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        chars: List[str] = []
        for idx in ids:
            if idx == self.eos_id and skip_special:
                break
            tok = self.itos[idx] if 0 <= idx < len(self.itos) else UNK_TOKEN
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            chars.append(tok)
        return "".join(chars)

    def to_dict(self) -> Dict[str, object]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CharVocab":
        v = cls()
        v.itos = list(data["itos"])
        v.stoi = {tok: i for i, tok in enumerate(v.itos)}
        return v

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class ScratchWordVocab:
    """Word-level vocabulary with `<PAD>` and `<UNK>` for Model 1 From-Scratch Encoder LID."""

    def __init__(self, tokens: Optional[Sequence[str]] = None) -> None:
        self.itos: List[str] = list(SPECIAL_TOKENS)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        if tokens:
            for tok in tokens:
                self.add_token(tok)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def add_token(self, tok: str) -> int:
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
        return self.stoi[tok]

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], min_freq: int = 1, max_size: int = 25000, lowercase_latin: bool = True) -> "ScratchWordVocab":
        counts: Counter = Counter()
        for toks in token_lists:
            for t in toks:
                key = t.lower() if lowercase_latin else t
                counts[key] += 1
        vocab = cls()
        for tok, freq in counts.most_common(max_size):
            if freq >= min_freq:
                vocab.add_token(tok)
        return vocab

    def encode_tokens(self, tokens: Sequence[str], max_len: Optional[int] = None, lowercase_latin: bool = True) -> List[int]:
        if max_len is not None:
            tokens = tokens[:max_len]
        return [self.stoi.get(t.lower() if lowercase_latin else t, self.unk_id) for t in tokens]

    def to_dict(self) -> Dict[str, object]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ScratchWordVocab":
        v = cls()
        v.itos = list(data["itos"])
        v.stoi = {tok: i for i, tok in enumerate(v.itos)}
        return v

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ScratchWordVocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def encode_word_chars(tokens: Sequence[str], char_vocab: CharVocab, max_word_chars: int = 16) -> List[List[int]]:
    """Encode each token in a sequence into a fixed-width list of character IDs."""
    matrix: List[List[int]] = []
    for tok in tokens:
        cids = char_vocab.encode(tok, add_bos=False, add_eos=False, max_len=max_word_chars)
        if len(cids) < max_word_chars:
            cids = cids + [char_vocab.pad_id] * (max_word_chars - len(cids))
        matrix.append(cids)
    return matrix
