"""Tests for Franco-safe preprocessing, normalization, tokenizers, and self-annotated schema."""

from __future__ import annotations

from pathlib import Path
from src.data.loaders import LID_LABELS, SENT_LABELS, load_self_annotated_dataset
from src.data.normalizer import FrancoDialectNormalizer
from src.data.preprocessing import (
    clean_social_text,
    classify_switch_pattern_with_tokens,
    detect_token_script,
    is_franco_token,
    tokenize_social_text,
)
from src.data.tokenizers import CharVocab, ScratchWordVocab

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_franco_digits_and_punctuation_preserved():
    raw = "ana 3ayez 7aga 7elwa gedan!! @omar https://t.co/xyz #egypt_nlp"
    cleaned = clean_social_text(raw)
    assert "3ayez" in cleaned
    assert "7aga" in cleaned
    assert "7elwa" in cleaned
    assert "!" in cleaned
    assert "<URL>" in cleaned
    assert "<USER>" in cleaned


def test_franco_detection_and_english_preservation():
    assert is_franco_token("3ayez") is True
    assert is_franco_token("7aga") is True
    assert is_franco_token("gamda") is True
    assert is_franco_token("movie") is False
    assert is_franco_token("2nd") is False
    assert is_franco_token("3rd") is False
    assert detect_token_script("الموفي") == "ar_translit_en"
    assert detect_token_script("كانت") == "arabic_script"


def test_normalizer_preserves_english_and_normalizes_franco():
    norm = FrancoDialectNormalizer(normalize_english_in_arabic=False)
    res = norm.normalize_text("el movie كانت gamda gedan")
    assert res["normalized_text"] == "ال movie كانت جامدة جدا"
    assert "movie" in res["normalized_tokens"]
    assert len(res["original_tokens"]) == len(res["normalized_tokens"])


def test_switch_pattern_detection():
    # Intra-sentential
    assert classify_switch_pattern_with_tokens(
        ["el", "movie", "كانت", "gamda"], ["AR", "EN", "AR", "AR"]
    ) == "intra_sentential"
    # Inter-sentential across period
    assert classify_switch_pattern_with_tokens(
        ["I", "loved", "it", ".", "كانت", "تجنن"], ["EN", "EN", "EN", "OTHER", "AR", "AR"]
    ) == "inter_sentential"


def test_vocab_roundtrip():
    cv = CharVocab.build(["el movie كانت gamda"])
    ids = cv.encode("gamda", add_bos=True, add_eos=True)
    assert cv.decode(ids) == "gamda"

    wv = ScratchWordVocab.build([["el", "movie", "gamda"]])
    enc = wv.encode_tokens(["el", "unknown_word"])
    assert enc[1] == wv.unk_id


def test_self_annotated_dataset_schema_compliance():
    recs = load_self_annotated_dataset(PROJECT_ROOT / "data" / "self_annotated" / "sample_gold.jsonl")
    assert len(recs) == 200
    sent_counts = {s: 0 for s in SENT_LABELS}
    total_tokens = 0
    for r in recs:
        assert len(r["tokens"]) == len(r["lid_labels"]) > 0
        total_tokens += len(r["tokens"])
        assert r["sentiment"] in SENT_LABELS
        sent_counts[r["sentiment"]] += 1
        for lbl in r["lid_labels"]:
            assert lbl in LID_LABELS
    assert total_tokens == 2203
    assert all(sent_counts[s] > 0 for s in SENT_LABELS)
    assert sum(sent_counts.values()) == 200
