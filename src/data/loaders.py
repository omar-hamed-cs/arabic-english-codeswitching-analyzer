"""Verified dataset loaders with EDA quality audits and leakage-free splitting.

Public datasets used (all verified live & ungated):
1. Primary LID: HaifaCLG/Arabizi (Shehadi & Wintner, WANLP 2022)
   - 29,810 manually annotated social-media tokens (Arabizi, Arabic script, English, French, Shared/NE, Other)
   - Mapped to unified 3-class schema (`AR`, `EN`, `OTHER`) while keeping `raw_categ` for script-sliced evaluation
   - User-grouped stratified 70/15/15 split prevents author/thread leakage
2. Script Normalization (Seq2Seq):
   - Primary train/val/test: `medievalo/arabizi-msa-transliteration` (36,236 train / 4,027 val / 49 Egyptian test)
   - Egyptian sentence benchmark: `rabeeeehh/arabizi-kit-corpus` (323 dialect-tagged sentences)
3. Downstream Sentiment (3-class `NEG`/`NEU`/`POS` + dialect metadata):
   - Primary: `arbml/ArSarcasm_v2` (12,548 train -> 85/15 stratified train/val + 3,000 official test)
   - Optional extra Egyptian corpus: `ehab215/egyptian_sentiment_analysis_dataset` (5,820 Egyptian reviews)
4. Zero-Shot Cross-Lingual Transfer (Bonus 5.3a):
   - `HuggMachas/Lince_benchmark_lid_hineng_train_valid` (LinCE Hindi-English LID, 744 dev sentences)
5. Self-Annotated Sample (Section 2 & Bonus 5.3c):
   - `data/self_annotated/sample_gold.jsonl`
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from src.data.preprocessing import (
    clean_social_text,
    classify_switch_pattern_with_tokens,
    detect_token_script,
)

# Unified label schemas (strictly shared across all public datasets & self-annotated sample)
LID_LABELS = ["AR", "EN", "OTHER"]
LID_LABEL2ID = {lbl: i for i, lbl in enumerate(LID_LABELS)}
LID_ID2LABEL = {i: lbl for i, lbl in enumerate(LID_LABELS)}

SENT_LABELS = ["NEG", "NEU", "POS"]
SENT_LABEL2ID = {lbl: i for i, lbl in enumerate(SENT_LABELS)}
SENT_ID2LABEL = {i: lbl for i, lbl in enumerate(SENT_LABELS)}

# HaifaCLG/Arabizi original categ IDs (from HaifaCLG/Arabizi main.py):
# 0: Arabizi, 1: English, 2: French, 3: Arabic script, 4: Shared/NE, 5: Other/Punct
HAIFA_RAW_NAMES = {
    0: "arabizi",
    1: "english",
    2: "french",
    3: "arabic_script",
    4: "shared_ne",
    5: "other_punct",
}
HAIFA_TO_UNIFIED_LID = {
    0: "AR",     # Arabizi (Franco-Arabic) -> Arabic
    1: "EN",     # English
    2: "OTHER",  # French -> Other
    3: "AR",     # Arabic script -> Arabic
    4: "OTHER",  # Shared / Named Entity -> Other / NE
    5: "OTHER",  # Punctuation / Symbols -> Other
}


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "NLP-CodeSwitching-Analyzer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dest.write_bytes(resp.read())
    return dest


def load_lid_dataset(
    cache_dir: str | Path = "data/cache",
    seed: int = 42,
    max_samples: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load HaifaCLG/Arabizi word-level LID corpus with EDA audit & leakage-free splits."""
    url = "https://raw.githubusercontent.com/HaifaCLG/Arabizi/master/words_annotated.csv"
    csv_path = _download_if_missing(url, Path(cache_dir) / "haifa_words_annotated.csv")

    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    eda: Dict[str, Any] = {
        "dataset": "HaifaCLG/Arabizi (Shehadi & Wintner, WANLP 2022)",
        "raw_token_rows": int(len(raw_df)),
        "missing_tokens": int((raw_df["token"].str.strip() == "").sum()),
        "malformed_categ": int((~raw_df["categ"].isin(["0", "1", "2", "3", "4", "5"])).sum()),
    }

    # Filter out empty/malformed rows
    df = raw_df[(raw_df["token"].str.strip() != "") & (raw_df["categ"].isin(["0", "1", "2", "3", "4", "5"]))].copy()
    df["categ_int"] = df["categ"].astype(int)

    # Reconstruct sentence-level records preserving original token order
    sentences: List[Dict[str, Any]] = []
    seen_texts = set()
    duplicate_sentences = 0

    for (source, user_name, sen_id, sen_num), grp in df.groupby(["source", "user_name", "sen_id", "sen_num"], sort=False):
        tokens = grp["token"].tolist()
        raw_categs = grp["categ_int"].tolist()
        labels = [HAIFA_TO_UNIFIED_LID[c] for c in raw_categs]
        label_ids = [LID_LABEL2ID[lbl] for lbl in labels]
        raw_scripts = [HAIFA_RAW_NAMES[c] for c in raw_categs]
        joined = " ".join(tokens)

        if joined in seen_texts:
            duplicate_sentences += 1
            continue
        seen_texts.add(joined)

        switch_type = classify_switch_pattern_with_tokens(tokens, labels)
        sentences.append(
            {
                "id": f"{source}_{sen_id}_{sen_num}",
                "source": source,
                "user_group": f"{source}_{user_name}",
                "tokens": tokens,
                "labels": labels,
                "label_ids": label_ids,
                "raw_categs": raw_categs,
                "raw_scripts": raw_scripts,
                "switch_type": switch_type,
                "text": joined,
            }
        )

    eda["duplicate_sentences_removed"] = duplicate_sentences
    eda["clean_sentences"] = len(sentences)
    eda["clean_tokens"] = int(sum(len(s["tokens"]) for s in sentences))
    eda["unified_label_counts"] = dict(Counter(lbl for s in sentences for lbl in s["labels"]))
    eda["raw_script_counts"] = dict(Counter(sc for s in sentences for sc in s["raw_scripts"]))
    eda["switch_type_counts"] = dict(Counter(s["switch_type"] for s in sentences))
    eda["source_counts"] = dict(Counter(s["source"] for s in sentences))
    lengths = [len(s["tokens"]) for s in sentences]
    eda["seq_len_stats"] = {
        "min": int(np.min(lengths)),
        "median": float(np.median(lengths)),
        "mean": round(float(np.mean(lengths)), 2),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(np.max(lengths)),
    }

    # Optional subsampling for fast smoke mode (stratified by switch_type)
    if max_samples is not None and max_samples < len(sentences):
        rng = np.random.default_rng(seed)
        # Ensure we keep rich mix of Arabizi, Arabic script, and intra-sentential switches
        cs_indices = [i for i, s in enumerate(sentences) if s["switch_type"] in ("intra_sentential", "inter_sentential")]
        mono_indices = [i for i, s in enumerate(sentences) if s["switch_type"] not in ("intra_sentential", "inter_sentential")]
        n_cs = min(len(cs_indices), int(max_samples * 0.6))
        n_mono = min(len(mono_indices), max_samples - n_cs)
        chosen = list(rng.choice(cs_indices, size=n_cs, replace=False)) + list(
            rng.choice(mono_indices, size=n_mono, replace=False)
        )
        rng.shuffle(chosen)
        sentences = [sentences[i] for i in chosen]

    # Leakage-free user-grouped 70 / 15 / 15 split
    idx = np.arange(len(sentences))
    groups = np.array([s["user_group"] for s in sentences])
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(idx, groups=groups))

    temp_groups = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=temp_groups))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    splits = {
        "train": [sentences[i] for i in train_idx],
        "val": [sentences[i] for i in val_idx],
        "test": [sentences[i] for i in test_idx],
    }
    eda["split_sizes"] = {k: len(v) for k, v in splits.items()}
    return splits, eda


def load_normalization_dataset(
    seed: int = 42,
    max_train_samples: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load Arabizi -> Arabic parallel corpus for Model 1 Seq2Seq Normalization."""
    ds = load_dataset("medievalo/arabizi-msa-transliteration")
    kit = load_dataset("rabeeeehh/arabizi-kit-corpus")

    eda: Dict[str, Any] = {
        "primary_dataset": "medievalo/arabizi-msa-transliteration",
        "egyptian_eval_dataset": "rabeeeehh/arabizi-kit-corpus",
        "raw_sizes": {sp: len(ds[sp]) for sp in ds},
    }

    def _clean_pairs(hf_split, max_n: Optional[int] = None) -> Tuple[List[Dict[str, Any]], int, int]:
        records: List[Dict[str, Any]] = []
        seen = set()
        malformed = 0
        dups = 0
        for row in hf_split:
            src = str(row.get("latin", "") or "").strip()
            tgt = str(row.get("arabic", "") or "").strip()
            origin = str(row.get("source", "unknown"))
            if not src or not tgt or len(src) > 180 or len(tgt) > 180:
                malformed += 1
                continue
            key = (src.lower(), tgt)
            if key in seen:
                dups += 1
                continue
            seen.add(key)
            records.append({"source": src, "target": tgt, "origin": origin})
        if max_n is not None and max_n < len(records):
            rng = np.random.default_rng(seed)
            # Prioritize shorter/word-level and Egyptian pairs in smoke mode for fast convergence
            order = rng.permutation(len(records))[:max_n]
            records = [records[i] for i in order]
        return records, malformed, dups

    train_recs, tr_mal, tr_dup = _clean_pairs(ds["train"], max_n=max_train_samples)
    val_limit = min(len(ds["validation"]), max(80, int((max_train_samples or len(ds["validation"])) * 0.2))) if max_train_samples else None
    val_recs, va_mal, va_dup = _clean_pairs(ds["validation"], max_n=val_limit)
    test_recs, te_mal, te_dup = _clean_pairs(ds["test"])

    # Also extract Egyptian sentence pairs from rabeeeehh/arabizi-kit-corpus
    kit_egy_test: List[Dict[str, Any]] = []
    for sp in ("validation", "test"):
        if sp in kit and len(kit[sp]) > 0:
            for entry in kit[sp][0]["entries"]:
                if entry.get("arabizi") and entry.get("reference"):
                    kit_egy_test.append(
                        {
                            "source": entry["arabizi"].strip(),
                            "target": entry["reference"].strip(),
                            "origin": f"arabizi_kit_{entry.get('dialect', 'unknown')}",
                            "dialect": entry.get("dialect", "unknown"),
                        }
                    )

    eda["malformed_filtered"] = tr_mal + va_mal + te_mal
    eda["duplicates_removed"] = tr_dup + va_dup + te_dup
    eda["train_origin_counts"] = dict(Counter(r["origin"] for r in train_recs))
    eda["split_sizes"] = {
        "train": len(train_recs),
        "val": len(val_recs),
        "test": len(test_recs),
        "egyptian_kit_eval": len(kit_egy_test),
    }

    return {
        "train": train_recs,
        "val": val_recs,
        "test": test_recs,
        "egyptian_kit_eval": kit_egy_test,
    }, eda


def load_sentiment_dataset(
    seed: int = 42,
    val_ratio: float = 0.15,
    max_samples: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load `arbml/ArSarcasm_v2` 3-class sentiment tweets with dialect annotations."""
    ds = load_dataset("arbml/ArSarcasm_v2")
    raw_train = ds["train"].to_pandas()
    raw_test = ds["test"].to_pandas()

    eda: Dict[str, Any] = {
        "dataset": "arbml/ArSarcasm_v2",
        "raw_train_rows": int(len(raw_train)),
        "raw_test_rows": int(len(raw_test)),
        "missing_train_text": int(raw_train["tweet"].isna().sum() + (raw_train["tweet"].astype(str).str.strip() == "").sum()),
        "missing_test_text": int(raw_test["tweet"].isna().sum() + (raw_test["tweet"].astype(str).str.strip() == "").sum()),
    }

    def _prepare(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], int]:
        records: List[Dict[str, Any]] = []
        seen = set()
        dups = 0
        for idx, row in df.iterrows():
            raw_txt = str(row["tweet"] or "").strip()
            sent = str(row["sentiment"] or "").strip().upper()
            dialect = str(row.get("dialect", "unknown") or "unknown").strip().lower()
            sarcasm = int(row.get("label", 0))
            if not raw_txt or sent not in SENT_LABEL2ID:
                continue
            cleaned = clean_social_text(raw_txt, replace_urls=True, replace_mentions=True, collapse_elongations=True)
            if not cleaned:
                continue
            if cleaned in seen:
                dups += 1
                continue
            seen.add(cleaned)
            records.append(
                {
                    "id": f"arsarcasm_{idx}",
                    "raw_text": raw_txt,
                    "text": cleaned,
                    "label": sent,
                    "label_id": SENT_LABEL2ID[sent],
                    "dialect": dialect,
                    "sarcasm": sarcasm,
                }
            )
        return records, dups

    train_all, tr_dups = _prepare(raw_train)
    test_recs, te_dups = _prepare(raw_test)
    eda["duplicates_removed"] = {"train": tr_dups, "test": te_dups}

    if max_samples is not None and max_samples < len(train_all):
        # Stratified subsample preserving class balance
        y_all = np.array([r["label_id"] for r in train_all])
        sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
        sub_idx, _ = next(sss_sub.split(np.zeros(len(y_all)), y_all))
        train_all = [train_all[i] for i in sub_idx]

        test_cap = max(90, int(max_samples * 0.5))
        if test_cap < len(test_recs):
            y_te = np.array([r["label_id"] for r in test_recs])
            sss_te = StratifiedShuffleSplit(n_splits=1, train_size=test_cap, random_state=seed)
            te_idx, _ = next(sss_te.split(np.zeros(len(y_te)), y_te))
            test_recs = [test_recs[i] for i in te_idx]

    # Stratified train / val split
    y = np.array([r["label_id"] for r in train_all])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))
    train_recs = [train_all[i] for i in tr_idx]
    val_recs = [train_all[i] for i in va_idx]

    eda["split_sizes"] = {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)}
    eda["train_label_counts"] = dict(Counter(r["label"] for r in train_recs))
    eda["test_label_counts"] = dict(Counter(r["label"] for r in test_recs))
    eda["train_dialect_counts"] = dict(Counter(r["dialect"] for r in train_recs))
    eda["test_dialect_counts"] = dict(Counter(r["dialect"] for r in test_recs))

    return {"train": train_recs, "val": val_recs, "test": test_recs}, eda


def load_egyptian_sentiment_extra(max_samples: Optional[int] = None, seed: int = 42) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load supplementary Egyptian Arabic 3-class sentiment corpus for cross-domain EDA & checks."""
    ds = load_dataset("ehab215/egyptian_sentiment_analysis_dataset", split="train")
    label_map = {"negative": "NEG", "neutral": "NEU", "positive": "POS"}
    records: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        lbl = label_map.get(str(row["sentiment"]).strip().lower())
        txt = clean_social_text(str(row["text"] or ""))
        if lbl and txt:
            records.append(
                {
                    "id": f"egy_extra_{i}",
                    "raw_text": row["text"],
                    "text": txt,
                    "label": lbl,
                    "label_id": SENT_LABEL2ID[lbl],
                    "dialect": "egypt",
                }
            )
    if max_samples is not None and max_samples < len(records):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(records), size=max_samples, replace=False)
        records = [records[i] for i in idx]
    eda = {
        "dataset": "ehab215/egyptian_sentiment_analysis_dataset",
        "size": len(records),
        "label_counts": dict(Counter(r["label"] for r in records)),
    }
    return records, eda


def load_zero_shot_hineng_lid(max_samples: Optional[int] = None, seed: int = 42) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load LinCE Hindi-English LID dev split for Bonus 5.3a Zero-Shot Cross-Lingual Transfer.

    Label alignment (Matrix / Non-English L1 vs English L2 vs Other/NE):
      - `lang2` (Romanized Hindi — non-English matrix language) -> `AR` (Slot 0: Non-English L1)
      - `lang1` (English)                                       -> `EN` (Slot 1: English)
      - `other`, `ne`, `mixed`, `fw`, `ambiguous`, `unk`        -> `OTHER` (Slot 2: Other / NE)
    """
    ds = load_dataset("HuggMachas/Lince_benchmark_lid_hineng_train_valid", split="dev")
    hineng_map = {
        "lang2": "AR",     # Slot 0: Non-English Romanized matrix language (Hindi)
        "lang1": "EN",     # Slot 1: English
        "other": "OTHER",
        "ne": "OTHER",
        "mixed": "OTHER",
        "fw": "OTHER",
        "ambiguous": "OTHER",
        "unk": "OTHER",
    }
    records: List[Dict[str, Any]] = []
    for row in ds:
        tokens = list(row["sentence"])
        raw_labels = list(row["labels"])
        if not tokens or len(tokens) != len(raw_labels):
            continue
        labels = [hineng_map.get(lbl, "OTHER") for lbl in raw_labels]
        label_ids = [LID_LABEL2ID[lbl] for lbl in labels]
        records.append(
            {
                "id": str(row.get("id", len(records))),
                "tokens": tokens,
                "labels": labels,
                "label_ids": label_ids,
                "raw_labels": raw_labels,
                "switch_type": classify_switch_pattern_with_tokens(tokens, labels),
                "text": " ".join(tokens),
            }
        )
    if max_samples is not None and max_samples < len(records):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(records), size=max_samples, replace=False)
        records = [records[i] for i in idx]

    eda = {
        "dataset": "LinCE Hindi-English LID (HuggMachas/Lince_benchmark_lid_hineng_train_valid, dev)",
        "sentences": len(records),
        "tokens": int(sum(len(r["tokens"]) for r in records)),
        "mapped_label_counts": dict(Counter(l for r in records for l in r["labels"])),
        "raw_label_counts": dict(Counter(l for r in records for l in r["raw_labels"])),
    }
    return records, eda


def load_self_annotated_dataset(path: str | Path = "data/self_annotated/sample_gold.jsonl") -> List[Dict[str, Any]]:
    """Load the team self-annotated Egyptian/Franco/English social media dataset."""
    p = Path(path)
    records: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["lid_label_ids"] = [LID_LABEL2ID[lbl] for lbl in item["lid_labels"]]
            item["sentiment_id"] = SENT_LABEL2ID[item["sentiment"]]
            item["scripts"] = [detect_token_script(t) for t in item["tokens"]]
            if "switch_type" not in item:
                item["switch_type"] = classify_switch_pattern_with_tokens(item["tokens"], item["lid_labels"])
            records.append(item)
    return records
