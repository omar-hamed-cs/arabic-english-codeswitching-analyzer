"""Import Team Multi-Tab Excel (.xlsx) or CSV Annotations into `data/self_annotated/` + Run 5-Annotator IAA.

Supports three annotation file layouts automatically:

1. MULTI-TAB EXCEL WORKBOOK (`.xlsx`, e.g., tabs `Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`):
   - Automatically skips helper tabs (`Instructions`, `Guidelines`, `README`, `Template`, `Summary`)
   - Each annotator tab contains columns such as: `id`, `source`, `text`, `token_count`, `lid`, `sentiment`

2. WIDE CSV/XLSX FORMAT (1 row per sentence, N annotators side-by-side):
   - Columns: `id`, `text`, `<name>_lid`, `<name>_sentiment`, ...

3. LONG / STACKED CSV/XLSX FORMAT (multiple rows per sentence with an `annotator` column):
   - Columns: `id`, `annotator`, `text`, `lid_labels` (or `lid`), `sentiment`

Supported LID encodings:
  - Full tags: `"AR EN OTHER"` (plus `Arabic`, `Arabizi`, `Franco`, `English`, `NE`, `Punct`)
  - Single-letter shorthand: `"a e o"` (`a` -> `AR`, `e` -> `EN`, `o` -> `OTHER`, case-insensitive)
  - Inline token/label pairs: `"el/AR movie/EN كانت/AR"` or `"el/a movie/e كانت/a"`

Supported Sentiment encodings:
  - `POS`/`Positive`/`p`/`+1`, `NEG`/`Negative`/`n`/`-1`, `NEU`/`Neutral`/`u`/`0`

Usage:
  python3 scripts/import_google_sheet_annotations.py --input data/self_annotated/team_annotation_sheet.xlsx --replace-existing
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalizer import FrancoDialectNormalizer
from src.data.preprocessing import (
    classify_switch_pattern_with_tokens,
    detect_token_script,
    tokenize_social_text,
)
from src.evaluation.iaa import compute_iaa_report

SKIP_SHEET_NAMES = {"instructions", "instruction", "guidelines", "readme", "overview", "summary", "template", "notes"}

LID_SYNONYMS: Dict[str, str] = {
    "a": "AR", "ar": "AR", "arabic": "AR", "arabizi": "AR", "franco": "AR", "egy": "AR", "egyptian": "AR", "msa": "AR", "lang1": "AR",
    "e": "EN", "en": "EN", "eng": "EN", "english": "EN", "lang2": "EN",
    "o": "OTHER", "other": "OTHER", "ne": "OTHER", "named_entity": "OTHER", "entity": "OTHER",
    "punct": "OTHER", "punctuation": "OTHER", "shared": "OTHER", "mixed": "OTHER", "fw": "OTHER", "french": "OTHER", "fr": "OTHER",
}

SENT_SYNONYMS: Dict[str, str] = {
    "neg": "NEG", "negative": "NEG", "n": "NEG", "-1": "NEG", "bad": "NEG",
    "neu": "NEU", "neutral": "NEU", "u": "NEU", "0": "NEU", "mixed": "NEU", "obj": "NEU",
    "pos": "POS", "positive": "POS", "p": "POS", "+1": "POS", "1": "POS", "good": "POS",
}


def canonicalize_lid(raw: str) -> Optional[str]:
    key = str(raw or "").strip().lower()
    return LID_SYNONYMS.get(key)


def canonicalize_sentiment(raw: str) -> Optional[str]:
    key = str(raw or "").strip().lower()
    return SENT_SYNONYMS.get(key)


def parse_tokens_and_lid(text: str, raw_lid: str) -> Tuple[List[str], List[str], Optional[str]]:
    """Parse token list and canonical LID label list from space-separated tags (`AR EN OTHER` or `a e o`) or inline `tok/LBL`."""
    raw_lid = str(raw_lid or "").strip()
    text = str(text or "").strip()
    if not raw_lid:
        return tokenize_social_text(text), [], "empty lid_labels"

    parts = raw_lid.split()
    # Check inline token/LABEL or token:LABEL format (e.g., "el/AR movie/EN كانت/AR" or "el/a movie/e")
    inline_tokens: List[str] = []
    inline_labels: List[str] = []
    inline_hits = 0
    for p in parts:
        m = re.match(r"^(.+?)[/:]([A-Za-z_]+)$", p)
        if m and canonicalize_lid(m.group(2)) is not None:
            inline_tokens.append(m.group(1))
            inline_labels.append(canonicalize_lid(m.group(2)))  # type: ignore[arg-type]
            inline_hits += 1

    if inline_hits == len(parts) and inline_hits > 0:
        return inline_tokens, inline_labels, None

    # Otherwise space-separated label list matching tokenized text (whitespace split first, then social tokenizer)
    labels: List[str] = []
    for p in parts:
        lbl = canonicalize_lid(p)
        if lbl is None:
            return tokenize_social_text(text), [], f"unrecognized LID tag '{p}'"
        labels.append(lbl)

    ws_tokens = text.split()
    if len(ws_tokens) == len(labels):
        return ws_tokens, labels, None

    soc_tokens = tokenize_social_text(text)
    if len(soc_tokens) == len(labels):
        return soc_tokens, labels, None

    return soc_tokens, labels, f"token/label count mismatch (ws_tokens={len(ws_tokens)}, soc_tokens={len(soc_tokens)}, labels={len(labels)})"


def detect_sheet_format(df: pd.DataFrame) -> Tuple[str, List[Tuple[str, str, str]]]:
    """Auto-detect 'long' vs 'wide' DataFrame format."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    if "annotator" in cols_lower and any(k in cols_lower for k in ("sentiment", "sent", "lid_labels", "lid")):
        return "long", []

    lid_cols: Dict[str, str] = {}
    sent_cols: Dict[str, str] = {}
    for col in df.columns:
        low = col.lower().strip()
        m_lid = re.match(r"^(.+?)(?:_lid|_lid_labels|_tags)$", low)
        m_sent = re.match(r"^(.+?)(?:_sentiment|_sent|_polarity)$", low)
        if m_lid and m_lid.group(1) != "gold":
            lid_cols[m_lid.group(1)] = col
        if m_sent and m_sent.group(1) != "gold":
            sent_cols[m_sent.group(1)] = col

    prefixes = sorted(set(lid_cols.keys()) | set(sent_cols.keys()))
    pairs = [(p, lid_cols.get(p, ""), sent_cols.get(p, "")) for p in prefixes]
    if pairs:
        return "wide", pairs

    raise ValueError(
        "Could not auto-detect annotation sheet layout. Expected multi-tab .xlsx, long format (`annotator` column), "
        "or wide format (`<name>_lid` & `<name>_sentiment` columns)."
    )


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "unnamed"


def _majority_vote(votes: List[str]) -> Tuple[str, bool]:
    counts = Counter(votes).most_common()
    is_tie = len(counts) > 1 and counts[0][1] == counts[1][1]
    return counts[0][0], is_tie


def _load_dataframe_from_input(input_path: Path) -> Tuple[pd.DataFrame, Optional[str]]:
    """Load `.csv` or `.xlsx` (auto-stacking multi-tab annotator workbooks into long format)."""
    if input_path.suffix.lower() in (".xlsx", ".xls"):
        sheets: Dict[str, pd.DataFrame] = pd.read_excel(input_path, sheet_name=None, dtype=str, keep_default_na=False)
        annotator_frames: List[pd.DataFrame] = []
        tab_names: List[str] = []

        for sheet_name, sdf in sheets.items():
            if sheet_name.strip().lower() in SKIP_SHEET_NAMES:
                continue
            # Clean empty rows and unnamed columns
            sdf = sdf.copy()
            sdf.columns = [str(c).strip() for c in sdf.columns]
            cols_low = {c.lower() for c in sdf.columns}
            if not ({"text", "sentence", "tweet"} & cols_low):
                continue
            # Filter out blank rows
            text_col = next(c for c in sdf.columns if c.lower() in ("text", "sentence", "tweet"))
            sdf = sdf[sdf[text_col].astype(str).str.strip() != ""].copy()
            if sdf.empty:
                continue
            if "annotator" not in cols_low:
                sdf["annotator"] = sheet_name.strip()
                tab_names.append(sheet_name.strip())
            annotator_frames.append(sdf)

        if not annotator_frames:
            raise ValueError(f"No valid annotator tabs with a `text` column found in {input_path}")
        if len(annotator_frames) == 1 and not tab_names:
            return annotator_frames[0], None
        combined = pd.concat(annotator_frames, ignore_index=True)
        return combined, "multi_tab_xlsx"

    return pd.read_csv(input_path, dtype=str, keep_default_na=False), None


def import_google_sheet_csv(
    csv_path: str | Path,
    out_dir: str | Path = "data/self_annotated",
    replace_existing: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Import `.xlsx` (multi-tab or single-tab) or `.csv` team annotations, write gold + annotator JSONLs, and run IAA."""
    input_path = Path(csv_path)
    df, origin_fmt = _load_dataframe_from_input(input_path)
    fmt, wide_pairs = detect_sheet_format(df)
    reported_fmt = origin_fmt or fmt
    cols_lower = {c.lower().strip(): c for c in df.columns}

    id_col = cols_lower.get("id") or cols_lower.get("sample_id")
    text_col = cols_lower.get("text") or cols_lower.get("sentence") or cols_lower.get("tweet")
    if text_col is None:
        raise ValueError("Input must include a `text` (or `sentence` / `tweet`) column.")
    source_col = cols_lower.get("source")
    norm_col = cols_lower.get("normalized_text") or cols_lower.get("normalized")
    dialect_col = cols_lower.get("dialect")
    gold_lid_col = cols_lower.get("gold_lid") or cols_lower.get("gold_lid_labels")
    gold_sent_col = cols_lower.get("gold_sentiment") or cols_lower.get("gold_sent")

    # Preserve tab/encounter order for annotators
    annotator_order: List[str] = []
    annotator_display: Dict[str, str] = {}
    annotator_records: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    sample_meta: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    if fmt == "long":
        ann_col = cols_lower["annotator"]
        lid_col = cols_lower.get("lid_labels") or cols_lower.get("lid")
        sent_col = cols_lower.get("sentiment") or cols_lower.get("sent")

        for row_idx, row in df.iterrows():
            sid = str(row[id_col]).strip() if id_col and str(row[id_col]).strip() else f"sample_{row_idx + 1:03d}"
            raw_ann = str(row[ann_col]).strip()
            ann_name = _slugify(raw_ann)
            text = str(row[text_col]).strip()
            if not text or not ann_name:
                continue

            if ann_name not in annotator_display:
                annotator_order.append(ann_name)
                annotator_display[ann_name] = raw_ann

            raw_lid = str(row[lid_col]).strip() if lid_col else ""
            tokens, lid_labels, err = parse_tokens_and_lid(text, raw_lid)
            if err:
                warnings.append(f"Row {row_idx + 2} (id={sid}, ann={raw_ann}): LID issue -> {err}")

            sent = canonicalize_sentiment(str(row[sent_col])) if sent_col else None
            if sent_col and sent is None and str(row[sent_col]).strip():
                warnings.append(f"Row {row_idx + 2} (id={sid}, ann={raw_ann}): unrecognized sentiment '{row[sent_col]}'")

            annotator_records[ann_name][sid] = {
                "id": sid,
                "source": str(row[source_col]).strip() if source_col and str(row[source_col]).strip() else "public_social",
                "tokens": tokens,
                "lid_labels": lid_labels,
                "sentiment": sent,
                "annotator": raw_ann,
            }
            if sid not in sample_meta:
                sample_meta[sid] = {
                    "id": sid,
                    "source": str(row[source_col]).strip() if source_col and str(row[source_col]).strip() else "public_social",
                    "text": text,
                    "tokens": tokens,
                    "normalized_text": str(row[norm_col]).strip() if norm_col else "",
                    "dialect": str(row[dialect_col]).strip().lower() if dialect_col and str(row[dialect_col]).strip() else "egypt",
                    "explicit_gold_lid": str(row[gold_lid_col]).strip() if gold_lid_col else "",
                    "explicit_gold_sent": str(row[gold_sent_col]).strip() if gold_sent_col else "",
                }
    else:
        for row_idx, row in df.iterrows():
            sid = str(row[id_col]).strip() if id_col and str(row[id_col]).strip() else f"sample_{row_idx + 1:03d}"
            text = str(row[text_col]).strip()
            if not text:
                continue
            base_tokens = tokenize_social_text(text)

            sample_meta[sid] = {
                "id": sid,
                "source": str(row[source_col]).strip() if source_col and str(row[source_col]).strip() else "public_social",
                "text": text,
                "tokens": base_tokens,
                "normalized_text": str(row[norm_col]).strip() if norm_col else "",
                "dialect": str(row[dialect_col]).strip().lower() if dialect_col and str(row[dialect_col]).strip() else "egypt",
                "explicit_gold_lid": str(row[gold_lid_col]).strip() if gold_lid_col else "",
                "explicit_gold_sent": str(row[gold_sent_col]).strip() if gold_sent_col else "",
            }

            for ann_prefix, lid_c, sent_c in wide_pairs:
                ann_name = _slugify(ann_prefix)
                if ann_name not in annotator_display:
                    annotator_order.append(ann_name)
                    annotator_display[ann_name] = ann_prefix
                raw_lid = str(row[lid_c]).strip() if lid_c else ""
                raw_sent = str(row[sent_c]).strip() if sent_c else ""
                if not raw_lid and not raw_sent:
                    continue

                tokens, lid_labels, err = parse_tokens_and_lid(text, raw_lid) if raw_lid else (base_tokens, [], None)
                if err:
                    warnings.append(f"Row {row_idx + 2} (id={sid}, ann={ann_prefix}): LID issue -> {err}")
                sent = canonicalize_sentiment(raw_sent) if raw_sent else None
                if raw_sent and sent is None:
                    warnings.append(f"Row {row_idx + 2} (id={sid}, ann={ann_prefix}): unrecognized sentiment '{raw_sent}'")

                if len(tokens) == len(lid_labels) and len(tokens) > 0:
                    sample_meta[sid]["tokens"] = tokens

                annotator_records[ann_name][sid] = {
                    "id": sid,
                    "source": sample_meta[sid]["source"],
                    "tokens": tokens,
                    "lid_labels": lid_labels,
                    "sentiment": sent,
                    "annotator": ann_prefix,
                }

    # Build adjudicated gold records (explicit gold columns > majority vote across annotators)
    normalizer = FrancoDialectNormalizer(normalize_english_in_arabic=False)
    gold_records: List[Dict[str, Any]] = []
    adjudication_rows: List[Dict[str, Any]] = []

    for sid in sorted(sample_meta.keys()):
        meta = sample_meta[sid]
        tokens = meta["tokens"]
        ann_entries = [annotator_records[a][sid] for a in annotator_order if sid in annotator_records[a]]

        gold_sent = canonicalize_sentiment(meta["explicit_gold_sent"]) if meta["explicit_gold_sent"] else None
        sent_votes = [e["sentiment"] for e in ann_entries if e.get("sentiment") in ("NEG", "NEU", "POS")]
        per_ann_sent = {e["annotator"]: e["sentiment"] for e in ann_entries if e.get("sentiment")}
        if gold_sent is None and sent_votes:
            gold_sent, sent_tie = _majority_vote(sent_votes)
            if sent_tie or len(set(sent_votes)) > 1:
                adjudication_rows.append({
                    "id": sid,
                    "task": "sentiment",
                    "item": meta["text"],
                    "votes": json.dumps(per_ann_sent, ensure_ascii=False),
                    "vote_counts": json.dumps(dict(Counter(sent_votes))),
                    "tie": sent_tie,
                    "resolved": gold_sent,
                })
        if gold_sent is None:
            gold_sent = "NEU"

        gold_lid: List[str] = []
        if meta["explicit_gold_lid"]:
            t_exp, l_exp, err = parse_tokens_and_lid(meta["text"], meta["explicit_gold_lid"])
            if not err and len(t_exp) == len(l_exp):
                tokens = t_exp
                gold_lid = l_exp

        if not gold_lid:
            valid_lid_entries = [e for e in ann_entries if len(e.get("lid_labels", [])) == len(tokens)]
            for idx, tok in enumerate(tokens):
                votes = [e["lid_labels"][idx] for e in valid_lid_entries]
                if votes:
                    win, is_tie = _majority_vote(votes)
                    gold_lid.append(win)
                    if is_tie or len(set(votes)) > 1:
                        adjudication_rows.append({
                            "id": sid,
                            "task": "lid",
                            "item": f"{tok} (pos {idx})",
                            "votes": json.dumps({e["annotator"]: e["lid_labels"][idx] for e in valid_lid_entries}, ensure_ascii=False),
                            "vote_counts": json.dumps(dict(Counter(votes))),
                            "tie": is_tie,
                            "resolved": win,
                        })
                else:
                    gold_lid.append("OTHER")

        scripts = [detect_token_script(t) for t in tokens]
        norm_text = meta["normalized_text"] or str(normalizer.normalize_text(" ".join(tokens))["normalized_text"])
        gold_records.append({
            "id": sid,
            "source": meta["source"],
            "text": " ".join(tokens),
            "tokens": tokens,
            "lid_labels": gold_lid,
            "raw_scripts": scripts,
            "normalized_text": norm_text,
            "sentiment": gold_sent,
            "sentiment_votes": per_ann_sent,
            "dialect": meta["dialect"],
            "switch_type": classify_switch_pattern_with_tokens(tokens, gold_lid),
            "has_franco": any(s == "arabizi" for s in scripts),
            "has_ar_translit_en": any(s == "ar_translit_en" for s in scripts),
        })

    out_path = Path(out_dir)
    written_ann_paths: List[Path] = []
    if not dry_run:
        out_path.mkdir(parents=True, exist_ok=True)
        if replace_existing:
            for old in out_path.glob("annotator_*.jsonl"):
                old.unlink()
            for tmpl in out_path.glob("google_sheet_template_*.csv"):
                tmpl.unlink()

        for ann_name in annotator_order:
            recs = annotator_records[ann_name]
            fname = ann_name if ann_name.startswith("annotator_") else f"annotator_{ann_name}"
            p = out_path / f"{fname}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for sid in sorted(recs.keys()):
                    f.write(json.dumps(recs[sid], ensure_ascii=False) + "\n")
            written_ann_paths.append(p)

        with open(out_path / "sample_gold.jsonl", "w", encoding="utf-8") as f:
            for r in gold_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        with open(out_path / "sample_gold.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "source", "text", "lid_labels", "normalized_text", "sentiment", "dialect", "switch_type", "has_franco", "has_ar_translit_en"],
            )
            writer.writeheader()
            for r in gold_records:
                writer.writerow({
                    "id": r["id"],
                    "source": r["source"],
                    "text": r["text"],
                    "lid_labels": " ".join(r["lid_labels"]),
                    "normalized_text": r["normalized_text"],
                    "sentiment": r["sentiment"],
                    "dialect": r["dialect"],
                    "switch_type": r["switch_type"],
                    "has_franco": r["has_franco"],
                    "has_ar_translit_en": r["has_ar_translit_en"],
                })

        adj_path = out_path / "adjudication_log.csv"
        if adjudication_rows:
            pd.DataFrame(adjudication_rows).to_csv(adj_path, index=False)
        elif adj_path.exists():
            adj_path.unlink()

    iaa_report = None
    if not dry_run and len(written_ann_paths) >= 2:
        iaa_report = compute_iaa_report(annotator_paths=written_ann_paths)

    return {
        "detected_format": reported_fmt,
        "annotators_imported": [annotator_display[a] for a in annotator_order],
        "total_gold_sentences": len(gold_records),
        "total_gold_tokens": sum(len(r["tokens"]) for r in gold_records),
        "gold_sentiment_counts": dict(Counter(r["sentiment"] for r in gold_records)),
        "gold_source_counts": dict(Counter(r["source"] for r in gold_records)),
        "warnings_count": len(warnings),
        "warnings": warnings[:20],
        "adjudication_items": len(adjudication_rows),
        "written_files": [str(p) for p in written_ann_paths],
        "iaa_report": iaa_report,
    }


def merge_iaa_into_results(
    metrics_path: str | Path,
    iaa_report: Dict[str, Any],
    total_gold_sentences: int,
    total_gold_tokens: int,
) -> Path:
    """Safely merge recomputed multi-annotator IAA into `results.json` without wiping GPU metrics."""
    from datetime import datetime, timezone
    from src.utils.io import load_json, save_json

    mp = Path(metrics_path)
    ledger = load_json(mp)
    ledger.setdefault("metadata", {})
    ledger["metadata"]["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    ledger["metadata"]["iaa_updated_utc"] = ledger["metadata"]["last_updated_utc"]
    # Strictly preserve existing run_mode (e.g., "full") and all model/ablation/bonus keys
    ledger.setdefault("eda", {})
    ledger["eda"]["self_annotated_count"] = int(total_gold_sentences)
    ledger["eda"]["self_annotated_tokens"] = int(total_gold_tokens)
    ledger.setdefault("bonuses", {})
    ledger["bonuses"]["iaa"] = iaa_report
    return save_json(ledger, mp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import team Excel (.xlsx) or CSV annotations into data/self_annotated/ and compute 5-annotator Fleiss' kappa")
    parser.add_argument("--input", "--xlsx", "--csv", dest="input_path", required=True, help="Path to multi-tab .xlsx or .csv annotation file")
    parser.add_argument("--out-dir", default="data/self_annotated", help="Destination directory for JSONL/CSV files")
    parser.add_argument("--replace-existing", action="store_true", help="Remove existing annotator_*.jsonl and template files before writing")
    parser.add_argument("--merge-metrics", default=None, help="Optional path to outputs/metrics/results.json to merge recomputed IAA non-destructively")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    args = parser.parse_args()

    summary = import_google_sheet_csv(
        csv_path=args.input_path,
        out_dir=args.out_dir,
        replace_existing=args.replace_existing,
        dry_run=args.dry_run,
    )
    if args.merge_metrics and not args.dry_run and summary.get("iaa_report") is not None:
        merged_path = merge_iaa_into_results(
            metrics_path=args.merge_metrics,
            iaa_report=summary["iaa_report"],
            total_gold_sentences=summary["total_gold_sentences"],
            total_gold_tokens=summary["total_gold_tokens"],
        )
        summary["merged_metrics_path"] = str(merged_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
