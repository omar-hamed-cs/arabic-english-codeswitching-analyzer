# Dataset Card — Self-Annotated Egyptian–Franco–English Code-Switching Corpus

## Overview
- **Dataset Name:** `egyptian-franco-en-cs-team200` (v2.0 — 5-Annotator Team Release)
- **Authors:** Omar Elsayed (`2305057`), Malak Gehad (`2305249`), Yasser Ali Mohamed (`2305268`), Mohamed Elsayed Mohamed Ahmed (`2305273`), Mohamed Ashraf Fathy (`2305181`) — Alexandria National University (NLP Final Project, Option 1)
- **Size:** **200** real Egyptian social-media utterances (**2,203** tokens) spanning four authentic public sources:
  - `reviews:egyptian_arabizi`: 100 utterances
  - `youtube:arabic_en_cs`: 70 utterances
  - `reddit:r/CAIRO`: 18 utterances
  - `reddit:r/Egypt`: 12 utterances
- **Languages & Scripts:** Egyptian Colloquial Arabic (`arz`), Modern Standard Arabic (`arb`), Franco / Arabizi (Romanized Arabic with phoneme digits `2, 3, 5, 6, 7, 8, 9`; present in 100 utterances), English (`eng`), and phonetically Arabicized English loanwords (`ar_translit_en`; 4 utterances).
- **Code-Switching Breakdown:** 135 `intra_sentential` code-switched utterances and 65 `monolingual_ar` (including Egyptian Arabizi) utterances.
- **Gold Label Distributions:**
  - **Word-Level LID (2,203 tokens):** `AR` = 1,780 (80.8%), `EN` = 251 (11.4%), `OTHER` = 172 (7.8%)
  - **Sentence-Level Sentiment (200 utterances):** `NEU` = 116 (58.0%), `NEG` = 43 (21.5%), `POS` = 41 (20.5%)

## Annotation Protocol & 5-Annotator IAA
All 5 teammates (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) annotated **72 rows** each in `team_annotation_sheet.xlsx`:
- **40 Shared Overlap Utterances (`EG_001`–`EG_040`, 427 tokens):** Identical across all 5 tabs for multi-annotator agreement measurement.
- **32 Unique Utterances per Teammate (`EG_041`–`EG_200`):** Disjoint partitions yielding `40 + 5 × 32 = 200` unique posts.
- **Task Protocol Distinction (Important):**
  - **Word-Level LID (`AR`, `EN`, `OTHER`):** Pre-annotated via our token-level script/lexicon pipeline and **human-verified/corrected** by teammates (`Fleiss' κ = 0.8195`, mean pairwise `Cohen's κ = 0.8465`, `Krippendorff's α = 0.8196`, raw pairwise agreement `93.91%`, 64 adjudicated token disagreements across 427 overlap tokens).
  - **Sentence-Level Sentiment (`NEG`, `NEU`, `POS`):** **Independently annotated blind** by all 5 teammates without discussing labels (`Fleiss' κ = 0.6675`, mean pairwise `Cohen's κ = 0.6671`, `Krippendorff's α = 0.6692`, raw pairwise agreement `78.75%`, 17 adjudicated sentence disagreements across 40 overlap posts).

## Files
- `team_annotation_sheet.xlsx`: Source 5-tab completed team annotation workbook (`Instructions`, `Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`).
- `annotator_omar.jsonl`, `annotator_malak.jsonl`, `annotator_yasser.jsonl`, `annotator_sayed.jsonl`, `annotator_ashraf.jsonl`: Individual 72-row JSONL passes imported via `scripts/import_google_sheet_annotations.py --replace-existing`.
- `sample_gold.jsonl` / `sample_gold.csv`: Majority-vote adjudicated 200-utterance gold dataset with `lid_labels`, `normalized_text`, `sentiment`, `sentiment_votes`, `raw_scripts`, and `switch_type`.
- `adjudication_log.csv`: Full log of all 81 non-unanimous overlap items (64 LID tokens + 17 Sentiment sentences) with per-teammate votes and majority resolution.

## Label Alignment with Public Benchmarks
- **LID (`AR`, `EN`, `OTHER`):** Identical to the unified 3-class mapping of `HaifaCLG/Arabizi` (WANLP 2022) and compatible with `LinCE` zero-shot mapping.
- **Sentiment (`NEG`, `NEU`, `POS`):** Identical to `arbml/ArSarcasm_v2`.

## Limitations & Biases
- Natural Egyptian social media skews toward neutral informational queries and product/restaurant discussions (`58.0% NEU`), with subtle sarcasm and mixed-polarity reviews contributing to human sentiment disagreements (`Fleiss' κ = 0.6675`).
- LID pre-annotation + human verification reduced mechanical tagging effort, while genuine human disagreements concentrated on Romanized Franco words without numerals (e.g., `beygeebo`, `qeder`, `talaby`).
- Compact size (200 utterances): intended as a high-precision diagnostic evaluation & IAA benchmark alongside large-scale public corpora, **not** as a standalone training corpus.
- No personally identifiable information (PII): usernames and personal identifiers are omitted.

## License
Released under **CC-BY-4.0** for academic and non-commercial NLP research.
