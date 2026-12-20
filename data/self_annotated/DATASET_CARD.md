# Dataset Card — Self-Annotated Egyptian–Franco–English Code-Switching Sample

## Overview
- **Dataset Name:** `egyptian-franco-en-cs-sample` (v1.0)
- **Size:** 90 social-media-style utterances (~950+ tokens), strictly balanced across sentiment classes (30 `POS`, 30 `NEG`, 30 `NEU`)
- **Languages & Scripts:** Egyptian Arabic (`arz`), Modern Standard Arabic (`arb`), Franco/Arabizi (Romanized Arabic with digits `2, 3, 5, 6, 7, 8, 9`), English (`eng`), and English loanwords written in Arabic script (`ar_translit_en`)
- **Tasks Covered:**
  1. Word-level Language Identification (`AR`, `EN`, `OTHER`)
  2. Script & Variant Normalization (`normalized_text`)
  3. Sentence-level 3-class Sentiment Analysis (`NEG`, `NEU`, `POS`)
  4. Switch-point & dialect error-analysis metadata (`intra_sentential`, `inter_sentential`, `monolingual_ar`, `dialect`)

## Files
- `sample_gold.jsonl` / `sample_gold.csv`: Adjudicated gold evaluation sample.
- `annotator_a.jsonl`: First independent annotation pass.
- `annotator_b.jsonl`: Second independent annotation pass (pilot pass included for verifying the IAA calculation pipeline in `src/evaluation/iaa.py`; **for final course submission, team members should independently verify/re-annotate `annotator_b.jsonl` following `docs/annotation_guidelines.md` and re-run `python3 -m src.evaluation.iaa`**).

## Label Alignment with Public Benchmarks
- **LID (`AR`, `EN`, `OTHER`):** identical to the unified 3-class mapping of `HaifaCLG/Arabizi` (WANLP 2022) and compatible with `LinCE` zero-shot mapping.
- **Sentiment (`NEG`, `NEU`, `POS`):** identical to `arbml/ArSarcasm_v2`.

## Limitations & Biases
- Domain skew toward everyday Egyptian youth social media topics (movies, tech/apps, cafes/food delivery, university life, football).
- Small sample size (90 utterances): intended as a high-precision diagnostic and cross-domain evaluation benchmark alongside the large-scale public training sets, **not** as a standalone training corpus.
- No personally identifiable information (PII): all usernames and brands are generic public references.

## License
Released under **CC-BY-4.0** for academic and non-commercial NLP research.
