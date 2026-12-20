# Datasets, Preprocessing, and Tokenization Documentation

## 1. Public Datasets Used
All public datasets were verified live on GitHub / Hugging Face Parquet (avoiding the unreachable `ritual.uh.edu` LinCE archive server and legacy Python dataset scripts dropped in `datasets>=4.0`):

1. **Primary Word-Level LID Corpus — `HaifaCLG/Arabizi` (Shehadi & Wintner, WANLP 2022):**
   - **Size:** 29,810 manually annotated tokens across ~2,642 social media sentences (Twitter: 16,058 tokens; Reddit: 13,752 tokens).
   - **Original 6-class taxonomy:** `0 = Arabizi` (4,862), `1 = English` (16,564), `2 = French` (149), `3 = Arabic script` (2,671), `4 = Shared / Named Entity` (1,402), `5 = Other / Punctuation` (4,162).
   - **Unified 3-class LID schema:** `AR` (`0 + 3`), `EN` (`1`), `OTHER` (`2 + 4 + 5`), preserving `raw_categ` metadata so error analysis cleanly separates **Arabic script vs. Franco/Arabizi** accuracy.
   - **Leakage prevention:** Split 70/15/15 using `GroupShuffleSplit` on `(source, user_name)` so posts by the same author never cross train/val/test boundaries.

2. **Script & Variant Normalization Corpus:**
   - **Primary (`medievalo/arabizi-msa-transliteration`):** 36,236 train / 4,027 validation / 49 Egyptian test parallel Arabizi ↔ Arabic pairs spanning word-level (`arbml_words`) and sentence-level transliterations.
   - **Egyptian Benchmark (`rabeeeehh/arabizi-kit-corpus`):** 323 curated social media Arabizi → Arabic sentence pairs with dialect tags (Egyptian, MSA, Levantine, Gulf, Maghrebi).

3. **Downstream 3-Class Sentiment Corpus — `arbml/ArSarcasm_v2`:**
   - **Size:** 12,548 train (split 85/15 stratified into train/val) + 3,000 official test Arabic tweets.
   - **Labels:** 3-class sentiment (`NEG`, `NEU`, `POS`) plus explicit **dialect tags** (`msa`, `egypt`, `gulf`, `levant`, `magreb`) and sarcasm flags (`0`/`1`), enabling authentic dialect-level error analysis.
   - **Supplementary Egyptian corpus:** `ehab215/egyptian_sentiment_analysis_dataset` (5,820 Egyptian 3-class reviews) available for cross-domain checks.

4. **Zero-Shot Transfer Benchmark (Bonus 5.3a) — LinCE Hindi–English (`HuggMachas/Lince_benchmark_lid_hineng_train_valid`):**
   - **Size:** 744 dev sentences (official LinCE parquet mirror) containing Romanized Hindi (`lang2`), English (`lang1`), and `other/ne/mixed/fw`.

5. **Self-Annotated Team Dataset (Section 2 & Bonus 5.3c):**
   - **Location:** `data/self_annotated/sample_gold.jsonl` (**200** real Egyptian social-media utterances, **2,203** tokens: `116 NEU`, `43 NEG`, `41 POS`; sourced from Egyptian Arabizi reviews, YouTube Arabic–English CS transcripts, and Reddit `r/CAIRO` & `r/Egypt`).
   - Annotated by all 5 teammates (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) across 40 shared overlap posts (427 tokens) + 32 unique posts per teammate (`team_annotation_sheet.xlsx`), with LID pre-annotated & human-verified and Sentiment independently annotated blind following `docs/annotation_guidelines.md`.

---

## 2. Language-Aware Preprocessing Rules (`src/data/preprocessing.py`)
- **Preserves Franco numerals (`2, 3, 5, 6, 7, 8, 9`):** Digits embedded inside Latin strings (`3ayez`, `7aga`, `so2al`, `5alas`, `delwa2ti`) encode Arabic consonants (`ع، ح، ء، خ، ق`) and are NEVER stripped.
- **Preserves sentiment-bearing punctuation & contractions:** Exclamation marks (`!`), question marks (`?`), and English contractions (`don't`, `it's`) are kept intact.
- **Gentle social cleanup:** Replaces URLs with `<URL>`, mentions with `<USER>`, removes zero-width control chars and Arabic tatweel (`ـ`), preserves hashtag content words, and caps character elongations at 2 repeats (`gamdaaaaa → gamdaa`).
- **Explicit English-in-Arabic-script tracking:** Detects common phonetically transliterated English loanwords (`الموفي`, `اوفر ريتد`, `تيك ات ايزي`, `الدليفري`, `اللينك`, `الأبديت`).

---

## 3. Dataset Limitations & Biases
- **Class Imbalance:** `ArSarcasm_v2` is skewed toward `NEU`/`NEG` (~17% `POS` in train), mitigated via square-root inverse-frequency class weights during fine-tuning. `HaifaCLG/Arabizi` has ~55% `EN` tokens vs. ~25% `AR` tokens due to Reddit English matrix threads.
- **Dialect Skew:** `ArSarcasm_v2` is predominantly MSA (~68%) followed by Egyptian (~21%) and smaller Gulf/Levantine/Maghrebi subsets; Maghrebi test support is tiny (`n=2`), making its per-dialect variance high.
- **Sarcasm Confounding:** ~17% of `ArSarcasm_v2` tweets are sarcastic, where surface positive words carry negative pragmatic sentiment.
- **Noisy Transliteration Orthography:** Franco/Arabizi lacks standardized spelling (`3ayez`, `3ayz`, `ayez`, `3ayiz`), motivating character-level encoders (Ablation 2) and Seq2Seq normalization (Model 1A / Ablation 1).
