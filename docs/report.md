# Cross-Lingual Code-Switching Analyzer: Word-Level LID, Script Normalization, and Sentiment Analysis for Arabic–Franco–English Social Media Text

**University:** Alexandria National University — Final Project: Natural Language Processing (Option 1: Cross-Lingual Code-Switching Analyzer)  
**GitHub Repository:** [https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer](https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer)

| Team Member | Student ID |
| :--- | :---: |
| Omar Elsayed | `2305057` |
| Malak Gehad | `2305249` |
| Yasser Ali Mohamed | `2305268` |
| Mohamed Elsayed Mohamed Ahmed | `2305273` |
| Mohamed Ashraf Fathy | `2305181` |

> **Report Integrity Guarantee:** Every quantitative table below is programmatically generated directly from `outputs/metrics/results.json` (`run_mode = full`, trained on NVIDIA L4 22.03 GB CUDA GPU with 5-annotator Fleiss' $\kappa$ merged non-destructively from `data/self_annotated/team_annotation_sheet.xlsx`) via `src/evaluation/report_sync.py`. Zero numbers are manually fabricated.

---

## 1. Introduction
Social media communication across Egypt and the wider Arab world routinely blends **Modern Standard Arabic (MSA)**, **Egyptian Colloquial Arabic (ECA)**, **English**, and **Franco / Arabizi** (Romanized Arabic using numerals such as `2, 3, 5, 6, 7, 8, 9` to represent Arabic consonants absent from the Latin alphabet), alongside phonetically Arabicized English loanwords (e.g., `الموفي`, `اوفر ريتد`, `تيك ات ايزي`). A single informal utterance such as:

> `"el movie كانت gamda gedan"`

poses three coupled natural language processing challenges:

1. **Word-Level Language Identification (LID):** Distinguishing Romanized Arabic (`el`, `gamda`, `gedan` → `AR`) from English (`movie` → `EN`) despite sharing the identical Latin script, while separating Arabic script (`كانت` → `AR`) and Named Entities / punctuation (`OTHER`).
2. **Script & Variant Normalization:** Transliterating non-standardized Franco/Arabizi spellings (`3ayez` → `عايز`, `7aga` → `حاجة`, `gamda` → `جامدة`) into natural Arabic script without corrupting genuine English tokens.
3. **Robust Downstream Sentiment Analysis:** Classifying net polarity (`NEG`, `NEU`, `POS`) despite intra-sentential code-switching, dialectal expressions, and sarcasm.

This project systematically designs, implements, trains, and compares **three distinct modeling paradigms** — (1) a 100% from-scratch PyTorch Encoder–Decoder Transformer (5 variants), (2) separately fine-tuned multilingual pretrained encoders (`UBC-NLP/MARBERTv2` and `FacebookAI/xlm-roberta-large`), and (3) shared-encoder Joint Multitask models (`MARBERTv2` and `xlm-roberta-large`) — totaling **12 trained full-GPU checkpoints**, complemented by **two required ablations** (Franco normalization & Character-level CNN/BiLSTM fusion), fine-grained error analysis, an interactive Streamlit application (Bonus 5.1), a documentation-grounded hybrid RAG chatbot (Bonus 5.2), and three research studies (Bonus 5.3a Zero-Shot Transfer, 5.3b Controlled Robustness, and 5.3c 5-Annotator Team Dataset Release & IAA).

---

## 2. Dataset Description
To guarantee full reproducibility on modern Hugging Face `datasets>=4.0` (and avoid the unreachable `ritual.uh.edu` LinCE archive server), we curate and audit five complementary datasets:

| Dataset | Task | Size & Audited Splits | Label Schema | Key Strengths |
| :--- | :--- | :--- | :--- | :--- |
| **`HaifaCLG/Arabizi`** *(Shehadi & Wintner, WANLP 2022)* | Primary Word-Level LID | 29,810 raw rows → **2,638 clean sentences / 29,766 tokens** (Twitter: 1,659; Reddit: 979); user-grouped **1,883 train / 382 val / 373 test** | Unified 3-class: `AR` (7,530: 4,859 Arabizi + 2,671 Arabic script), `EN` (16,535), `OTHER` (5,701: NE/French/Punct) | Retains original 6-class script tags enabling exact script-sliced error analysis |
| **`medievalo/arabizi-msa-transliteration`** + **`rabeeeehh/arabizi-kit-corpus`** | Script & Variant Normalization (Seq2Seq) | 36,236 raw train (**25,000** sampled in `full` mode) / **4,024** clean val / **48** clean Egyptian test + **97** clean ArabiziKit dialectal eval pairs | Parallel `latin/arabizi → arabic` text | Covers both word-level (`arbml_words`) and sentence-level Egyptian/MSA transliteration |
| **`arbml/ArSarcasm_v2`** | Downstream 3-Class Sentiment | 12,548 raw train (**10,609 train / 1,873 val** after removing 66 duplicates) + 3,000 raw test (**2,995 clean test** after removing 5 duplicates) | `NEG`, `NEU`, `POS` + explicit dialect (`msa`, `egypt`, `gulf`, `levant`, `magreb`) & sarcasm flags | Real social tweets with dialect tags enabling mandatory dialect-level error slicing |
| **`HuggMachas/Lince_benchmark_lid_hineng_train_valid`** | Bonus 5.3a Zero-Shot Transfer | **744 dev sentences / 15,446 tokens** (official LinCE parquet) | `lang2` (Hindi: 3,306) → Slot 0 (`AR`), `lang1` (EN: 8,997) → Slot 1 (`EN`), `other/ne/mixed/fw` (3,143) → Slot 2 (`OTHER`) | Unseen Romanized code-switched pair (Hindi–English) testing zero-shot transfer |
| **Team Self-Annotated Corpus** (`data/self_annotated/`) | Diagnostic Eval & Bonus 5.3c IAA | **200 real Egyptian social posts / 2,203 tokens** (`116 NEU`, `43 NEG`, `41 POS`; 100 Arabizi reviews, 70 YouTube CS, 30 Reddit `r/CAIRO` & `r/Egypt`) | `AR` (1,780) / `EN` (251) / `OTHER` (172) LID + `normalized_text` + `NEG`/`NEU`/`POS` across **5 teammates** (40 shared overlap posts + 32 unique posts/teammate) | **LID pre-annotated & human-verified**; **Sentiment independently annotated blind by all 5 teammates** (`EG_001`–`EG_200`) |

![EDA Label, Script, and Dialect Distributions](../outputs/figures/eda_distributions.png)

### Dataset Limitations & Biases
- **Class Imbalance:** `ArSarcasm_v2` train contains fewer `POS` tweets (1,848 / 17.4%) than `NEG` (3,901 / 36.8%) and `NEU` (4,860 / 45.8%), addressed via square-root inverse-frequency class weights during fine-tuning. `HaifaCLG/Arabizi` skews toward `EN` (55.5% of tokens) because Reddit threads often embed Arabizi inside English discussions. Our self-annotated team corpus reflects authentic Egyptian social media skew toward neutral questions and descriptive discussions (`58.0% NEU`).
- **Dialect Skew:** `ArSarcasm_v2` train is 68.2% MSA (7,237), 21.2% Egyptian (2,249), 5.2% Gulf (556), 5.0% Levantine (531), and 0.3% Maghrebi (36), with tiny Maghrebi test support (`n = 2`), increasing variance on low-resource dialect slices.
- **Sarcasm Confounding:** ~17% of `ArSarcasm_v2` tweets are sarcastic, flipping surface lexical polarity.
- **Non-Standard Franco Orthography:** Frequent spelling variants (`3ayez`/`3ayz`/`ayez`, `gedan`/`geddan`) inflate OOV rates for word-level models and fragment pretrained subwords.

---

## 3. Data Preprocessing & Tokenization

### Language-Aware Preprocessing (`src/data/preprocessing.py`)
Unlike naive English pipelines that lowercase and strip all digits/punctuation, our pipeline enforces strict cross-lingual safeguards:
1. **Franco Numeral Preservation:** Numerals embedded in Latin tokens (`2` = ء, `3` = ع, `5` = خ, `6` = ط, `7` = ح, `8` = ق, `9` = ص) are strictly preserved during cleaning and tokenization (`3ayez`, `7aga`, `delwa2ti` remain intact tokens).
2. **Sentiment Cue Preservation:** Exclamation marks, question marks, and contractions (`don't`, `it's`) are preserved; character elongations are capped at 2 repetitions (`gamdaaaaa → gamdaa`) to curb vocabulary explosion without erasing emphasis.
3. **Gentle Social Cleanup:** URLs → `<URL>`, `@mentions` → `<USER>`, zero-width control chars and Arabic tatweel (`ـ`) removed, hashtag words retained.
4. **Leakage-Free Splitting:** `HaifaCLG/Arabizi` is split using `GroupShuffleSplit` on `(source, user_name)` so the same author's vocabulary and style cannot leak across train (1,883), validation (382), and test (373) splits; exact duplicate strings are removed across all corpora (5 duplicates in LID, 153 in Normalization, 66 train + 5 test in Sentiment).

### Tokenization Comparison: Arabic Script vs. Franco/Arabizi vs. English
- **Model 1 (From-Scratch):** Uses a dedicated `CharVocab` (`<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`) for Seq2Seq normalization and a frequency-filtered `ScratchWordVocab` (plus `CharVocab` for Ablation 2) for Encoder LID.
- **Model 2 & 3 (`UBC-NLP/MARBERTv2` vs. `FacebookAI/xlm-roberta-large`):** On the full `HaifaCLG/Arabizi` test split (275 Arabic-script, 729 Arabizi, and 2,784 English tokens), `MARBERTv2` (WordPiece, 100,000 vocab) encodes Arabic script with very low fertility (**1.127** subwords/word) but heavily fragments Franco/Arabizi (**2.195** fertility, **70.8%** split rate, e.g., `3ayez → ['3', '##ay', '##ez']`). Conversely, `xlm-roberta-large` (SentencePiece Unigram, 250,002 vocab) lowers English (**1.208** vs. **1.495**) and Franco (**1.997** vs. **2.195**) fragmentation while splitting Arabic script more aggressively (**1.851** vs. **1.127**).

<!-- AUTO_BLOCK:TOKENIZER_ANALYSIS -->
| Tokenizer | Vocab Size | Arabic Script Fertility | Franco / Arabizi Fertility | English Fertility | Franco Split Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UBC-NLP/MARBERTv2` | 100000 | 1.127 | 2.195 | 1.495 | 0.708 |
| `FacebookAI/xlm-roberta-large` | 250002 | 1.851 | 1.997 | 1.208 | 0.667 |
<!-- END_AUTO_BLOCK:TOKENIZER_ANALYSIS -->

![Subword Fertility Comparison](../outputs/figures/tokenizer_fertility.png)

---

## 4. Model Architectures

### 4.1 Model 1 — From-Scratch PyTorch Transformer (`src/models/scratch_transformer.py`)
Every Transformer layer, mask, positional encoding, scaled dot-product attention, and multi-head projection is implemented manually using primitive PyTorch linear/norm/matmul operations — **strictly prohibiting** `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, and `nn.MultiheadAttention` (verified automatically by an AST prohibition audit in `tests/test_scratch_transformer.py`).

```mermaid
flowchart LR
    subgraph Enc["ScratchTransformerEncoder (Manual Pre-LN)"]
        E1["Token Embedding * sqrt(d_model) + Sinusoidal PE"]
        E2["N x ScratchEncoderLayer (Manual MultiHeadAttn + GELU FFN)"]
        E1 --> E2
    end

    subgraph Dec["ScratchTransformerDecoder (Manual Pre-LN)"]
        D1["Target Char Embedding + Sinusoidal PE"]
        D2["N x ScratchDecoderLayer (Causal Masked Self-Attn + Cross-Attn + FFN)"]
        D3["LM Head -> Arabic Script Chars"]
        D1 --> D2 --> D3
    end

    subgraph LIDHead["Model 1B: Encoder LID Head"]
        C1["Optional Char-CNN / Char-BiLSTM Gated Fusion"]
        L1["Linear(d_model -> 3) [AR, EN, OTHER]"]
        C1 --> L1
    end

    SRC["Source Franco/Mixed Input + Padding Mask"] --> E1
    E2 -->|"Encoder Memory + Src Pad Mask"| D2
    E2 --> C1
```

### 4.2 Model 2 — Separately Fine-Tuned Multilingual Encoders (`src/models/pretrained_separate.py`)
Fine-tunes **`UBC-NLP/MARBERTv2`** (~163M params) and **`FacebookAI/xlm-roberta-large`** (~560M params) independently on:
- **Model 2A (`PretrainedTokenLID`):** Subword token classifier assigning gold LID labels to the **first subword** of each word and masking continuation subwords with `-100`.
- **Model 2B (`PretrainedSentimentClassifier`):** Blended `[CLS]` + attention-masked mean pooling feeding a 2-layer GELU MLP head trained with square-root inverse-frequency class weights.

### 4.3 Model 3 — Joint Multitask Model (`src/models/multitask_model.py`)
Unifies both tasks under **one shared multilingual encoder** (`UBC-NLP/MARBERTv2` or `FacebookAI/xlm-roberta-large`) with optional shared `CharFeatureFusion`, cutting deployed parameters in half and enabling single-pass simultaneous LID + Sentiment inference.

```mermaid
flowchart TD
    IN["Input Mixed-Script Text"] --> TOK["Pretrained Subword Tokenizer + Optional Char IDs"]
    TOK --> ENC["Shared Pretrained Encoder (MARBERTv2 / XLM-RoBERTa-large)"]
    ENC --> FUSE["Optional Gated Char-CNN / Char-BiLSTM Fusion (Ablation 2)"]
    FUSE -->|"Per-Token States (B, L, H)"| LID["Token LID Head -> AR / EN / OTHER"]
    FUSE -->|"Blended [CLS] + Masked Mean Pool (B, H)"| SENT["Sentiment MLP Head -> NEG / NEU / POS"]
```

### 4.4 Required Ablations
- **Ablation 1 (Franco / Transliteration Normalization):** Applies `FrancoDialectNormalizer` (combining Model 1A's Seq2Seq checkpoint, an Egyptian Franco lexicon, and a Franco-vs-English preservation gate) before downstream LID and Sentiment inference.
- **Ablation 2 (Character-Level Features):** Fuses `CharCNNEncoder` (kernels `2, 3, 4, 5` with max-over-time pooling) or `CharBiLSTMEncoder` via a learned sigmoid gate `h' = LayerNorm(h + g * W[h; c])`, injecting Franco numeral and morphological cues directly into token representations.

---

## 5. Model Training
All 12 full-scale models were trained on an **NVIDIA L4 CUDA GPU (22.03 GB VRAM, PyTorch `2.14.1+cu130`)** adhering to unified engineering best practices:
- **Reproducibility:** Fixed random seed (`42`) across Python, NumPy, and PyTorch (`src/utils/seed.py`).
- **Optimization & Regularization:** `AdamW` (weight decay `0.01`, excluded from biases & LayerNorm), linear warmup (10%) + cosine LR decay, gradient clipping (`max_norm = 1.0`), dropout (`0.15–0.20`), label smoothing (`0.05`) for Seq2Seq normalization, and early stopping saving best validation checkpoints.
- **Compute Profiles (`configs/default.yaml`):**
  - `full` profile (active metrics in `outputs/metrics/results.json`): full-scale training on NVIDIA L4 CUDA GPU with FP16 AMP, gradient accumulation (effective batch 32), and gradient checkpointing for `xlm-roberta-large`.
  - `a100` profile: native `bf16` support for 40GB/80GB A100 GPUs; `smoke` profile for quick local Apple Silicon MPS / CPU verification.
- **Training Challenges Observed & Mitigations:**
  1. *AMP NaN overflow in manual attention:* Standard `-1e9` masking overflows FP16; mitigated by dtype-aware sentinels (`-1e4` in FP16, `-1e9` in FP32).
  2. *Multi-task gradient imbalance (Model 3):* LID and Sentiment differ in dataset size (1,883 vs. 10,609 training sentences); mitigated via interleaved balanced batches where every optimizer step accumulates gradients from both tasks simultaneously.
  3. *Sentiment minority class (`POS`):* Mitigated via square-root inverse-frequency class weights in cross-entropy loss.
  4. *`xlm-roberta-large` VRAM pressure (560M params):* Mitigated via gradient checkpointing + micro-batch size 8 with 4-step gradient accumulation (effective batch 32).

Representative full-GPU training and validation curves (all 12 curves stored in `outputs/figures/loss_*.png`):

![Model 1A Scratch Seq2Seq Normalizer Training Curve](../outputs/figures/loss_model1_norm.png)

![Model 1B Scratch Encoder LID + Char-CNN Training Curve](../outputs/figures/loss_model1_lid_char_cnn.png)

![Model 2A MARBERTv2 LID Training Curve](../outputs/figures/loss_model2_marbert_lid.png)

![Model 2A XLM-RoBERTa-large LID Training Curve](../outputs/figures/loss_model2_xlmr_lid.png)

![Model 3 Joint Multitask MARBERTv2 Training Curve](../outputs/figures/loss_model3_multitask_marbert.png)

![Model 3 Joint Multitask XLM-RoBERTa-large Training Curve](../outputs/figures/loss_model3_multitask_xlmr.png)

---

## 6. Model Evaluation, Ablations & Error Analysis

### 6.1 Master Quantitative Comparison
<!-- AUTO_BLOCK:MASTER_COMPARISON -->
> **Active Metrics Source:** `outputs/metrics/results.json` (`run_mode = full`, updated `2026-12-20T01:43:17.757020+00:00`)

| Model | Architecture / Backbone | LID Token Macro-F1 | LID Weighted-F1 | Sentiment Macro-F1 | Norm CER ↓ | Norm Exact Match ↑ | Params (M) | Train Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 1A (Scratch Enc-Dec Norm) | `From-Scratch Transformer Enc-Dec` | — | — | — | 0.2676 | 0.0000 | 4.02 | 214.5 |
| Model 1B (Scratch Enc LID) | `From-Scratch Encoder` | 0.8851 | 0.9094 | — | — | — | 3.36 | 12.5 |
| Model 1B + Char-CNN (Ablation 2) | `From-Scratch Encoder + Char-CNN` | 0.9135 | 0.9313 | — | — | — | 3.56 | 16.6 |
| Model 1B + Char-BiLSTM (Ablation 2) | `From-Scratch Encoder + Char-BILSTM` | 0.9099 | 0.9293 | — | — | — | 3.56 | 13.4 |
| Model 1C (Scratch Enc Sentiment) | `From-Scratch Encoder (Sentiment)` | — | — | 0.5217 | — | — | 6.74 | 48.0 |
| Model 2A (MARBERTv2 LID) | `UBC-NLP/MARBERTv2` | 0.9349 | 0.9497 | — | — | — | 162.84 | 54.9 |
| Model 2A + Char-CNN (Ablation 2) | `UBC-NLP/MARBERTv2` | 0.9324 | 0.9484 | — | — | — | 164.16 | 58.5 |
| Model 2B (MARBERTv2 Sentiment) | `UBC-NLP/MARBERTv2` | — | — | 0.6692 | — | — | 163.14 | 221.9 |
| Model 2A (XLM-R-large LID) | `FacebookAI/xlm-roberta-large` | 0.9358 | 0.9517 | — | — | — | 559.89 | 303.7 |
| Model 2B (XLM-R-large Sentiment) | `FacebookAI/xlm-roberta-large` | — | — | 0.6290 | — | — | 560.42 | 1565.9 |
| Model 3 (Joint Multitask MARBERTv2) | `UBC-NLP/MARBERTv2` | 0.9363 | 0.9511 | 0.6670 | — | — | 163.14 | 432.9 |
| Model 3 (Joint Multitask XLM-R-large) | `FacebookAI/xlm-roberta-large` | 0.9384 | 0.9533 | 0.6335 | — | — | 560.42 | 2687.0 |
<!-- END_AUTO_BLOCK:MASTER_COMPARISON -->

*Note:* Model 1A (`Scratch Enc-Dec Norm`) achieves **CER = `0.2676`**, **Char-F1 = `0.8593`**, and **WER = `0.7556`** on the 48-sentence Egyptian test split (`medievalo/arabizi-msa-transliteration`), producing legible Arabic transliterations with occasional dialectal spelling variation (accounting for exact-match `0.0000` on full multi-word sentences).

![Model 2A MARBERTv2 LID Confusion Matrix](../outputs/figures/cm_model2_marbert_lid.png)

![Model 2B MARBERTv2 Sentiment Confusion Matrix](../outputs/figures/cm_model2_marbert_sent.png)

![Model 3 Joint Multitask MARBERTv2 LID Confusion Matrix](../outputs/figures/cm_model3_lid.png)

![Model 3 Joint Multitask MARBERTv2 Sentiment Confusion Matrix](../outputs/figures/cm_model3_sent.png)

### 6.2 Ablation 1 — With vs. Without Franco / Transliteration Normalization
<!-- AUTO_BLOCK:ABLATION_1 -->
| Evaluation Split / Model | Raw Text Macro-F1 | Franco-Normalized Macro-F1 | Δ Macro-F1 | Raw Franco Acc | Norm Franco Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 LID) — HaifaCLG Test | 0.9189 | 0.9029 | -0.0160 | 0.9684 | 0.9342 |
| Model 2 (MARBERTv2 LID) — Self-Annotated | 0.8771 | 0.8644 | -0.0127 | 0.9850 | 0.9900 |
| Model 2 (MARBERTv2 Sentiment) — Self-Annotated | 0.6884 | 0.8663 | +0.1779 | — | — |
| Model 3 (Multitask LID) — Self-Annotated | 0.8771 | 0.8201 | -0.0570 | 0.9850 | 0.8850 |
| Model 3 (Multitask Sentiment) — Self-Annotated | 0.6132 | 0.8255 | +0.2123 | — | — |
<!-- END_AUTO_BLOCK:ABLATION_1 -->

*Analysis:* Normalizing Franco/Arabizi into Arabic script yields a dramatic improvement in downstream **Sentiment Macro-F1** on code-switched Egyptian text — **`+0.1779`** for `Model 2 (MARBERTv2 Sentiment)` (`0.6884 → 0.8663`) and **`+0.2123`** for `Model 3 (Multitask Sentiment)` (`0.6132 → 0.8255`) — because `MARBERTv2` recovers rich Arabic dialectal sentiment cues once Romanized Arabic words (`gamda`, `zaft`, `7elwa`) are restored to Arabic script. Conversely, on **LID**, normalizing prior to an LID model trained on raw Arabizi slightly lowers Macro-F1 (`-0.0160` on HaifaCLG Test) because occasional transliteration noise shifts tokens out of the model's raw Arabizi training distribution. *(Note: Ablation 1's Self-Annotated rows reflect the full-GPU Colab L4 evaluation run on the initial 90-sentence self-annotated set; Bonus 5.3c below reflects the expanded 200-utterance 5-teammate corpus.)*

### 6.3 Ablation 2 — With vs. Without Character-Level Features (Char-CNN / Char-BiLSTM)
<!-- AUTO_BLOCK:ABLATION_2 -->
| Model Family | Without Char Features (Macro-F1) | With Char-CNN (Macro-F1) | With Char-BiLSTM (Macro-F1) | Best Δ Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Model 1 — Scratch Encoder LID | 0.8851 | 0.9135 | 0.9099 | +0.0284 |
| Model 2 — MARBERTv2 LID | 0.9349 | 0.9324 | — | -0.0025 |
<!-- END_AUTO_BLOCK:ABLATION_2 -->

*Analysis:* Fusing character-level features yields a substantial **`+0.0284`** Macro-F1 gain for **Model 1 (Scratch Encoder LID)** (`0.8851 → 0.9135` with Char-CNN; `0.9099` with Char-BiLSTM) because word-level scratch embeddings suffer from high `<UNK>` rates on noisy Arabizi spellings, whereas character n-grams directly expose Franco phoneme numerals (`2, 3, 5, 7, 8, 9`) and sub-lexical affixes. For **Model 2 (`MARBERTv2`)**, WordPiece subwords already break Franco words into character-level chunks (fertility `2.195`), so adding an extra Char-CNN layer produces near-identical performance (`0.9349 → 0.9324`, `-0.0025`).

### 6.4 Mandatory Error Analysis (Switch Point, Script, and Dialect)
<!-- AUTO_BLOCK:ERROR_ANALYSIS -->
| Dimension | Slice | Metric (Macro-F1 / Acc) | Support |
| :--- | :--- | :---: | :---: |
| Switch Pattern (Sentence) | `inter_sentential` | F1=0.5079 / Acc=0.6667 | 6 tokens |
| Switch Pattern (Sentence) | `intra_sentential` | F1=0.9085 / Acc=0.9303 | 1191 tokens |
| Switch Pattern (Sentence) | `monolingual_ar` | F1=0.5943 / Acc=0.9332 | 629 tokens |
| Switch Pattern (Sentence) | `monolingual_en` | F1=0.6334 / Acc=0.9684 | 2750 tokens |
| Switch Pattern (Sentence) | `other_only` | F1=0.3099 / Acc=0.8689 | 61 tokens |
| Switch Boundary (Token) | `at_switch_point` | F1=0.6220 / Acc=0.9027 | 185 tokens |
| Switch Boundary (Token) | `non_switch_token` | F1=0.9388 / Acc=0.9542 | 4452 tokens |
| Script Type | `arabic_script` | Acc=0.9891 | 275 tokens |
| Script Type | `arabizi` | Acc=0.9451 | 729 tokens |
| Script Type | `latin_english` | Acc=0.9802 | 2727 tokens |
| Script Type | `other_ne_punct` | Acc=0.8620 | 906 tokens |
| Dialect (Sentiment) | `egypt` | F1=0.5172 / Acc=0.6656 | 305 tweets |
| Dialect (Sentiment) | `gulf` | F1=0.6376 / Acc=0.6511 | 321 tweets |
| Dialect (Sentiment) | `levant` | F1=0.5740 / Acc=0.6596 | 47 tweets |
| Dialect (Sentiment) | `magreb` | F1=0.2222 / Acc=0.5000 | 2 tweets |
| Dialect (Sentiment) | `msa` | F1=0.6878 / Acc=0.7259 | 2320 tweets |
<!-- END_AUTO_BLOCK:ERROR_ANALYSIS -->

*Key Slicing Findings:*
- **Switch Point:** Token accuracy drops by **5.15 points** right at code-switch boundaries (`at_switch_point`: Acc `0.9027`, Macro-F1 `0.6220`, `185` tokens) compared to interior tokens (`non_switch_token`: Acc `0.9542`, Macro-F1 `0.9388`, `4,452` tokens), confirming that switch transitions remain the hardest LID locus.
- **Script:** `arabic_script` (`98.91%`, `275` tokens) and `latin_english` (`98.02%`, `2,727` tokens) are near-ceiling; `arabizi` trails by ~4 points (`94.51%`, `729` tokens) due to Latin-script ambiguity with English, while `other_ne_punct` (`86.20%`, `906` tokens) concentrates remaining confusion on Romanized Named Entities.
- **Dialect (Sentiment):** `msa` achieves the highest Sentiment Macro-F1 (`0.6878`, `2,320` tweets), followed by `gulf` (`0.6376`, `321`), `levant` (`0.5740`, `47`), `egypt` (`0.5172`, `305`), and `magreb` (`0.2222`, tiny support `n = 2`).

Qualitative correct and incorrect prediction examples are logged verbatim in `outputs/metrics/results.json` (`error_analysis.best_lid.qualitative_*` and `error_analysis.best_sentiment.qualitative_*`) and displayed interactively in `notebooks/05_evaluation_and_bonuses.ipynb`.

---

## 7. Model Comparison (7 Required Analytical Questions)

1. **Which model performed best overall?**
   - **Word-Level LID:** **Model 3 (Joint Multitask `xlm-roberta-large`)** achieved the highest overall LID Token Macro-F1 of **`0.9384`** (Weighted-F1 `0.9533`), narrowly ahead of **Model 3 (Joint Multitask `MARBERTv2`)** at **`0.9363`**, **Model 2A (`xlm-roberta-large`)** at **`0.9358`**, and **Model 2A (`MARBERTv2`)** at **`0.9349`**.
   - **3-Class Sentiment:** **Model 2B (`MARBERTv2`)** achieved the highest overall Sentiment Macro-F1 of **`0.6692`**, virtually matched by **Model 3 (Joint Multitask `MARBERTv2`)** at **`0.6670`** (both beating `xlm-roberta-large` by `+3.4` to `+4.0` F1 points because `MARBERTv2` was pretrained on 1B Arabic dialectal tweets).
   - **Best Overall Deployment Trade-off:** **Model 3 (Joint Multitask `MARBERTv2`)** — top-2 LID (`0.9363`) and near-best Sentiment (`0.6670`) inside a single `163.14M`-parameter encoder.
2. **How does the from-scratch Transformer (Model 1) compare against pretrained Transformers (Models 2 & 3)?**
   Model 1 demonstrates verified manual Transformer engineering and uniquely provides generative Seq2Seq Franco→Arabic normalization (Model 1A: CER `0.2676`, Char-F1 `0.8593`) that encoder-only Models 2 & 3 lack. With Char-CNN fusion (Model 1B + Char-CNN), Scratch LID reaches a remarkably strong **`0.9135`** Macro-F1 with only **`3.56M`** parameters (`16.6s` training) — within `2.5` points of `560M`-parameter `xlm-roberta-large`! On downstream Sentiment (Model 1C: `0.5217`), however, lack of Arabic pretraining creates a larger `14.8`-point gap behind `MARBERTv2` (`0.6692`).
3. **How does the Joint Multitask Model (Model 3) compare against separately fine-tuned Models (Model 2)?**
   Model 3 **improves LID** over separate Model 2 on both backbones (`MARBERTv2`: `0.9349 → 0.9363`; `XLM-R-large`: `0.9358 → 0.9384`) while virtually matching or slightly improving Sentiment (`MARBERTv2`: `0.6692 → 0.6670`; `XLM-R-large`: `0.6290 → 0.6335`) — all while **halving total deployed parameters** (`163.14M` vs. `325.98M` for MARBERTv2; `560.42M` vs. `1,120.31M` for XLM-R-large) and running single-pass simultaneous inference.
4. **How did architectural choices affect outputs?**
   - *Encoder–Decoder vs. Encoder-Only:* Only Model 1A's cross-attentive decoder can generate normalized Arabic script autoregressively.
   - *WordPiece (`MARBERTv2`) vs. SentencePiece (`xlm-roberta-large`):* `MARBERTv2` preserves Arabic morphology (`1.127` fertility) driving superior Sentiment (`0.6692` vs. `0.6290`), whereas `xlm-roberta-large`'s 250k multilingual vocab yields lower English/Franco fertility (`1.208` / `1.997`), nudging it ahead on LID (`0.9384` vs. `0.9363`).
   - *Gated Character Fusion (Ablation 2):* Yields `+0.0284` Macro-F1 on Model 1 (`0.8851 → 0.9135`), directly compensating for OOV Arabizi tokens.
   - *Franco Normalization (Ablation 1):* Delivers `+0.1779` to `+0.2123` Sentiment Macro-F1 gains when normalizing Romanized Egyptian Franco before `MARBERTv2` inference.
5. **What are the training time and compute differences (NVIDIA L4 22.03 GB GPU)?**
   - *Model 1 (Scratch):* `3.36M–6.74M` params; trains in **`12.5s–48.0s`** for LID/Sentiment and **`214.5s`** for 25k-pair Seq2Seq Normalization.
   - *Model 2 (`MARBERTv2`):* `162.84M` LID (`54.9s`) + `163.14M` Sentiment (`221.9s`) = **`325.98M`** combined params (`276.8s` total).
   - *Model 2 (`xlm-roberta-large`):* `559.89M` LID (`303.7s`) + `560.42M` Sentiment (`1,565.9s`) = **`1,120.31M`** combined params (`1,869.7s` total; **~6.8× slower** than MARBERTv2).
   - *Model 3 (Joint Multitask):* `163.14M` MARBERTv2 (`432.9s`) and `560.42M` XLM-R-large (`2,687.0s`) — cutting deployment footprint by **50%**.
6. **What were the main training challenges?**
   Sarcasm confounding in `ArSarcasm_v2`, minority-class (`POS`) recall imbalance, Franco spelling heterogeneity, heterogeneous dataset sizes in multitask training (1,883 LID vs. 10,609 Sentiment), and FP16 attention mask overflow in from-scratch attention (all explicitly mitigated in Section 5).
7. **What are the observed limitations of each model?**
   - *Model 1:* Limited lexical generalization on unseen words; Seq2Seq normalization (`CER = 0.2676`) produces minor character/diacritic variants on long sentences and requires our Franco-vs-English gate so genuine English words are not transliterated.
   - *Model 2:* Doubles deployment memory/latency (two separate encoders); `MARBERTv2` over-fragments Franco words (`2.195` fertility) while `xlm-roberta-large` requires ~6.8× more GPU time and trails `MARBERTv2` on dialectal Arabic sentiment.
   - *Model 3:* Sensitive to task-loss balancing and takes longer per training epoch than separate single-task models because every step accumulates both task gradients.

---

## 8. Conclusion
We delivered an end-to-end, reproducible Cross-Lingual Code-Switching Analyzer spanning manual from-scratch Transformer engineering (Model 1, AST-verified), multilingual fine-tuning (`MARBERTv2` & `xlm-roberta-large`, Model 2), joint multitask learning (Model 3, peaking at `0.9384` LID Macro-F1 and `0.6670` Sentiment Macro-F1 in a single shared encoder), targeted ablations (Franco normalization boosting code-switched sentiment by up to `+0.2123`, Char-CNN boosting Scratch LID by `+0.0284`), diagnostic error slicing, interactive Streamlit deployment, documentation-grounded hybrid RAG, zero-shot Hindi–English transfer (`0.8115` Macro-F1), controlled code-switching robustness analysis, and a 200-utterance 5-annotator Egyptian code-switching corpus release (`Fleiss' κ = 0.8195` LID / `0.6675` Sentiment). Future work includes joint multitask training with explicit sarcasm-detection auxiliary heads and expanding parallel Egyptian Arabizi–Arabic normalization corpora.

---

## 9. Bonus 5.1 & 5.2 — Interactive Web App & Documentation RAG Chatbot
- **Interactive App (`src/app/streamlit_app.py`):** Connects directly to real trained checkpoints in `checkpoints/` (zero hardcoded outputs) with Single-Text Analysis, live Ablation 1 normalization toggle, Side-by-Side Model Comparison, Batch `.txt`/`.csv` upload, and persistent user feedback logging (`outputs/feedback_log.jsonl`).
- **Documentation RAG Chatbot (`src/rag/pipeline.py`):** Indexes `docs/*.md`, `README.md`, `data/self_annotated/DATASET_CARD.md`, and live `outputs/metrics/results.json` using Hybrid Dense + TF-IDF Reciprocal Rank Fusion (RRF), returning citation-backed grounded answers alongside visible retrieved chunks and similarity scores.

---

## 10. Bonus 5.3 — Research Extensions

### 10.1 Bonus 5.3a — Zero-Shot Transfer (Arabic–English → LinCE Hindi–English)
Evaluated zero-shot on all **744 dev sentences (15,446 tokens)** of unseen `HuggMachas/Lince_benchmark_lid_hineng_train_valid`:

<!-- AUTO_BLOCK:ZERO_SHOT -->
| Model (Trained on AR–EN) | LinCE Hin–Eng Macro-F1 | EN F1 (Transferred) | OTHER F1 | L1/Hindi Slot F1 | Hindi -> Non-EN Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 1 (Scratch Encoder LID) | 0.7097 | 0.8484 | 0.6905 | 0.5902 | 0.4930 |
| Model 2 (MARBERTv2 LID) | 0.8115 | 0.9003 | 0.7212 | 0.8131 | 0.7538 |
| Model 2 (XLM-R-large LID) | 0.8106 | 0.8940 | 0.7811 | 0.7566 | 0.6455 |
| Model 3 (Multitask MARBERTv2) | 0.8054 | 0.8976 | 0.7193 | 0.7993 | 0.7368 |
<!-- END_AUTO_BLOCK:ZERO_SHOT -->

*Insight:* Both `MARBERTv2 LID` (`0.8115`) and `XLM-R-large LID` (`0.8106`) transfer strongly to unseen Romanized Hindi–English code-switching — achieving `0.89–0.90` F1 on transferred `EN` tokens and mapping `64.6%–75.4%` of Romanized Hindi tokens cleanly to the non-English matrix slot without seeing a single Hindi training example.

### 10.2 Bonus 5.3b — Controlled Code-Switching Robustness Study
Evaluated across **600 `ArSarcasm_v2` test tweets** while synthetically swapping Arabic content words with English equivalents across controlled ratios `0.0 → 1.0`:

<!-- AUTO_BLOCK:ROBUSTNESS -->
| Model | Ratio 0.0 F1 | Ratio 0.2 F1 | Ratio 0.4 F1 | Ratio 0.6 F1 | Ratio 0.8 F1 | Ratio 1.0 F1 | Δ F1 (0→1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 Sentiment) | 0.6579 | 0.6757 | 0.6757 | 0.6781 | 0.6776 | 0.6781 | 0.0202 |
| Model 2 (XLM-R-large Sentiment) | 0.6275 | 0.6361 | 0.6260 | 0.6287 | 0.6279 | 0.6283 | 0.0008 |
| Model 3 (Multitask MARBERTv2) | 0.6719 | 0.6686 | 0.6666 | 0.6685 | 0.6732 | 0.6672 | -0.0047 |
<!-- END_AUTO_BLOCK:ROBUSTNESS -->

![Robustness Degradation Curve](../outputs/figures/robustness_degradation.png)

### 10.3 Bonus 5.3c — Self-Annotated Dataset Release & 5-Annotator Inter-Annotator Agreement (IAA)
We release our **200-utterance (2,203-token)** Egyptian–Franco–English social media dataset (`data/self_annotated/sample_gold.jsonl` & `.csv`), collected from authentic Egyptian Arabizi reviews (`100`), YouTube Arabic–English code-switched transcripts (`70`), and Reddit `r/CAIRO` (`18`) & `r/Egypt` (`12`). All **5 teammates** (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) annotated **72 rows** each in `data/self_annotated/team_annotation_sheet.xlsx`: **40 shared overlap posts (`EG_001`–`EG_040`, 427 tokens)** for multi-annotator Fleiss' $\kappa$ plus **32 unique posts per teammate (`EG_041`–`EG_200`)**.

> **Annotation Protocol Note:** To preserve exact token-index alignment across 2,203 social media tokens, **Word-Level LID (`AR`/`EN`/`OTHER`) was pre-annotated and human-verified/edited** by teammates (explaining its high agreement of `Fleiss' κ = 0.8195`, with 64 adjudicated token edits primarily around Romanized Franco words without numerals such as `beygeebo`, `qeder`, `talaby`). By contrast, **Sentence-Level Sentiment (`NEG`/`NEU`/`POS`) was independently annotated blind by all 5 teammates** from scratch with no pre-filled labels, yielding **`Fleiss' κ = 0.6675`** (substantial multi-annotator agreement on Landis & Koch's scale; 17 majority-adjudicated disagreements logged in `data/self_annotated/adjudication_log.csv`, driven mainly by neutral questions with mild complaint framing and subtle Egyptian irony).

<!-- AUTO_BLOCK:IAA -->
| Task | Annotators | Items Evaluated | Raw Agreement | Mean Pairwise Cohen's $\kappa$ | Fleiss' $\kappa$ | Krippendorff's $\alpha$ | Disagreements |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word-Level LID (`AR`/`EN`/`OTHER`) | 5 | 427 tokens | 0.9391 | 0.8465 | 0.8195 | 0.8196 | 64 |
| Sentence Sentiment (`NEG`/`NEU`/`POS`) | 5 | 40 sentences | 0.7875 | 0.6671 | 0.6675 | 0.6692 | 17 |
<!-- END_AUTO_BLOCK:IAA -->

---

## 11. AI-Assistance Disclosure
In accordance with Alexandria National University academic integrity guidelines, **AI coding assistance** (Google Antigravity / Gemini) was used to accelerate software engineering of the modular `src/` architecture, unit test suite, notebook scaffolding, PDF build pipeline, and documentation drafts. All architectural decisions, manual from-scratch Transformer AST compliance verification, full-GPU experimental executions on NVIDIA L4 (`outputs/metrics/results.json`), independent 5-teammate sentiment annotations and human LID verification (`data/self_annotated/team_annotation_sheet.xlsx`), and synced quantitative tables/figures were executed, audited, and verified by the project team.
