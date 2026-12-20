# Cross-Lingual Code-Switching Analyzer: Comprehensive Technical Project Report

<!-- REPORT_COVER_START -->
<div class="cover-page">
  <div class="cover-banner">
    <div class="cover-uni">ALEXANDRIA NATIONAL UNIVERSITY</div>
    <div class="cover-course">Final Project Technical Report &middot; Natural Language Processing (Option 1)</div>
  </div>

  <div class="cover-title-area">
    <div class="cover-tag">COMPREHENSIVE TECHNICAL PROJECT REPORT</div>
    <h1 class="cover-title">Cross-Lingual Code-Switching Analyzer</h1>
    <p class="cover-subtitle">
      Word-Level Language Identification, Script &amp; Variant Normalization, and 3-Class Sentiment Analysis
      for Arabic&ndash;Franco&ndash;English Social Media Text
    </p>
  </div>

  <div class="cover-kpi-grid">
    <div class="kpi-box kpi-blue">
      <div class="kpi-val">0.9384</div>
      <div class="kpi-lbl">Best LID Macro-F1</div>
      <div class="kpi-sub">Model 3 XLM-R-large</div>
    </div>
    <div class="kpi-box kpi-teal">
      <div class="kpi-val">0.6692</div>
      <div class="kpi-lbl">Best Sentiment Macro-F1</div>
      <div class="kpi-sub">MARBERTv2 (M3: 0.6670)</div>
    </div>
    <div class="kpi-box kpi-green">
      <div class="kpi-val">+0.2123</div>
      <div class="kpi-lbl">Ablation 1 Sentiment Lift</div>
      <div class="kpi-sub">Franco Norm &rarr; Arabic</div>
    </div>
    <div class="kpi-box kpi-slate">
      <div class="kpi-val">&kappa; = 0.82 / 0.67</div>
      <div class="kpi-lbl">5-Annotator Team IAA</div>
      <div class="kpi-sub">200 Egyptian Posts</div>
    </div>
  </div>

  <div class="cover-section-label">PROJECT TEAM &amp; ANNOTATION ALLOCATION</div>
  <table class="cover-team-table">
    <thead>
      <tr>
        <th>Team Member</th>
        <th style="text-align:center;">Student ID</th>
        <th>Annotation Split (Team Egyptian Corpus)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Omar Elsayed</strong></td><td style="text-align:center;"><code>2305057</code></td><td>40 shared overlap posts + 32 unique posts (72 total)</td></tr>
      <tr><td><strong>Malak Gehad</strong></td><td style="text-align:center;"><code>2305249</code></td><td>40 shared overlap posts + 32 unique posts (72 total)</td></tr>
      <tr><td><strong>Yasser Ali Mohamed</strong></td><td style="text-align:center;"><code>2305268</code></td><td>40 shared overlap posts + 32 unique posts (72 total)</td></tr>
      <tr><td><strong>Mohamed Elsayed Mohamed Ahmed</strong></td><td style="text-align:center;"><code>2305273</code></td><td>40 shared overlap posts + 32 unique posts (72 total)</td></tr>
      <tr><td><strong>Mohamed Ashraf Fathy</strong></td><td style="text-align:center;"><code>2305181</code></td><td>40 shared overlap posts + 32 unique posts (72 total)</td></tr>
    </tbody>
  </table>

  <div class="cover-meta-grid">
    <div class="meta-item"><span class="meta-k">Training Hardware</span><span class="meta-v">NVIDIA L4 CUDA GPU (22.03 GB VRAM) &middot; PyTorch 2.14.1+cu130</span></div>
    <div class="meta-item"><span class="meta-k">Trained Artifacts</span><span class="meta-v">12 Full-GPU Checkpoints &middot; 19 Evaluation Plots &middot; 6 Notebooks</span></div>
    <div class="meta-item"><span class="meta-k">Companion Deliverables</span><span class="meta-v">IEEE Paper (<code>docs/paper.pdf</code>) &middot; Slides (<code>docs/presentation.pptx</code>) &middot; Streamlit + RAG</span></div>
    <div class="meta-item"><span class="meta-k">GitHub Repository</span><span class="meta-v"><a href="https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer">https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer</a></span></div>
  </div>
</div>
<!-- REPORT_COVER_END -->

## Executive Summary & Rubric Coverage

This technical report documents the complete system engineering, data auditing, modeling architectures, training diagnostics, controlled ablations, fine-grained error analysis, interactive web deployment, and research extensions of our **Cross-Lingual Code-Switching Analyzer** for mixed **Arabic script, Franco/Arabizi, and English** social media text. It accompanies our concise IEEE two-column research paper (`docs/paper.pdf`) and 11-slide widescreen presentation (`docs/presentation.pptx`) by providing full architectural specifications, hyperparameter configurations, preprocessing examples, implementation verification details, and a step-by-step reproducibility runbook.

> **Metric Integrity Guarantee:** Every single quantitative table in this report is programmatically synchronized from our master full-GPU evaluation ledger (`outputs/metrics/results.json`) via `src/evaluation/report_sync.py`. Zero metrics are hardcoded or estimated.

### Contents

| # | Section | Core Scope & Artifacts |
| :---: | :--- | :--- |
| **1** | Problem Statement, Linguistic Phenomena & Objectives | Egyptian code-switching examples, Franco phoneme numeral chart, 3 coupled NLP tasks |
| **2** | Datasets, Data Auditing & 5-Teammate Self-Annotated Corpus | 5 audited corpora, duplicate/null filtering, 200-utterance 5-rater annotation protocol, bias analysis |
| **3** | Preprocessing Pipeline, Splits & Subword Fertility Analysis | Before/after cleaning rules, user-grouped splitting, MARBERTv2 vs. XLM-R-large fertility |
| **4** | System Architectures & Implementation Engineering | Manual Model 1 (AST-verified), Model 2 (MARBERTv2 & XLM-R), Model 3 (Multitask), Ablations 1–2 |
| **5** | Experimental Setup, Hyperparameters & Training Diagnostics | L4 GPU budget, full hyperparameter table, 6 training curves, FP16 & calibration diagnostics |
| **6** | Experimental Results, Ablations & Fine-Grained Error Analysis | 12-model Master Table, 4 confusion matrices, Ablations 1–2, switch/script/dialect slicing, 8 verbatim cases |
| **7** | Comparative Discussion, Trade-Offs & Limitations | Paradigm trade-off matrix, production deployment recommendation, limitations & roadmap |
| **8** | Interactive Streamlit App & Documentation RAG (Bonuses 5.1–5.2) | 5-tab checkpoint-backed UI, Apple Silicon MPS-safe float32 fix, Hybrid TF-IDF + Dense RRF RAG |
| **9** | Research Extensions (Bonuses 5.3a, 5.3b & 5.3c) | Zero-shot LinCE Hindi–English, synthetic CS robustness study, 5-annotator Fleiss' $\kappa$ & dataset release |
| **10** | Reproducibility Runbook, Ethics & AI-Assistance Disclosure | Exact CLI commands, repository tree, automated pytest audit, ethics, AI disclosure & references |

### Rubric Requirement Coverage Matrix

| Rubric Requirement | Implementation & Codebase Module | Headline Verified Outcome |
| :--- | :--- | :--- |
| **Model 1 — From-Scratch Transformer** | `src/models/scratch_transformer.py` (0 `nn.Transformer*` / `nn.MultiheadAttention`, AST-enforced in `tests/test_scratch_transformer.py`) | **1A Norm:** CER `0.2676`, Char-F1 `0.8593` (`4.02M`) · **1B LID:** `0.8851` → `0.9135` w/ Char-CNN (`3.56M`) · **1C Sent:** `0.5217` |
| **Model 2 — Fine-Tuned Multilingual** | `src/models/pretrained_separate.py`, `src/training/trainer_pretrained.py` (`UBC-NLP/MARBERTv2` & `FacebookAI/xlm-roberta-large`) | **MARBERTv2:** LID `0.9349`, Sent **`0.6692`** · **XLM-R-large:** LID `0.9358`, Sent `0.6290` |
| **Model 3 — Joint Multitask Model** | `src/models/multitask_model.py`, `src/training/trainer_multitask.py` (shared backbone + dual heads + balanced gradient accumulation) | **XLM-R-large:** LID **`0.9384`** (#1 overall), Sent `0.6335` · **MARBERTv2:** LID `0.9363`, Sent `0.6670` (50% fewer params) |
| **Ablation 1 — Franco Normalization** | `src/data/normalizer.py` (`FrancoDialectNormalizer` combining Lexicon + Model 1A Seq2Seq + rule fallback + English gate) | Boosts code-switched Sentiment by **`+0.1779`** (MARBERTv2) and **`+0.2123`** (Multitask MARBERTv2) |
| **Ablation 2 — Character-Level Fusion** | `src/models/char_features.py` (`CharCNNEncoder` & `CharBiLSTMEncoder` via gated residual fusion) | Boosts Model 1 Scratch LID by **`+0.0284`** (`0.8851 → 0.9135`); `-0.0025` on WordPiece MARBERTv2 |
| **Mandatory Error Analysis** | `src/evaluation/error_analysis.py` (Switch boundary, Script type, Arabic dialect + verbatim qualitative ledger) | `-5.15 pts` switch-point Acc drop; Script: Arabic `98.91%`, EN `98.02%`, Arabizi `94.51%`, Other `86.20%`; Dialect: MSA `0.6878` vs. Egypt `0.5172` |
| **Executed Submission Notebooks** | `notebooks/01_` through `05_*.ipynb` + `colab_full_training_launcher.ipynb` | All 5 notebooks executed cleanly with 19 embedded plots and zero tracebacks |
| **Bonus 5.1 — Interactive Web App** | `src/app/streamlit_app.py`, `src/app/inference.py` (5 tabs, strictly checkpoint-backed, MPS-safe float32 CPU fallback) | Live LID chips, real-time Ablation 1 toggle, tokenizer comparator, batch upload & feedback logging |
| **Bonus 5.2 — Documentation RAG** | `src/rag/knowledge_base.py`, `src/rag/pipeline.py` (Hybrid TF-IDF + multilingual dense embeddings with Reciprocal Rank Fusion) | Grounded inline source citations + expandable chunks with lexical, dense, and RRF scores |
| **Bonus 5.3a — Zero-Shot Transfer** | `src/evaluation/zero_shot.py` on LinCE Hindi–English (744 dev sentences / 15,446 tokens) | **`0.8115`** Macro-F1 (MARBERTv2 LID) & `0.8106` (XLM-R-large LID) with zero Hindi training data |
| **Bonus 5.3b — CS Robustness** | `src/evaluation/robustness.py` (600 ArSarcasm-v2 test tweets across swap ratios $r \in [0.0, 1.0]$) | All 3 sentiment models stay stable within `[-0.0047, +0.0202]` $\Delta$F1 and `< 5%` flip rate |
| **Bonus 5.3c — Dataset & 5-Rater IAA** | `data/self_annotated/`, `scripts/import_google_sheet_annotations.py`, `src/evaluation/iaa.py`, `docs/annotation_guidelines.md` | 200 Egyptian posts (2,203 tokens); **Fleiss' $\kappa = 0.8195$** (verified LID) & **`0.6675`** (blind 5-rater Sentiment) |

---

## 1. Problem Statement, Linguistic Phenomena & Project Objectives

### 1.1 The Egyptian Arabic–Franco–English Code-Switching Challenge

Social media users across Egypt and the wider Arab world routinely alternate between **Modern Standard Arabic (MSA)**, **Egyptian Colloquial Arabic (ECA)**, **English**, and **Franco / Arabizi** (Romanized Arabic employing ASCII digits to encode Arabic pharyngeal and emphatic consonants) within a single utterance. A canonical real-world example illustrates all three linguistic layers simultaneously:

> **Example Utterance:** `"el movie كانت gamda gedan"`
> 1. **Word-Level LID:** `el` (`AR`) · `movie` (`EN`) · `كانت` (`AR`) · `gamda` (`AR`) · `gedan` (`AR`)
> 2. **Script & Variant Normalization:** `"ال movie كانت جامدة جدا"` (transliterates Franco words into Arabic while protecting the English token `movie`)
> 3. **Downstream 3-Class Sentiment:** `POS` (Positive)

In addition to Latin-script Arabizi, Egyptian posts frequently include **phonetically Arabicized English loanwords** written in Arabic script—such as `الموفي` (*the movie*), `اوفر ريتد` (*overrated*), and `تيك ات ايزي` (*take it easy*)—plus informal spelling elongations (`gamdaaaaa`), dialectal negations (`msh`, `مش`), and heavy Egyptian sarcasm that flips surface polarity.

### 1.2 Arabizi / Franco Phoneme Numeral Mapping

Naive English preprocessing pipelines strip numeric characters from alphabetic tokens, immediately corrupting Arabizi roots. Table 1 documents the phoneme numeral mapping preserved throughout our pipeline.

| Arabizi Digit | Arabic Letter | Phonetic Role | Concrete Franco Examples → Normalized Arabic |
| :---: | :---: | :--- | :--- |
| `2` | `ء` / `أ` / `ق` | Glottal stop (Egyptian `ق`) | `so2al` → `سؤال`, `delwa2ti` → `دلوقتي`, `2alby` → `قلبي` |
| `3` | `ع` | Voiced pharyngeal fricative | `3ayez` → `عايز`, `3ashan` → `عشان`, `ba3d` → `بعد` |
| `5` | `خ` | Voiceless velar fricative | `5alas` → `خلاص`, `ta2a5ar` → `تأخر`, `5adamat` → `خدمات` |
| `6` | `ط` | Voiceless emphatic stop | `6ayeb` → `طيب`, `ma63am` → `مطعم` |
| `7` | `ح` | Voiceless pharyngeal fricative | `7aga` → `حاجة`, `7elwa` → `حلوة`, `sa7by` → `صاحبي` |
| `8` | `غ` | Voiced velar fricative | `8aly` → `غالي`, `sh8al` → `شغال` |
| `9` | `ص` / `ق` | Emphatic / uvular consonant | `9a7` → `صح`, `9adig` → `صديق` |

### 1.3 Core Project Objectives

Our engineering objectives are fourfold:
1. **Solve three coupled cross-lingual NLP tasks end-to-end:** Word-Level LID (`AR`, `EN`, `OTHER`), Script/Variant Normalization (Franco → Arabic script), and 3-Class Sentiment Analysis (`NEG`, `NEU`, `POS`).
2. **Conduct a controlled comparison across three architectural paradigms:** a 100% manual From-Scratch PyTorch Transformer (**Model 1**), separately fine-tuned multilingual pretrained encoders (**Model 2**: `MARBERTv2` and `XLM-RoBERTa-large`), and a parameter-efficient Shared-Encoder Joint Multitask model (**Model 3**).
3. **Quantify causal linguistic mechanisms through two mandatory ablations and deep error slicing:** Franco normalization (**Ablation 1**), gated character-level CNN/BiLSTM fusion (**Ablation 2**), and slicing by switch boundary, script type, and Arabic dialect.
4. **Deliver production-ready interactive tools and research extensions:** a checkpoint-backed Streamlit app, a documentation-grounded Hybrid RAG chatbot, zero-shot Hindi–English transfer evaluation, synthetic code-switching robustness analysis, and a 5-annotator Egyptian dataset release with full IAA verification.

---

## 2. Datasets, Data Auditing & 5-Teammate Self-Annotated Corpus

### 2.1 Public Benchmark Corpora & Automated Auditing

Every public dataset is loaded from reproducible Hugging Face Parquet distributions via `src/data/loaders.py`, audited for null rows and exact duplicates, and partitioned without author leakage.

| Corpus | Task | Raw Scale | Cleaning & Audit Actions | Final Splits | Label Schema |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HaifaCLG/Arabizi** | Word-Level LID | 29,810 token rows | Filtered 1 null token & 5 duplicate sentences; user-grouped split (`GroupShuffleSplit`) | 2,638 clean sents / 29,766 tokens (1,883 / 382 / 373) | `AR` (7,530: 4,859 Arabizi + 2,671 Arabic), `EN` (16,535), `OTHER` (5,701) |
| **Arabizi-MSA + ArabiziKit** | Script Normalization | 36,236 raw train pairs | Filtered malformed/duplicate pairs; sampled 25,000 train pairs for L4 full run + Kit dialectal eval | 25,000 train, 4,024 val, 48 Egyptian test + 97 Kit eval | Parallel Latin/Arabizi → Arabic script |
| **ArSarcasm-v2** | 3-Class Sentiment | 12,548 train / 3,000 test | Removed 66 train & 5 test duplicates; stratified train/val split | 10,609 train, 1,873 val, 2,995 clean test tweets | `NEG` (36.8%), `NEU` (45.8%), `POS` (17.4%) + 5 dialects + sarcasm flag |
| **LinCE Hindi–English** | Zero-Shot LID | 744 dev sentences | Mapped Romanized Hindi (`lang2`) → Slot 0 (`AR`/L1), `lang1` → `EN`, rest → `OTHER` | 744 dev sents / 15,446 tokens | Hindi/L1 (3,306), `EN` (8,997), `OTHER` (3,143) |
| **Team Egyptian Corpus** | Eval & 5-Rater IAA | 200 Egyptian social posts | Imported 5-tab `.xlsx` via `import_google_sheet_annotations.py`; adjudicated 64 LID & 17 Sent edits | 200 posts / 2,203 tokens (40 shared overlap + 160 unique) | `AR` (1,780), `EN` (251), `OTHER` (172); `NEU` 116, `NEG` 43, `POS` 41 |

![EDA Label, Script, and Dialect Distributions Across HaifaCLG/Arabizi and ArSarcasm-v2](../outputs/figures/eda_distributions.png)

### 2.2 5-Teammate Self-Annotated Egyptian Corpus & Annotation Protocol

To evaluate models on authentic contemporary Egyptian code-switching rather than relying exclusively on historical benchmarks, all five team members annotated a **200-utterance (2,203-token) Egyptian–Franco–English corpus** stored in `data/self_annotated/`:

- **Source Composition:** 100 authentic Egyptian Arabizi product/restaurant reviews, 70 Arabic–English code-switched YouTube transcripts, 18 Egyptian Reddit posts (`r/CAIRO`), and 12 Egyptian Reddit posts (`r/Egypt`), comprising **135 intra-sentential code-switched posts** and **65 monolingual Arabic/Arabizi posts**.
- **Workbook & Overlap Design:** Constructed a 5-tab Excel workbook (`data/self_annotated/team_annotation_sheet.xlsx`, tabs `Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) assigning **72 posts per annotator**: **40 identical shared overlap posts (427 tokens)** evaluated across all five teammates for Inter-Annotator Agreement, plus **32 disjoint unique posts** per annotator ($40 + 5 \times 32 = 200$ unique gold posts).

> **Transparent Annotation Protocol Note:** To preserve strict 1-to-1 whitespace token alignment across 2,203 informal tokens, **word-level LID tags were pre-annotated and human-verified/edited** by each teammate (supporting both full tags `AR EN OTHER` and single-letter shorthand `a/e/o`). Conversely, **sentence-level sentiment labels (`NEG`, `NEU`, `POS`) were independently annotated completely blind** by all five teammates with zero pre-filled suggestions and zero cross-discussion prior to adjudication. Full rules are documented in `docs/annotation_guidelines.md`.

### 2.3 Dataset Limitations, Biases & Engineering Mitigations

| Structural Bias / Limitation | Empirical Evidence in Audited Splits | Applied Engineering Mitigation |
| :--- | :--- | :--- |
| **Sentiment Class Imbalance** | `ArSarcasm-v2` train has only `17.4%` `POS` (1,848) vs. `36.8%` `NEG` (3,901) & `45.8%` `NEU` (4,860) | Applied square-root inverse-frequency class weights ($\sqrt{N / (C \cdot n_c)}$) to CrossEntropyLoss |
| **LID Language Skew** | `HaifaCLG/Arabizi` is `55.5%` `EN` (English-matrix Reddit threads) vs. `25.3%` `AR` & `19.2%` `OTHER` | Tracked **Macro-F1** (equal class weight) as primary selection metric alongside Weighted-F1 |
| **Arabic Dialect Skew** | `ArSarcasm-v2` favors MSA (`68.2%`) & Egyptian (`21.2%`); Maghrebi has only `0.3%` ($n = 2$ test tweets) | Performed explicit 5-dialect error slicing and reported exact per-dialect support counts |
| **Sarcasm & Irony Inversion** | ~17% of `ArSarcasm-v2` tweets are sarcastic, inverting surface positive vocabulary | Leveraged `MARBERTv2` (pretrained on 1B Arabic social tweets) + documented failure cases in Section 6.4 |
| **Non-Standard Franco Orthography** | Multiple Latin variants per word (`3ayez`, `3ayz`, `ayez`) cause OOV/subword splits | Built hybrid `FrancoDialectNormalizer` (Ablation 1) + gated `CharCNNEncoder` (Ablation 2) |

---

## 3. Preprocessing Pipeline, Splitting Strategy & Subword Tokenizer Analysis

### 3.1 Language- and Script-Aware Preprocessing Rules

Implemented in `src/data/preprocessing.py`, our text cleaner avoids destructive English heuristics and enforces four strict cross-lingual safeguards:

| Transformation Rule | Raw Social Media Input | Cleaned Model Output | Linguistic Rationale |
| :--- | :--- | :--- | :--- |
| **Franco Numeral Preservation** | `ana 3ayez 7aga delwa2ti` | `ana 3ayez 7aga delwa2ti` | Digits inside Latin words encode Arabic consonants (`ع`, `ح`, `ء`) |
| **Elongation Capping** | `el movie gamdaaaaaa!!!` | `el movie gamdaa!!` | Reduces vocabulary sparsity while keeping emphatic sentiment cues |
| **Social Token Normalization** | `@user check https://t.co/x #Cairo` | `<USER> check <URL> Cairo` | Prevents memorization of handles/URLs while keeping hashtag content |
| **Arabic Tatweel & Zero-Width Cleanup** | `كـــانت جــامدة` | `كانت جامدة` | Unifies stretched Arabic letters without altering root semantics |

### 3.2 Anti-Leakage Splitting Strategy

- **User-Grouped LID Splits:** `HaifaCLG/Arabizi` posts from the same author share writing style, handles, and Arabizi spelling idiosyncrasies. We partition using `GroupShuffleSplit` keyed by `(platform, author)` after exact sentence deduplication, guaranteeing **zero author or string overlap** across Train (1,883), Validation (382), and Test (373).
- **Deduplicated Stratified Sentiment Splits:** `ArSarcasm-v2` removes 66 train duplicates and 5 test duplicates prior to stratified 85/15 Train/Validation splitting (preserving the official held-out test set untouched).

### 3.3 Subword Tokenizer Fertility Analysis (MARBERTv2 vs. XLM-RoBERTa-large)

Using `src/evaluation/tokenizer_analysis.py`, we benchmarked subword fertility (mean subwords per whitespace token) and split rates across all 275 Arabic-script, 729 Arabizi, and 2,784 English tokens in the full `HaifaCLG/Arabizi` test split.

<!-- AUTO_BLOCK:TOKENIZER_ANALYSIS -->
| Pretrained Tokenizer | Vocab Size | Arabic Script Fertility ↓ | Franco / Arabizi Fertility ↓ | English Fertility ↓ | Franco Split Rate ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UBC-NLP/MARBERTv2 | 100,000 | 1.127 | 2.195 | 1.495 | 0.708 |
| FacebookAI/xlm-roberta-large | 250,002 | 1.851 | 1.997 | 1.208 | 0.667 |
<!-- END_AUTO_BLOCK:TOKENIZER_ANALYSIS -->

| Diagnostic Word | Script | MARBERTv2 WordPiece Split | XLM-RoBERTa-large SentencePiece Split |
| :--- | :--- | :--- | :--- |
| `كانت` | Arabic Script | `['كانت']` (1 piece) | `['▁كانت']` (1 piece) |
| `جامدة` | Arabic Script | `['جامدة']` (1 piece) | `['▁جام', 'دة']` (2 pieces) |
| `3ayez` | Franco / Arabizi | `['3', '##ay', '##ez']` (3 pieces) | `['▁3', 'aye', 'z']` (3 pieces) |
| `delwa2ti` | Franco / Arabizi | `['del', '##wa', '##2', '##ti']` (4 pieces) | `['▁del', 'wa', '2', 'ti']` (4 pieces) |
| `overrated` | English | `['over', '##rate', '##d']` (3 pieces) | `['▁over', 'rat', 'ed']` (3 pieces) |

![Subword Fertility Comparison Between MARBERTv2 and XLM-RoBERTa-large](../outputs/figures/tokenizer_fertility.png)

> **Key Architectural Takeaway:** MARBERTv2 preserves Arabic morphology almost one-to-one (`1.127` fertility) yet shatters 70.8% of Franco words (`2.195` fertility). XLM-RoBERTa-large reverses this trade-off—encoding English (`1.208`) and Franco (`1.997`) more compactly while fragmenting Arabic script (`1.851`). This exact asymmetry explains why XLM-R wins word-level LID whereas MARBERTv2 dominates Arabic sentiment and surges by `+0.1779` to `+0.2123` once Franco tokens are normalized into Arabic script!

---

## 4. System Architectures & Implementation Engineering

### 4.1 Model 1 — From-Scratch PyTorch Transformer (`src/models/scratch_transformer.py`)

Model 1 implements a complete Encoder–Decoder Transformer from scratch using strictly primitive PyTorch modules (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `torch.matmul`, `F.softmax`).

> **Strict Automated Compliance Audit:** `tests/test_scratch_transformer.py::test_strict_no_prohibited_pytorch_transformer_modules` parses the Python AST of `src/models/scratch_transformer.py` on every test run and asserts **zero** references to `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`, or `nn.MultiheadAttention`.

| Custom Module | Mathematical & Engineering Implementation |
| :--- | :--- |
| `SinusoidalPositionalEncoding` | Deterministic $\sin/\cos$ buffer added to $\sqrt{d_{\text{model}}}$-scaled token embeddings |
| `make_padding_mask` & `make_causal_mask` | Explicit boolean masks `(B, 1, 1, L)` and lower-triangular `(1, 1, T, T)` verified by zero-future-leakage unit test |
| `ScaledDotProductAttention` | Manual $QK^\top / \sqrt{d_k}$ with **FP16-safe mask sentinel** (`-1e4` in FP16, `-1e9` in FP32) preventing AMP NaN overflow |
| `ScratchMultiHeadAttention` | Manual `W_q, W_k, W_v, W_o` linear projections with `(B, H, L, d_k)` tensor reshaping and merging |
| `ScratchEncoderLayer` & `ScratchDecoderLayer` | Pre-LayerNorm residual architecture (`x + Drop(SubLayer(LN(x)))`) with GELU position-wise FFN |
| **Model 1A (`ScratchSeq2SeqNormalizer`)** | Full character-level Encoder–Decoder normalizer supporting greedy decoding and manual length-penalized beam search ($k = 4$, GNMT length penalty) + Arabic orthographic exact-match & word-accuracy metrics |
| **Model 1B (`ScratchEncoderLID`)** | Word-level Encoder LID classifier (`AR`/`EN`/`OTHER`), optionally fused with `CharCNNEncoder` or `CharBiLSTMEncoder` |
| **Model 1C (`ScratchEncoderSentiment`)** | Attention-masked mean-pooled Encoder baseline for 3-class sentiment (`NEG`/`NEU`/`POS`) |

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

Model 2 independently fine-tunes two contrasting pretrained Transformer families:
- **`UBC-NLP/MARBERTv2`** (~163M parameters): Arabic-specialized BERT architecture pretrained on 1 billion Arabic social media tweets (rich coverage of Egyptian, Gulf, and Levantine dialectal sentiment).
- **`FacebookAI/xlm-roberta-large`** (~560M parameters): 24-layer multilingual RoBERTa pretrained across 100 languages on 2.5 TB CommonCrawl (strong cross-lingual English/Latin alignment).

For **Model 2A (Word-Level LID)**, whitespace word labels are assigned strictly to the **first subword** of each word, while continuation subwords and special tokens receive ignore index `-100`. For **Model 2B (3-Class Sentiment)**, we blend the `[CLS]` token representation with attention-masked mean pooling (`0.5 * h_cls + 0.5 * h_mean`) into a 2-layer GELU MLP trained with square-root inverse-frequency class weights.

### 4.3 Model 3 — Shared-Encoder Joint Multitask Architecture (`src/models/multitask_model.py`)

Model 3 shares a single pretrained encoder (`MARBERTv2` or `XLM-RoBERTa-large`) across both tasks simultaneously:
- **Token-Level LID Head:** Projects per-token contextual states $(B, L, H)$ directly into 3 LID logits (`AR`, `EN`, `OTHER`).
- **Sentence-Level Sentiment Head:** Pools blended `[CLS]` + masked-mean features $(B, H)$ into 3 sentiment logits (`NEG`, `NEU`, `POS`).
- **Balanced Interleaved Training (`src/training/trainer_multitask.py`):** Because Sentiment (10,609 train tweets) outnumbers LID (1,883 train sentences) by 5.6×, each optimizer step accumulates gradients from **one LID mini-batch and one Sentiment mini-batch** (`loss = w_lid * L_lid + w_sent * L_sent`), preventing the larger corpus from drowning out token-boundary representations while cutting deployed memory by **50%**.

```mermaid
flowchart TD
    IN["Input Mixed-Script Text"] --> TOK["Pretrained Subword Tokenizer + Optional Char IDs"]
    TOK --> ENC["Shared Pretrained Encoder (MARBERTv2 / XLM-RoBERTa-large)"]
    ENC --> FUSE["Optional Gated Char-CNN / Char-BiLSTM Fusion (Ablation 2)"]
    FUSE -->|"Per-Token States (B, L, H)"| LID["Token LID Head -> AR / EN / OTHER"]
    FUSE -->|"Blended [CLS] + Masked Mean Pool (B, H)"| SENT["Sentiment MLP Head -> NEG / NEU / POS"]
```

### 4.4 Ablation 1 & Ablation 2 Engineering Designs

- **Ablation 1 (`FrancoDialectNormalizer` in `src/data/normalizer.py`):** Applies a strict Franco-vs-English preservation gate (`is_franco_token` checking Arabizi numerals, Egyptian prefixes/patterns, and an English safelist) before routing Franco tokens through a 3-tier transliteration cascade: (1) high-precision Egyptian Franco lexicon → (2) trained neural Model 1A Seq2Seq checkpoint → (3) deterministic phoneme rule fallback, keeping 1-to-1 token alignment for LID and leaving genuine English words completely untouched.
- **Ablation 2 (`src/models/char_features.py`):** Encodes each word's character sequence (up to 20 chars) via either a multi-kernel **Char-CNN** ($k \in \{2, 3, 4, 5\}$, max-over-time pooling) or a bidirectional **Char-BiLSTM**, fused into word/subword embeddings via a learned sigmoid gate:
  $$h' = \text{LayerNorm}\big(h + g \odot W[h; c]\big), \qquad g = \sigma\big(W_g[h; c]\big)$$

---

## 5. Experimental Setup, Hyperparameters & Training Diagnostics

### 5.1 Hardware Environment & Hyperparameter Configuration

All twelve full-scale checkpoints were trained end-to-end on an **NVIDIA L4 CUDA GPU (22.03 GB VRAM, PyTorch 2.14.1+cu130, Python 3.12)** with deterministic global seed `42` (`configs/default.yaml`, `--mode full`).

| Model Group | Precision | Batch / Accum (Eff.) | Learning Rate | Scheduler & Warmup | Epochs (Max / Ran) | Regularization & Key Settings |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **Model 1A (Seq2Seq Norm)** | `fp32` | `64 / 1 (64)` | `5e-4` | Cosine + 10% warmup | `15 / 15` | `d=256`, 4 heads, 3+3 layers, dropout `0.15`, label smoothing `0.05`, 25k pairs |
| **Model 1B (Scratch LID ± Char)** | `fp32` | `32 / 1 (32)` | `1e-3` | Cosine + 10% warmup | `15 / 11–12` | `d=256`, 4 heads, 3 layers, dropout `0.20`, early stopping on val Macro-F1 |
| **Model 1C (Scratch Sentiment)** | `fp32` | `32 / 1 (32)` | `1e-3` | Cosine + 10% warmup | `12 / 7` | `d=256`, 4 heads, 3 layers, $\sqrt{1/f}$ class weights |
| **Model 2A/2B (MARBERTv2)** | `fp16` | `32 / 1 (32)` | `3e-5` | Cosine + 10% warmup | `5 / 4–5` | AdamW (`wd=0.01`, no decay on bias/LN), max $L_2$ grad norm `1.0` |
| **Model 2A/2B (XLM-R-large)** | `fp16` | `8 / 4 (32)` | `1.5e-5` | Cosine + 10% warmup | `5 / 5` | Gradient checkpointing enabled; peak VRAM `~10.5 GB` |
| **Model 3 (Multitask MARBERTv2)** | `fp16` | `16+16 / 1` | `3e-5` | Cosine + 10% warmup | `5 / 5` | Balanced 1-LID + 1-Sent interleaved step; peak VRAM `~4.6 GB` |
| **Model 3 (Multitask XLM-R-large)** | `fp16` | `8+8 / 4` | `1.5e-5` | Cosine + 10% warmup | `5 / 5` | Gradient checkpointing; peak VRAM `10.45 GB`; total `2,687s` |

### 5.2 Key Engineering Lessons & Confidence Calibration Diagnostics

> **Why Model 3's Validation Loss Rises Slightly After Epoch 2 While Macro-F1 Peaks:** Across both Joint Multitask models (Figures 9–10 below), validation cross-entropy increases modestly after Epoch 2 (`0.8055 → 1.0786` on MARBERTv2; `0.7893 → 0.9354` on XLM-R-large), yet combined validation Macro-F1 continues improving to its optimum at Epochs 3–4 (`0.8414` and `0.8416`, respectively). This is classic neural **confidence calibration** (Guo et al., 2017): later epochs sharpen predicted logit magnitudes, increasing negative log-likelihood penalty on ambiguous/sarcastic tweets while tightening the class decision boundary and raising Macro-F1. Selecting checkpoints by validation Macro-F1 rather than raw cross-entropy directly captures the highest-accuracy model.

![Model 1A Scratch Seq2Seq Normalizer Training Curve](../outputs/figures/loss_model1_norm.png)

![Model 1B Scratch Encoder LID + Char-CNN Training Curve](../outputs/figures/loss_model1_lid_char_cnn.png)

![Model 2A MARBERTv2 LID Training Curve](../outputs/figures/loss_model2_marbert_lid.png)

![Model 2A XLM-RoBERTa-large LID Training Curve](../outputs/figures/loss_model2_xlmr_lid.png)

![Model 3 Joint Multitask MARBERTv2 Training Curve](../outputs/figures/loss_model3_multitask_marbert.png)

![Model 3 Joint Multitask XLM-RoBERTa-large Training Curve](../outputs/figures/loss_model3_multitask_xlmr.png)

---

## 6. Experimental Results, Controlled Ablations & Fine-Grained Error Analysis

### 6.1 Master Quantitative Comparison (All 12 Full-GPU Checkpoints)

<!-- AUTO_BLOCK:MASTER_COMPARISON -->
| Model | Backbone | LID Macro-F1 ↑ | LID W-F1 ↑ | Sent Macro-F1 ↑ | Norm CER ↓ | Norm Char-F1 ↑ | Params (M) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 1A (Scratch Enc-Dec Norm) | From-Scratch Transformer Enc-Dec | — | — | — | **0.2676** | **0.8593** | 4.02 | 214.5 |
| Model 1B (Scratch Enc LID) | From-Scratch Encoder | 0.8851 | 0.9094 | — | — | — | 3.36 | 12.5 |
| Model 1B + Char-CNN (Ablation 2) | From-Scratch Encoder + Char-CNN | 0.9135 | 0.9313 | — | — | — | 3.56 | 16.6 |
| Model 1B + Char-BiLSTM (Ablation 2) | From-Scratch Encoder + Char-BILSTM | 0.9099 | 0.9293 | — | — | — | 3.56 | 13.4 |
| Model 1C (Scratch Enc Sentiment) | From-Scratch Encoder (Sentiment) | — | — | 0.5217 | — | — | 6.74 | 48.0 |
| Model 2A (MARBERTv2 LID) | UBC-NLP/MARBERTv2 | 0.9349 | 0.9497 | — | — | — | 162.84 | 54.9 |
| Model 2A + Char-CNN (Ablation 2) | UBC-NLP/MARBERTv2 | 0.9324 | 0.9484 | — | — | — | 164.16 | 58.5 |
| Model 2B (MARBERTv2 Sentiment) | UBC-NLP/MARBERTv2 | — | — | **0.6692** | — | — | 163.14 | 221.9 |
| Model 2A (XLM-R-large LID) | FacebookAI/xlm-roberta-large | 0.9358 | 0.9517 | — | — | — | 559.89 | 303.7 |
| Model 2B (XLM-R-large Sentiment) | FacebookAI/xlm-roberta-large | — | — | 0.6290 | — | — | 560.42 | 1565.9 |
| Model 3 (Joint Multitask MARBERTv2) | UBC-NLP/MARBERTv2 | 0.9363 | 0.9511 | 0.6670 | — | — | 163.14 | 432.9 |
| Model 3 (Joint Multitask XLM-R-large) | FacebookAI/xlm-roberta-large | **0.9384** | **0.9533** | 0.6335 | — | — | 560.42 | 2687.0 |
<!-- END_AUTO_BLOCK:MASTER_COMPARISON -->

*Note on Model 1A Normalization Metrics:* On the 48-sentence Egyptian Arabizi test set, Model 1A reaches **0.2676 CER** and **0.8593 Char-F1** (`WER = 0.7556`). Whole-sentence strict exact match is `0.0000` because multi-word Arabic references exhibit benign orthographic variation (alef hamza `أ/إ/ا`, taa-marbuta `ة/ه`, final yaa `ى/ي`, and optional diacritics). To support deeper evaluation, `src/evaluation/metrics.py` also provides `normalize_arabic_orthography`, orthographic exact match, and word-level accuracy alongside manual beam search (`beam_size=4`).

![Model 2A MARBERTv2 LID Confusion Matrix](../outputs/figures/cm_model2_marbert_lid.png)

![Model 2B MARBERTv2 Sentiment Confusion Matrix](../outputs/figures/cm_model2_marbert_sent.png)

![Model 3 Joint Multitask MARBERTv2 LID Confusion Matrix](../outputs/figures/cm_model3_lid.png)

![Model 3 Joint Multitask MARBERTv2 Sentiment Confusion Matrix](../outputs/figures/cm_model3_sent.png)

### 6.2 Ablation 1 — Impact of Franco-to-Arabic Normalization

<!-- AUTO_BLOCK:ABLATION_1 -->
| Evaluation Split & Model | Raw Macro-F1 | Normalized Macro-F1 | Δ Macro-F1 | Raw Franco Acc | Norm Franco Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 LID) — HaifaCLG Test | 0.9189 | 0.9029 | -0.0160 | 0.9684 | 0.9342 |
| Model 2 (MARBERTv2 LID) — Self-Annotated | 0.8771 | 0.8644 | -0.0127 | 0.9850 | 0.9900 |
| Model 2 (MARBERTv2 Sentiment) — Self-Annotated | 0.6884 | **0.8663** | **+0.1779** | — | — |
| Model 3 (Multitask LID) — Self-Annotated | 0.8771 | 0.8201 | -0.0570 | 0.9850 | 0.8850 |
| Model 3 (Multitask Sentiment) — Self-Annotated | 0.6132 | **0.8255** | **+0.2123** | — | — |
<!-- END_AUTO_BLOCK:ABLATION_1 -->

> **Ablation 1 Diagnosis:** Franco normalization delivers our largest single downstream improvement: **+0.1779 Sentiment Macro-F1** on separate MARBERTv2 (`0.6884 → 0.8663`) and **+0.2123** on Joint Multitask MARBERTv2 (`0.6132 → 0.8255`). Transliterating Romanized polarity words (`gamda`, `zaft`, `7elwa`, `we7esh`) back into Arabic reconnects MARBERTv2 to its 1-billion-tweet Arabic pretraining. For LID classifiers trained directly on raw Arabizi, pre-normalizing introduces slight transliteration drift (`-0.0160` on HaifaCLG Test)—confirming that **LID should run on raw mixed text while Sentiment benefits dramatically from Franco normalization**.

### 6.3 Ablation 2 — Impact of Character-Level Features (Char-CNN & Char-BiLSTM)

<!-- AUTO_BLOCK:ABLATION_2 -->
| Model Family | Without Char (Macro-F1) | + Char-CNN (Macro-F1) | + Char-BiLSTM (Macro-F1) | Best Δ Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Model 1 — Scratch Encoder LID | 0.8851 | **0.9135** | 0.9099 | **+0.0284** |
| Model 2 — MARBERTv2 LID | **0.9349** | 0.9324 | — | -0.0025 |
<!-- END_AUTO_BLOCK:ABLATION_2 -->

> **Ablation 2 Diagnosis:** Gated Char-CNN fusion adds only `+0.20M` parameters (`3.36M → 3.56M`, `+4.1s` training time) yet boosts from-scratch LID by **+0.0284** (`0.8851 → 0.9135`), rescuing out-of-vocabulary Franco spelling variants via direct phoneme-digit and character n-gram filters. On MARBERTv2, WordPiece already breaks 70.8% of Franco tokens into sub-character fragments (`2.195` fertility), explaining the negligible `-0.0025` difference.

### 6.4 Fine-Grained Error Slicing & Verbatim Qualitative Examples

<!-- AUTO_BLOCK:ERROR_ANALYSIS -->
| Slicing Dimension | Slice | Performance (Macro-F1 / Accuracy) | Support |
| :--- | :--- | :---: | :---: |
| Switch Pattern (Sentence) | inter_sentential | F1=0.5079 / Acc=0.6667 | 6 tokens |
| Switch Pattern (Sentence) | intra_sentential | F1=0.9085 / Acc=0.9303 | 1191 tokens |
| Switch Pattern (Sentence) | monolingual_ar | F1=0.5943 / Acc=0.9332 | 629 tokens |
| Switch Pattern (Sentence) | monolingual_en | F1=0.6334 / Acc=0.9684 | 2750 tokens |
| Switch Pattern (Sentence) | other_only | F1=0.3099 / Acc=0.8689 | 61 tokens |
| Switch Boundary (Token) | at_switch_point | F1=0.6220 / Acc=0.9027 | 185 tokens |
| Switch Boundary (Token) | non_switch_token | F1=0.9388 / Acc=0.9542 | 4452 tokens |
| Script Type | arabic_script | Acc=0.9891 | 275 tokens |
| Script Type | arabizi | Acc=0.9451 | 729 tokens |
| Script Type | latin_english | Acc=0.9802 | 2727 tokens |
| Script Type | other_ne_punct | Acc=0.8620 | 906 tokens |
| Dialect (Sentiment) | egypt | F1=0.5172 / Acc=0.6656 | 305 tweets |
| Dialect (Sentiment) | gulf | F1=0.6376 / Acc=0.6511 | 321 tweets |
| Dialect (Sentiment) | levant | F1=0.5740 / Acc=0.6596 | 47 tweets |
| Dialect (Sentiment) | magreb | F1=0.2222 / Acc=0.5000 | 2 tweets |
| Dialect (Sentiment) | msa | F1=0.6878 / Acc=0.7259 | 2320 tweets |
<!-- END_AUTO_BLOCK:ERROR_ANALYSIS -->

Three actionable diagnostic patterns stand out:
1. **Switch-Point Boundary Penalty (`-5.15 pts`):** Accuracy falls from `95.42%` on interior tokens (`non_switch_token`, Macro-F1 `0.9388`) to `90.27%` directly at transition points (`at_switch_point`, Macro-F1 `0.6220`), confirming switch boundaries as the leading LID error source.
2. **Script Accuracy Gap:** Arabic script (`98.91%`) and English (`98.02%`) near ceiling accuracy, whereas Arabizi (`94.51%`) loses 3.5–4.4 points on numeral-free Latin-script Arabic words, and `other_ne_punct` (`86.20%`) reflects ambiguity on Romanized Named Entities (`Al-Bireh`, `shawarma`).
3. **Arabic Dialect Sensitivity:** Sentiment Macro-F1 peaks on MSA (`0.6878`, `n=2,320`), followed by Gulf (`0.6376`), Levantine (`0.5740`), Egyptian (`0.5172`, heavily impacted by sarcasm/irony), and Maghrebi (`0.2222`, tiny test support `n=2`).

<!-- AUTO_BLOCK:QUALITATIVE_EXAMPLES -->
| Task | Outcome | Example Utterance | Gold → Predicted | Linguistic Observation |
| :--- | :---: | :--- | :--- | :--- |
| LID | Correct | "You 're welcome ya akhty" | EN EN EN AR AR (exact) | Accurate intra-sentential boundary tracking |
| LID | Correct | "It looks like in Egypt they call the song “ يا بنات اسكندرية" | EN EN EN EN EN EN EN EN … (exact) | Accurate intra-sentential boundary tracking |
| LID | Error | "inna lillah wa inna ilayhi raji3oon ." | `inna`: AR→OTHER; `lillah`: AR→OTHER | Boundary confusion on arabizi tokens |
| LID | Error | "wallah al - jaza2er w sha3biha kolha 3ala 3ainna w rasna ." | `w`: OTHER→AR | Boundary confusion on other punct tokens |
| Sentiment | Correct | "اخوي حانق يالغلا وشفيك معصب؟ عادي تراهم بشر يفطرون الصبح قلابة وتميس, تيك ا…" | NEG → NEG (0.82) | Dialect: MSA; clear pragmatic polarity |
| Sentiment | Correct | "اف مو متعوده عليهم سته <URL>" | NEG → NEG (0.57) | Dialect: MSA; clear pragmatic polarity |
| Sentiment | Error | "اختطاف الأطفال في الجزائر..العثور على جثة مشوهة يشتبه أنها لطفل متغيب منذ 4…" | NEU → NEG (0.69) | Dialect: MSA; news/irony polarity shift |
| Sentiment | Error | "خرجك ، من قال لك تقول رأيك يحرية ؟ شو ما سمعت خطاب الدكتورة الفخرية ؟ في حد…" | NEU → NEG (0.89) | Dialect: MSA; news/irony polarity shift |
<!-- END_AUTO_BLOCK:QUALITATIVE_EXAMPLES -->

---

## 7. Comparative Discussion, Efficiency Trade-Offs & Limitations

### 7.1 Cross-Paradigm Synthesis

| Comparison Axis | Model 1 (From-Scratch) | Model 2 (Separate Pretrained) | Model 3 (Joint Multitask) |
| :--- | :--- | :--- | :--- |
| **Best LID Macro-F1** | `0.9135` (`+Char-CNN`) | `0.9358` (`XLM-R`) / `0.9349` (`MARBERTv2`) | **`0.9384`** (`XLM-R`) / `0.9363` (`MARBERTv2`) |
| **Best Sentiment Macro-F1** | `0.5217` (`1C`) | **`0.6692`** (`MARBERTv2`) / `0.6290` (`XLM-R`) | `0.6670` (`MARBERTv2`) / `0.6335` (`XLM-R`) |
| **Generative Normalization** | **Yes** (`0.2676 CER`, `0.8593 Char-F1`) | No (encoder-only) | No (encoder-only) |
| **Deployed Footprint (LID+Sent)** | `10.3M` total | `326.0M` (MARBERT) / `1,120.3M` (XLM-R) | **`163.1M`** (MARBERT) / `560.4M` (XLM-R) |
| **GPU Training Time (L4)** | `16.6s` LID / `214.5s` Norm | `276.8s` (MARBERT) / `1,869.7s` (XLM-R) | `432.9s` (MARBERT) / `2,687.0s` (XLM-R) |
| **Inference Passes (LID + Sent)** | 2 separate passes | 2 separate forward passes | **1 single forward pass** |

> **Production Recommendation:** **Joint Multitask MARBERTv2 (Model 3)** paired with **`FrancoDialectNormalizer` (Model 1A + Lexicon)** for the Sentiment branch offers the optimal real-world deployment trade-off: **0.9363 LID Macro-F1**, **0.6670 Sentiment Macro-F1** (jumping to **0.8255** on normalized Franco posts), **half the parameter memory** of separate Model 2 checkpoints (`163.1M` vs. `326.0M`), **6.2× faster training** than XLM-R-large Multitask, and single-pass simultaneous inference.

### 7.2 Limitations & Future Roadmap

- **Sarcasm Sensitivity:** Neutral news reports with grim vocabulary and ironic Egyptian tweets still trigger false `NEG` predictions; adding a dedicated **third sarcasm-detection head** to Model 3 (`ArSarcasm-v2` already includes binary sarcasm labels) is a high-leverage next step.
- **Seq2Seq Scaling:** Model 1A's 25k-pair training subset exhibits occasional orthographic spelling drift on rare Egyptian terms; scaling to all 36,236 pairs with beam-search reranking and wider Egyptian social parallel corpora will further reduce CER.
- **Rare Dialect Coverage:** Maghrebi Arabic (`n = 2` test tweets) remains under-represented in public sentiment benchmarks.

---

## 8. Interactive Web Application & Documentation RAG (Bonuses 5.1 & 5.2)

### 8.1 Checkpoint-Backed Streamlit Application (`src/app/streamlit_app.py`, `src/app/inference.py`)

We built a five-tab interactive Streamlit application wired strictly to saved PyTorch `.pt` checkpoints with **zero hardcoded predictions**:
1. **Single-Text Analyzer:** Color-coded token-level LID chips (`AR`, `EN`, `OTHER`), live **Ablation 1 Franco Normalization toggle** (showing raw vs. normalized Arabic script and real-time sentiment shift), and 3-class probability bars.
2. **Side-by-Side Model Comparator:** Runs Model 1, Model 2, and Model 3 simultaneously on identical user input to inspect agreement and latency.
3. **Subword Tokenizer Inspector:** Displays exact MARBERTv2 WordPiece vs. XLM-R-large SentencePiece splits and per-word fertility scores live.
4. **Batch Processing & Feedback Logger:** Accepts `.txt`/`.csv` uploads, exports structured JSON/CSV predictions, and records user feedback corrections locally.
5. **Documentation-Grounded RAG Assistant:** Interactive Q&A interface backed by Bonus 5.2.

> **Cross-Platform Apple Silicon MPS Fix:** On Apple Silicon Macs (`torch.backends.mps.is_available()` without CUDA), PyTorch Metal backend can trigger `MPSNDArrayMatrixMultiplication` assertions on mixed-precision transformer checkpoints. Both `src/app/inference.py` (`resolve_inference_device`) and `src/rag/knowledge_base.py` (`resolve_rag_embedder_device`) safely default to `cpu` in explicit `float32` when CUDA is unavailable, while preserving full CUDA acceleration on Linux/Colab (verified by `tests/test_bonuses_and_rag.py::test_inference_and_rag_avoid_mps_on_apple_silicon`).

### 8.2 Documentation-Grounded Hybrid RAG Chatbot (`src/rag/knowledge_base.py`, `src/rag/pipeline.py`)

- **Indexed Knowledge Base:** Heading-aware chunking (850-char windows, 120-char overlap) over `docs/*.md`, `README.md`, `data/self_annotated/DATASET_CARD.md`, plus dynamically synthesized prose chunks from live `outputs/metrics/results.json`.
- **Hybrid Retrieval + Reciprocal Rank Fusion (RRF):** Combines sparse **TF-IDF cosine similarity** (exact metric/identifier matching) with **multilingual dense sentence embeddings** (`SentenceTransformer`) fused via $\text{RRF}(d) = \sum_r \frac{1}{k + \text{rank}_r(d)}$ ($k = 60$), with graceful offline TF-IDF fallback.
- **Transparency & Verification:** Every answer renders inline source citations and expandable evidence cards displaying each retrieved chunk's source file, section heading, lexical score, dense score, and fused RRF rank.

---

## 9. Research Extensions (Bonuses 5.3a, 5.3b & 5.3c)

### 9.1 Bonus 5.3a — Zero-Shot Cross-Lingual Transfer (Arabic–English → LinCE Hindi–English)

Without fine-tuning on a single Hindi sentence, we evaluated four Arabic–English LID models zero-shot on all **744 development sentences (15,446 tokens)** of LinCE Hindi–English (`src/evaluation/zero_shot.py`), mapping Romanized Hindi to the non-English matrix slot.

<!-- AUTO_BLOCK:ZERO_SHOT -->
| Model (Trained on AR–EN) | Hin–Eng Macro-F1 ↑ | EN F1 | OTHER F1 | L1/Hindi Slot F1 | Hindi → Non-EN Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 1 (Scratch Encoder LID) | 0.7097 | 0.8484 | 0.6905 | 0.5902 | 0.4930 |
| Model 2 (MARBERTv2 LID) | **0.8115** | 0.9003 | 0.7212 | 0.8131 | 0.7538 |
| Model 2 (XLM-R-large LID) | 0.8106 | 0.8940 | 0.7811 | 0.7566 | 0.6455 |
| Model 3 (Multitask MARBERTv2) | 0.8054 | 0.8976 | 0.7193 | 0.7993 | 0.7368 |
<!-- END_AUTO_BLOCK:ZERO_SHOT -->

Both `MARBERTv2 LID` (**0.8115**) and `XLM-R-large LID` (**0.8106**) generalize cleanly to an unseen Romanized code-switched language pair—preserving `0.89–0.90` F1 on English and routing up to **75.38%** of Romanized Hindi tokens to the non-English matrix slot.

### 9.2 Bonus 5.3b — Controlled Code-Switching Robustness Study

Using `src/evaluation/robustness.py`, we perturbed **600 `ArSarcasm-v2` test tweets** by replacing Arabic content words with English equivalents across controlled substitution ratios $r \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$.

<!-- AUTO_BLOCK:ROBUSTNESS -->
| Model | r = 0.0 | r = 0.2 | r = 0.4 | r = 0.6 | r = 0.8 | r = 1.0 | Δ F1 (0→1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 Sentiment) | 0.6579 | 0.6757 | 0.6757 | 0.6781 | 0.6776 | 0.6781 | +0.0202 |
| Model 2 (XLM-R-large Sentiment) | 0.6275 | 0.6361 | 0.6260 | 0.6287 | 0.6279 | 0.6283 | +0.0008 |
| Model 3 (Multitask MARBERTv2) | 0.6719 | 0.6686 | 0.6666 | 0.6685 | 0.6732 | 0.6672 | -0.0047 |
<!-- END_AUTO_BLOCK:ROBUSTNESS -->

![Sentiment Macro-F1 and Prediction Flip Rate Degradation Under Controlled Code-Switching](../outputs/figures/robustness_degradation.png)

All three pretrained sentiment models remain remarkably stable across increasing code-switching intensity ($\Delta$ Macro-F1 within `[-0.0047, +0.0202]`, and under **5%** total prediction flip rate even at $r = 1.0$).

### 9.3 Bonus 5.3c — 5-Annotator Self-Annotated Corpus Release & IAA

Computed across all five teammates (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) on the 40 shared overlap posts (427 tokens) via `src/evaluation/iaa.py`:

<!-- AUTO_BLOCK:IAA -->
| Task | Raters | Items Evaluated | Raw Agr. | Mean Pairwise Cohen's $\kappa$ | Fleiss' $\kappa$ | Krippendorff's $\alpha$ | Disagr. |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word-Level LID (AR/EN/OTHER) | 5 | 427 tokens | 0.9391 | 0.8465 | **0.8195** | 0.8196 | 64 |
| Sentence Sentiment (NEG/NEU/POS) | 5 | 40 sentences | 0.7875 | 0.6671 | **0.6675** | 0.6692 | 17 |
<!-- END_AUTO_BLOCK:IAA -->

- **Verified Word-Level LID ($\kappa = 0.8195$):** Almost-perfect agreement; all 64 majority-adjudicated edits (`data/self_annotated/adjudication_log.csv`) occurred on numeral-free Franco words (`beygeebo`, `qeder`, `talaby`) where one rater hesitated between `AR` and `EN`/`OTHER`.
- **Independent Blind Sentiment ($\kappa = 0.6675$, $\alpha = 0.6692$):** **Substantial agreement** on the Landis & Koch (1977) scale across five independent human raters, with the 17 disagreements arising mainly on neutral advice-seeking questions with mild negative phrasing or Egyptian irony.

---

## 10. Reproducibility Runbook, Ethics & AI-Assistance Disclosure

### 10.1 Exact Reproducibility Commands

```bash
# 1. Install dependencies & run complete automated test suite (including Model 1 AST audit)
pip install -r requirements.txt
pytest -q

# 2. Re-import 5-teammate Excel annotations & non-destructively refresh IAA in results.json
python3 scripts/import_google_sheet_annotations.py \
  --input data/self_annotated/team_annotation_sheet.xlsx \
  --replace-existing \
  --merge-metrics outputs/metrics/results.json

# 3. Full-scale GPU training (or open notebooks/colab_full_training_launcher.ipynb on Colab)
python3 scripts/run_pipeline.py --mode full --stage all

# 4. Sync both docs/paper.md & docs/report.md and regenerate all submission deliverables
python3 -c "from src.evaluation.report_sync import sync_report; sync_report('outputs/metrics/results.json', 'docs/paper.md'); sync_report('outputs/metrics/results.json', 'docs/report.md')"
python3 scripts/export_paper_pdf.py      # -> docs/paper.pdf (IEEE two-column research paper)
python3 scripts/export_report_pdf.py     # -> docs/report.pdf (Single-column technical project report)
python3 scripts/build_presentation.py    # -> docs/presentation.pptx (11-slide widescreen deck)

# 5. Launch the checkpoint-backed Streamlit web app & Hybrid RAG assistant
streamlit run src/app/streamlit_app.py
```

### 10.2 Submission Deliverables Map

| Deliverable | Repository Path | Description |
| :--- | :--- | :--- |
| **IEEE Research Paper** | `docs/paper.pdf` (`docs/paper.md`) | Formal 11-page IEEE two-column research paper (`TABLE I`–`XI`, `Fig. 1`–`15`, `[1]`–`[8]` references) |
| **Technical Project Report** | `docs/report.pdf` (`docs/report.md`) | Comprehensive single-column engineering report with cover page, KPI scorecard, rubric matrix & runbook |
| **Presentation Slide Deck** | `docs/presentation.pptx` | 11-slide 16:9 widescreen defense presentation with timed speaker notes (6–7 min + live demo) |
| **Executed Notebooks** | `notebooks/01_`–`05_*.ipynb` + `colab_full_training_launcher.ipynb` | All 5 submission notebooks executed cleanly with 19 embedded plots and zero tracebacks |
| **Master Metrics & Figures** | `outputs/metrics/results.json`, `outputs/figures/` | Verified full-GPU L4 ledger (12 models, ablations, bonuses, 5-rater IAA) and 19 high-DPI figures |
| **5-Annotator Gold Corpus** | `data/self_annotated/sample_gold.jsonl`, `team_annotation_sheet.xlsx` | 200 Egyptian posts (2,203 tokens), per-rater passes, adjudication log, and annotation guidelines |

### 10.3 Ethics, Privacy & AI-Assistance Disclosure

- **Data Ethics & Privacy:** All 200 self-annotated Egyptian social media utterances were sourced from public forums/reviews with usernames and personally identifiable information stripped prior to release under **CC-BY-4.0** for academic research.
- **AI-Assistance Disclosure:** In accordance with Alexandria National University academic integrity policies, **AI coding assistance** (Google Antigravity / Gemini) was utilized to accelerate modular repository scaffolding, training/evaluation boilerplate, automated pytest structuring, and PDF/slide export utilities. All architectural design decisions, manual from-scratch Transformer AST compliance verification, full-GPU experimental training runs on NVIDIA L4 (`outputs/metrics/results.json`), independent 5-teammate blind sentiment annotations and human LID verification (`data/self_annotated/team_annotation_sheet.xlsx`), and final reported figures and tables were executed, audited, and verified by the five team members.

### 10.4 Key References

1. S. Shehadi and S. Wintner (2022). *Identifying Code-Switching in Arabizi.* WANLP 2022, pp. 194–204.
2. I. Abu Farha, W. Zaghouani, and W. Magdy (2021). *Overview of the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic (ArSarcasm-v2).* WANLP 2021, pp. 296–305.
3. G. Aguilar, S. Kar, and T. Solorio (2020). *LinCE: A Centralized Benchmark for Linguistic Code-switching Evaluation.* LREC 2020, pp. 1803–1813.
4. M. Abdul-Mageed, A. Elmadany, and E. M. B. Nagoudi (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.* ACL 2021, pp. 7088–7105.
5. A. Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa).* ACL 2020, pp. 8440–8451.
6. A. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS 2017, vol. 30.
7. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger (2017). *On Calibration of Modern Neural Networks.* ICML 2017, pp. 1321–1330.
8. J. R. Landis and G. G. Koch (1977). *The Measurement of Observer Agreement for Categorical Data.* Biometrics, 33(1), 159–174.
