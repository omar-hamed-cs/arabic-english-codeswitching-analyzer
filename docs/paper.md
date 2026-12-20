# Cross-Lingual Code-Switching Analyzer: Word-Level Language Identification, Script Normalization, and Sentiment Analysis for Arabic–Franco–English Social Media Text

<!-- PAPER_HEADER_START -->
**Omar Elsayed** (2305057), **Malak Gehad** (2305249), **Yasser Ali Mohamed** (2305268), **Mohamed Elsayed Mohamed Ahmed** (2305273), **Mohamed Ashraf Fathy** (2305181)  
*Alexandria National University — Final Project: Natural Language Processing (Option 1: Cross-Lingual Code-Switching Analyzer)*  
Code & Artifacts: [https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer](https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer)
<!-- PAPER_HEADER_END -->

## Abstract

Informal social media communication across Egypt and the wider Arab world routinely blends Modern Standard Arabic (MSA), Egyptian Colloquial Arabic (ECA), English, and Romanized Arabic (*Franco* or *Arabizi*, incorporating phoneme numerals such as `2, 3, 5, 6, 7, 8, 9`). This multi-script mixing breaks standard monolingual tokenizers and degrades downstream sentiment classifiers. We design, train, and evaluate a unified Cross-Lingual Code-Switching Analyzer spanning three modeling paradigms—(1) a from-scratch PyTorch Encoder–Decoder Transformer built solely from primitive tensor operations, (2) separately fine-tuned multilingual pretrained encoders (MARBERTv2 and XLM-RoBERTa-large), and (3) shared-encoder Joint Multitask models—totaling twelve full-GPU checkpoints trained on an NVIDIA L4 GPU. Joint Multitask XLM-RoBERTa-large achieves the highest word-level Language Identification (LID) Macro-F1 (**0.9384**), while MARBERTv2 leads 3-class Sentiment (**0.6692** separate; **0.6670** multitask at half the deployed parameters). Controlled ablations reveal that Franco-to-Arabic normalization boosts code-switched sentiment Macro-F1 by **+0.1779 to +0.2123**, whereas gated character-level CNN fusion lifts from-scratch LID by **+0.0284** (`0.8851 → 0.9135`). Beyond core benchmarks, we demonstrate strong zero-shot LID transfer to unseen LinCE Hindi–English (**0.8115** Macro-F1), evaluate sentiment stability under synthetic code-switching, release a 200-utterance 5-annotator Egyptian corpus (Fleiss' $\kappa = 0.8195$ verified LID; $\kappa = 0.6675$ independent sentiment), and deploy a checkpoint-backed interactive web application with a documentation-grounded hybrid RAG assistant.

**Index Terms—**Code-switching, Arabizi, Franco-Arabic, Language Identification, Script Normalization, Sentiment Analysis, Multitask Learning, MARBERTv2, XLM-RoBERTa, Retrieval-Augmented Generation.

## I. Introduction

User-generated text across Egyptian social media platforms frequently switches languages and scripts within a single clause. A routine utterance such as *"el movie كانت gamda gedan"* interleaves Romanized Egyptian Arabic (`el`, `gamda`, `gedan`), English (`movie`), and Arabic script (`كانت`), often alongside phonetically Arabicized English loanwords (`الموفي`, `اوفر ريتد`, `تيك ات ايزي`). Analyzing such text accurately requires solving three tightly coupled natural language processing tasks: (i) **Word-Level Language Identification (LID)** to separate Romanized Arabic from English despite their shared Latin alphabet while isolating Named Entities and punctuation (`OTHER`); (ii) **Script and Variant Normalization** to transliterate non-standard Franco spellings (`3ayez` → `عايز`, `7aga` → `حاجة`, `gamda` → `جامدة`) into standard Arabic script without corrupting genuine English tokens; and (iii) **Downstream 3-Class Sentiment Analysis** (`NEG`, `NEU`, `POS`) robust to dialectal expressions, switch boundaries, and sarcasm.

Standard NLP pipelines struggle on this regime for two structural reasons. First, naive English text cleaners strip intra-word digits, destroying the consonantal identity of Arabizi tokens (`3` → `ع`, `7` → `ح`, `2` → `ء`). Second, Arabic-specialized WordPiece tokenizers preserve Arabic script cleanly yet fragment Romanized Franco into short Latin pieces, whereas multilingual SentencePiece encoders invert this trade-off. To investigate how model capacity, pretraining, character morphology, script normalization, and parameter sharing interact across these tasks, we present a systematic empirical study comparing a manually engineered from-scratch Transformer (Model 1), separately fine-tuned MARBERTv2 and XLM-RoBERTa-large models (Model 2), and shared-encoder Joint Multitask models (Model 3), backed by mandatory ablations, fine-grained error slicing, three research extensions, and a live interactive system.

## II. Datasets & Self-Annotated Corpus

To ensure end-to-end reproducibility across modern Hugging Face Parquet distributions without relying on unreachable legacy archives, we curate and audit five complementary corpora summarized in Table I. For primary word-level LID, we adopt **HaifaCLG/Arabizi** [1], comprising 29,810 raw token rows across Twitter and Reddit posts; after filtering one missing token and five duplicate sentences, we retain 2,638 clean sentences (29,766 tokens) mapped from its original six categories into our unified 3-class schema (`AR`: 7,530 tokens covering 4,859 Arabizi and 2,671 Arabic-script tokens; `EN`: 16,535; `OTHER`: 5,701) while preserving raw script tags for error slicing. For Seq2Seq script normalization, we train on **Arabizi-MSA Transliteration** (36,236 raw train pairs, sampling 25,000 clean training pairs for our full-GPU baseline run alongside 4,024 clean validation pairs and 48 clean Egyptian test sentences) supplemented by 97 clean dialectal evaluation sentences from **ArabiziKit**. For downstream 3-class sentiment with explicit dialect metadata, we use **ArSarcasm-v2** [2], yielding 10,609 train, 1,873 stratified validation, and 2,995 official test tweets after deduplication (66 train and 5 test duplicates removed). For zero-shot cross-lingual evaluation (Section X-A), we evaluate on all 744 development sentences (15,446 tokens) of the **LinCE Hindi–English** LID benchmark [3].

*TABLE I: Overview of Public Benchmark Corpora and Our Self-Annotated 5-Teammate Egyptian Code-Switching Corpus.*

| Corpus | Task | Audited Splits & Scale | Label Schema | Key Property |
| :--- | :--- | :--- | :--- | :--- |
| HaifaCLG/Arabizi | Word-Level LID | 2,638 clean sentences / 29,766 tokens (1,883 / 382 / 373 user-grouped) | `AR` (7,530), `EN` (16,535), `OTHER` (5,701) | Retains 6-class script tags (`arabizi` vs. `arabic_script`) |
| Arabizi-MSA + ArabiziKit | Script Normalization | 25,000 train (of 36,236), 4,024 val, 48 test + 97 Kit eval | Parallel Latin/Arabizi → Arabic script | Covers word- and sentence-level Egyptian/MSA pairs |
| ArSarcasm-v2 | 3-Class Sentiment | 10,609 train, 1,873 val, 2,995 clean test tweets | `NEG`, `NEU`, `POS` + 5 dialect tags & sarcasm | Real social tweets enabling dialect-sliced error analysis |
| LinCE Hindi–English | Zero-Shot LID | 744 dev sentences / 15,446 tokens | Hindi (3,306) → Slot 0, EN (8,997), OTHER (3,143) | Unseen Romanized code-switched language pair |
| Team Egyptian Corpus | Eval & 5-Rater IAA | 200 Egyptian social posts / 2,203 tokens (40 shared overlap + 160 unique) | `AR` (1,780), `EN` (251), `OTHER` (172); `NEU` 116, `NEG` 43, `POS` 41 | Pre-annotated/verified LID; blind 5-rater Sentiment |

Complementing these public benchmarks, all five authors constructed a **200-utterance (2,203-token) Egyptian–Franco–English corpus** drawn from authentic Egyptian Arabizi reviews (100 posts), YouTube Arabic–English code-switched transcripts (70), and Egyptian Reddit communities (`r/CAIRO`: 18; `r/Egypt`: 12), spanning 135 intra-sentential code-switched posts and 65 monolingual Arabic/Arabizi posts. Each teammate annotated 72 posts across a shared multi-tab workbook comprising 40 identical overlap posts (427 tokens) for multi-annotator agreement plus 32 disjoint posts per annotator. Crucially, to preserve strict token-index alignment across 2,203 informal tokens, **word-level LID tags were pre-annotated and human-verified/edited** by teammates, whereas **sentence-level sentiment labels (`NEG`, `NEU`, `POS`) were independently annotated blind** by all five teammates without pre-filled labels or cross-discussion.

![Audited label, script, and Arabic dialect distributions across HaifaCLG/Arabizi and ArSarcasm-v2.](../outputs/figures/eda_distributions.png)

### A. Dataset Limitations and Biases

Several structural biases shape downstream model behavior. First, **class imbalance** is pronounced across tasks: `ArSarcasm-v2` training data contains only 17.4% `POS` tweets (1,848) against 36.8% `NEG` (3,901) and 45.8% `NEU` (4,860), which we mitigate using square-root inverse-frequency class weights; similarly, `HaifaCLG/Arabizi` contains 55.5% `EN` tokens due to English-matrix Reddit threads, and our natural Egyptian team corpus skews toward informational `NEU` posts (58.0%). Second, **dialect skew** in `ArSarcasm-v2` favors MSA (68.2%; 7,237 train tweets) and Egyptian (21.2%; 2,249) over Gulf (5.2%), Levantine (5.0%), and Maghrebi (0.3%, with only $n = 2$ test tweets), inflating variance on rare dialects. Third, roughly 17% of `ArSarcasm-v2` tweets are sarcastic, inverting surface lexical polarity. Finally, **non-standardized Franco orthography** (e.g., `3ayez`, `3ayz`, `ayez`) drives out-of-vocabulary fragmentation for word-level and subword encoders alike.

## III. Preprocessing & Tokenization

Our preprocessing pipeline is explicitly language- and script-aware. Rather than applying destructive English cleaning, we enforce four cross-lingual safeguards: (1) **Franco numeral preservation**, keeping phoneme digits (`2, 3, 5, 6, 7, 8, 9`) embedded inside Latin words strictly intact (`3ayez`, `7aga`, `delwa2ti`); (2) **sentiment cue preservation**, retaining exclamation marks, question marks, and English contractions (`don't`, `it's`) while capping character elongations at two repetitions (`gamdaaaaa` → `gamdaa`); (3) **gentle social normalization**, replacing URLs with `<URL>` and mentions with `<USER>`, stripping zero-width control characters and Arabic tatweel (`ـ`), and retaining hashtag content words; and (4) **leakage-free splitting**, partitioning `HaifaCLG/Arabizi` via user-grouped splits (`GroupShuffleSplit` on platform and author) alongside exact deduplication across all corpora so no author or string leaks across train, validation, and test folds.

Tokenization choices expose a fundamental cross-script trade-off. Model 1 employs a character-level vocabulary (`<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`) for Seq2Seq normalization and a frequency-filtered word vocabulary (optionally augmented with a character vocabulary in Ablation 2) for Encoder LID. For pretrained Models 2 and 3, Table II quantifies subword fertility on the full `HaifaCLG/Arabizi` test split (275 Arabic-script, 729 Arabizi, and 2,784 English tokens). **MARBERTv2** [4] (100k Arabic-focused WordPiece vocabulary) encodes Arabic script nearly one-to-one (fertility **1.127**), yet severely fragments Franco/Arabizi (fertility **2.195**, split rate **70.8%**, e.g., `3ayez` → `['3', '##ay', '##ez']`). Conversely, **XLM-RoBERTa-large** [5] (250k multilingual SentencePiece vocabulary) lowers both English (**1.208** vs. 1.495) and Franco (**1.997** vs. 2.195) fragmentation at the cost of splitting Arabic script more aggressively (**1.851** vs. 1.127).

*TABLE II: Subword Fertility (Mean Subwords per Token) and Split Rates on the Full HaifaCLG/Arabizi Test Split.*

<!-- AUTO_BLOCK:TOKENIZER_ANALYSIS -->
| Pretrained Tokenizer | Vocab Size | Arabic Script Fertility ↓ | Franco / Arabizi Fertility ↓ | English Fertility ↓ | Franco Split Rate ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UBC-NLP/MARBERTv2 | 100,000 | 1.127 | 2.195 | 1.495 | 0.708 |
| FacebookAI/xlm-roberta-large | 250,002 | 1.851 | 1.997 | 1.208 | 0.667 |
<!-- END_AUTO_BLOCK:TOKENIZER_ANALYSIS -->

![Subword fertility comparison between MARBERTv2 and XLM-RoBERTa-large across Arabic script, Franco/Arabizi, and English.](../outputs/figures/tokenizer_fertility.png)

## IV. Model Architectures

### A. Model 1 — From-Scratch PyTorch Transformer

Following Vaswani et al. [6], Model 1 implements every Transformer component manually using only primitive linear projections, LayerNorm, embeddings, dropout, and matrix multiplications—strictly excluding PyTorch's built-in `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, and `nn.MultiheadAttention` modules (enforced continuously via an automated AST compliance test). We implement sinusoidal positional encodings, explicit padding and causal look-ahead masks, fp16-safe scaled dot-product attention (`-1e4` mask sentinel in FP16, `-1e9` in FP32), multi-head splitting/merging, and Pre-LayerNorm residual encoder and decoder blocks. From this shared core we construct three architectures: **Model 1A** (full character-level Encoder–Decoder Seq2Seq normalizer supporting greedy and length-penalized beam search decoding with $k = 4$), **Model 1B** (word-level Encoder LID classifier, optionally fused with character encoders), and **Model 1C** (masked mean-pooled Encoder sentiment baseline).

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

### B. Model 2 — Separately Fine-Tuned Multilingual Encoders

Model 2 independently fine-tunes **UBC-NLP/MARBERTv2** (~163M parameters, pretrained on 1B Arabic social tweets) [4] and **FacebookAI/xlm-roberta-large** (~560M parameters, pretrained across 100 languages on 2.5TB CommonCrawl) [5] on each downstream task. For word-level LID (**Model 2A**), gold labels are aligned to the first subword of each whitespace word while continuation subwords and special tokens are masked with `-100`. For 3-class sentiment (**Model 2B**), we blend `[CLS]` representations with attention-masked mean pooling into a 2-layer GELU MLP trained with square-root inverse-frequency class weights.

### C. Model 3 — Shared-Encoder Joint Multitask Architecture

Model 3 unifies LID and Sentiment under a single shared pretrained backbone (`MARBERTv2` or `XLM-RoBERTa-large`) feeding dual task heads—token-level LID and pooled sentence-level sentiment—within a single forward pass. By halving deployed parameters relative to separate Model 2 checkpoints and interleaving balanced mini-batches from both corpora at every optimizer step, Model 3 encourages language-boundary awareness inside shared contextual representations without catastrophic forgetting.

```mermaid
flowchart TD
    IN["Input Mixed-Script Text"] --> TOK["Pretrained Subword Tokenizer + Optional Char IDs"]
    TOK --> ENC["Shared Pretrained Encoder (MARBERTv2 / XLM-RoBERTa-large)"]
    ENC --> FUSE["Optional Gated Char-CNN / Char-BiLSTM Fusion (Ablation 2)"]
    FUSE -->|"Per-Token States (B, L, H)"| LID["Token LID Head -> AR / EN / OTHER"]
    FUSE -->|"Blended [CLS] + Masked Mean Pool (B, H)"| SENT["Sentiment MLP Head -> NEG / NEU / POS"]
```

### D. Ablation Designs

We isolate two cross-lingual modeling mechanisms through controlled ablations. **Ablation 1 (Franco Normalization)** compares raw mixed-script inputs against Franco-normalized inputs produced by our hybrid normalizer combining Model 1A's neural Seq2Seq checkpoint, an Egyptian Arabizi lexicon, and a strict Franco-vs-English preservation gate. **Ablation 2 (Character-Level Features)** augments token states with either a multi-kernel Char-CNN ($k \in \{2, 3, 4, 5\}$, max-over-time pooling) or a Char-BiLSTM via gated residual fusion, $h' = \text{LayerNorm}(h + g \odot W[h; c])$, directly injecting Arabizi numeral and affix cues regardless of subword fragmentation.

## V. Experimental Setup & Training

All twelve full-scale checkpoints reported in Section VI were trained on an **NVIDIA L4 CUDA GPU (22.03 GB VRAM, PyTorch 2.14.1+cu130)** with deterministic seed `42`. Models were optimized with AdamW (weight decay `0.01`, excluded from biases and LayerNorm parameters), linear warmup (10%) followed by cosine learning-rate decay, gradient clipping (max $L_2$ norm $1.0$), dropout (`0.15–0.20`), label smoothing (`0.05` on Seq2Seq cross-entropy), and early stopping retaining the best validation checkpoint. For `xlm-roberta-large`, we enabled FP16 mixed precision, gradient checkpointing, and 4-step gradient accumulation (micro-batch 8, effective batch 32) to fit comfortably within 22 GB VRAM.

Four practical training dynamics merit discussion. First, standard `-1e9` attention masking overflows FP16 under AMP, which we resolved using dtype-aware sentinels (`-1e4` in FP16). Second, because Sentiment (10,609 train tweets) outnumbers LID (1,883 train sentences) by 5.6×, Model 3 accumulates gradients from one LID batch and one Sentiment batch before every shared parameter update. Third, minority-class `POS` recall was stabilized via square-root inverse-frequency class weights. Fourth, in **Model 3's learning curves** (Figs. 9–10), validation cross-entropy rises modestly after Epoch 2 (`0.8055 → 1.0786` for MARBERTv2; `0.7893 → 0.9354` for XLM-R-large) even as combined validation Macro-F1 continues climbing to its peak at Epochs 3–4 (`0.8414` and `0.8416`, respectively). This divergence reflects standard neural **confidence calibration** behavior [7]: continued fine-tuning sharpens logit magnitudes on hard or sarcastic tweets, increasing negative log-likelihood on minority misclassifications while simultaneously tightening the decision boundary and improving Macro-F1—justifying checkpoint selection by validation Macro-F1 rather than raw cross-entropy.

![Model 1A Scratch Seq2Seq Normalizer training and validation loss curve.](../outputs/figures/loss_model1_norm.png)

![Model 1B Scratch Encoder LID + Char-CNN training loss and validation Macro-F1.](../outputs/figures/loss_model1_lid_char_cnn.png)

![Model 2A MARBERTv2 LID training loss and validation Macro-F1.](../outputs/figures/loss_model2_marbert_lid.png)

![Model 2A XLM-RoBERTa-large LID training loss and validation Macro-F1.](../outputs/figures/loss_model2_xlmr_lid.png)

![Model 3 Joint Multitask MARBERTv2 training loss and combined validation Macro-F1.](../outputs/figures/loss_model3_multitask_marbert.png)

![Model 3 Joint Multitask XLM-RoBERTa-large training loss and combined validation Macro-F1.](../outputs/figures/loss_model3_multitask_xlmr.png)

## VI. Results, Ablations & Error Analysis

### A. Master Quantitative Comparison

Table III summarizes full-GPU test results across all twelve checkpoints. For Model 1A on the 48-sentence Egyptian Arabizi test set, we report Character Error Rate (**0.2676**) alongside Character-level F1 (**0.8593**; WER = 0.7556); strict whole-sentence exact match is 0.0000 because multi-word Arabic references tolerate orthographic variants (alef hamza, taa-marbuta, and diacritics), for which we also integrate orthographic-normalized exact match, word-level accuracy, and manual length-penalized beam search ($k = 4$) in our evaluation suite.

*TABLE III: Full-GPU Test Performance Across All 12 Trained Models (NVIDIA L4; Bold Marks Best Per Column).*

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

![Model 2A MARBERTv2 LID test confusion matrix.](../outputs/figures/cm_model2_marbert_lid.png)

![Model 2B MARBERTv2 Sentiment test confusion matrix.](../outputs/figures/cm_model2_marbert_sent.png)

![Model 3 Joint Multitask MARBERTv2 LID test confusion matrix.](../outputs/figures/cm_model3_lid.png)

![Model 3 Joint Multitask MARBERTv2 Sentiment test confusion matrix.](../outputs/figures/cm_model3_sent.png)

### B. Ablation 1 — Franco / Transliteration Normalization

Normalizing Franco/Arabizi tokens into Arabic script produces a striking gain on code-switched **Sentiment Macro-F1** (Table IV): **+0.1779** for separate MARBERTv2 (`0.6884 → 0.8663`) and **+0.2123** for Joint Multitask MARBERTv2 (`0.6132 → 0.8255`). Because MARBERTv2 was pretrained primarily on Arabic-script tweets, transliterating Romanized sentiment carriers (`gamda`, `zaft`, `7elwa`) back into Arabic unlocks latent dialectal polarity representations. By contrast, applying normalization before an **LID** classifier trained directly on raw Arabizi yields a small decline (`-0.0160` on HaifaCLG Test), since occasional transliteration errors perturb surface cues that the raw-Arabizi LID model already exploits effectively. Self-annotated rows reflect the full-GPU Colab L4 diagnostic evaluation; Section X-C reports 5-annotator IAA on the full 200-utterance team corpus.

*TABLE IV: Ablation 1 — Impact of Applying Franco-to-Arabic Normalization Before Downstream Inference.*

<!-- AUTO_BLOCK:ABLATION_1 -->
| Evaluation Split & Model | Raw Macro-F1 | Normalized Macro-F1 | Δ Macro-F1 | Raw Franco Acc | Norm Franco Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 LID) — HaifaCLG Test | 0.9189 | 0.9029 | -0.0160 | 0.9684 | 0.9342 |
| Model 2 (MARBERTv2 LID) — Self-Annotated | 0.8771 | 0.8644 | -0.0127 | 0.9850 | 0.9900 |
| Model 2 (MARBERTv2 Sentiment) — Self-Annotated | 0.6884 | **0.8663** | **+0.1779** | — | — |
| Model 3 (Multitask LID) — Self-Annotated | 0.8771 | 0.8201 | -0.0570 | 0.9850 | 0.8850 |
| Model 3 (Multitask Sentiment) — Self-Annotated | 0.6132 | **0.8255** | **+0.2123** | — | — |
<!-- END_AUTO_BLOCK:ABLATION_1 -->

### C. Ablation 2 — Character-Level Features (Char-CNN & Char-BiLSTM)

Gated character-level fusion substantially benefits the from-scratch encoder (Table V: **+0.0284** Macro-F1 with Char-CNN, `0.8851 → 0.9135`; **+0.0248** with Char-BiLSTM, `0.9099`), because scratch word embeddings map rare Arabizi spelling variants to `<UNK>`, whereas character convolutions directly capture phoneme numerals (`2, 3, 5, 7, 8, 9`) and Arabic/English affixes. On MARBERTv2, however, WordPiece already shatters Franco words into character-like subwords (fertility 2.195), leaving minimal marginal headroom for an additional Char-CNN layer (`0.9349 → 0.9324`, `-0.0025`).

*TABLE V: Ablation 2 — Controlled Character-Level Feature Ablation on Word-Level LID.*

<!-- AUTO_BLOCK:ABLATION_2 -->
| Model Family | Without Char (Macro-F1) | + Char-CNN (Macro-F1) | + Char-BiLSTM (Macro-F1) | Best Δ Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Model 1 — Scratch Encoder LID | 0.8851 | **0.9135** | 0.9099 | **+0.0284** |
| Model 2 — MARBERTv2 LID | **0.9349** | 0.9324 | — | -0.0025 |
<!-- END_AUTO_BLOCK:ABLATION_2 -->

### D. Fine-Grained Error Analysis & Qualitative Examples

Three diagnostic patterns emerge clearly from Table VI. Along **code-switch boundaries**, token accuracy drops by **5.15 percentage points** directly at transition tokens (`at_switch_point`: Acc 0.9027, Macro-F1 0.6220 across 185 tokens) relative to interior tokens (`non_switch_token`: Acc 0.9542, Macro-F1 0.9388 across 4,452 tokens), confirming that abrupt language shifts remain the primary source of LID ambiguity. Across **scripts**, both Arabic script (98.91%) and English (98.02%) approach ceiling accuracy, whereas Arabizi trails by 3.5–4.4 points (94.51%) due to Latin-script overlap with English, and `other_ne_punct` (86.20%) concentrates residual errors on Romanized Named Entities (e.g., `Al-Bireh`, `shawarma`). Across **Arabic dialects** in Sentiment, MSA performs strongest (Macro-F1 0.6878, 2,320 tweets), followed by Gulf (0.6376), Levantine (0.5740), Egyptian (0.5172, heavily affected by sarcasm), and Maghrebi (0.2222 on tiny support $n = 2$). Table VII illustrates concrete successes and failure modes drawn directly from test-set predictions.

*TABLE VI: Mandatory Error Slicing by Code-Switch Boundary, Script Category, and Arabic Dialect (Full-GPU Test Predictions).*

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

*TABLE VII: Representative Correct and Incorrect Test Predictions Extracted Verbatim from Our Full-GPU Evaluation Ledger.*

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

## VII. Model Comparison & Discussion

Synthesizing across all twelve full-GPU models clarifies how architectural paradigm, pretraining coverage, and task sharing govern real-world performance. **Overall winners differ cleanly by task:** Joint Multitask **XLM-RoBERTa-large** attains the top word-level LID Macro-F1 (**0.9384**, Weighted-F1 **0.9533**), edging out Joint Multitask MARBERTv2 (**0.9363**), separate XLM-RoBERTa-large (**0.9358**), and separate MARBERTv2 (**0.9349**). Conversely, on 3-class Sentiment, separate **MARBERTv2** leads at **0.6692** Macro-F1, virtually matched by Joint Multitask MARBERTv2 (**0.6670**), with both outperforming XLM-RoBERTa-large (`0.6290` separate; `0.6335` multitask) by 3.4–4.0 points thanks to MARBERTv2's billion-tweet Arabic dialectal pretraining. Considering both accuracy and efficiency, **Joint Multitask MARBERTv2** provides the strongest overall deployment trade-off.

Comparing **from-scratch versus pretrained Transformers**, Model 1 validates manual Transformer mechanics and uniquely supplies generative Seq2Seq transliteration (CER **0.2676**, Char-F1 **0.8593**) that encoder-only Models 2 and 3 cannot perform natively. Augmented with Char-CNN fusion, our 3.56M-parameter scratch LID encoder reaches **0.9135** Macro-F1 in just **16.6 seconds** of training—within 2.5 points of 560M-parameter XLM-RoBERTa-large. On Sentiment, however, lack of contextual Arabic pretraining opens a 14.8-point gap (`0.5217` vs. `0.6692`).

Comparing **Joint Multitask (Model 3) against separate fine-tuning (Model 2)** demonstrates clear positive transfer: Model 3 improves LID on *both* backbones (`MARBERTv2`: `0.9349 → 0.9363`; `XLM-R-large`: `0.9358 → 0.9384`), preserves or slightly lifts Sentiment (`MARBERTv2`: `0.6670`; `XLM-R-large`: `0.6290 → 0.6335`), enables single-pass simultaneous inference, and **cuts deployed memory in half** (`163.14M` vs. `325.98M` for MARBERTv2; `560.42M` vs. `1,120.31M` for XLM-R-large).

**Architectural and compute trade-offs** reinforce these results. WordPiece (MARBERTv2) preserves Arabic morphology (1.127 fertility) at the expense of Franco fragmentation (2.195), explaining why Franco normalization boosts MARBERTv2 sentiment by `+0.1779` to `+0.2123`, whereas SentencePiece (XLM-R-large) handles Latin/English tokens smoothly (1.208 fertility) to win LID while costing **~6.8× more GPU training time** (`1,869.7s` combined vs. `276.8s` for MARBERTv2 separate; `2,687.0s` vs. `432.9s` for Multitask). Remaining **limitations** include lexical generalization limits and minor diacritic/spelling drift in Model 1A, doubled inference footprint in Model 2, and calibration sensitivity to task-loss weighting in Model 3.

## VIII. Conclusion & Future Work

We delivered a complete, reproducible Cross-Lingual Code-Switching Analyzer spanning manual from-scratch Transformer engineering (Model 1, AST-verified), multilingual fine-tuning of MARBERTv2 and XLM-RoBERTa-large (Model 2), parameter-efficient Joint Multitask learning (Model 3, reaching **0.9384** LID Macro-F1 and **0.6670** Sentiment Macro-F1 in a single shared encoder), targeted normalization and character-feature ablations, fine-grained error slicing, interactive deployment, grounded documentation RAG, and three research extensions including a 200-utterance 5-annotator Egyptian corpus release. Promising future directions include adding an explicit sarcasm-detection auxiliary head to Joint Multitask training, scaling Model 1A Seq2Seq transliteration to larger Egyptian Arabizi–Arabic corpora with beam-search reranking, and expanding multi-dialect code-switched benchmarks.

## IX. Interactive Application & RAG System

To make all trained models inspectable beyond static notebooks, we built an interactive multi-tab Streamlit web application connected strictly to saved PyTorch checkpoints with zero hardcoded predictions. Users can analyze arbitrary Arabic–Franco–English text with color-coded LID tags, toggle Ablation 1 Franco normalization live, inspect subword tokenizer splits, compare Models 1–3 side by side, process batch `.txt`/`.csv` uploads, and log human feedback. To guarantee cross-platform stability (preventing Metal matrix-multiplication assertions on Apple Silicon Macs while preserving CUDA acceleration on Linux/Colab), interactive inference and dense retrieval default safely to `float32` CPU when CUDA is unavailable. Alongside live inference, a **Documentation-Grounded Hybrid RAG Chatbot** indexes all project documentation and live evaluation metrics using Reciprocal Rank Fusion over TF-IDF and multilingual sentence embeddings, surfacing inline source citations and full retrieved evidence chunks with lexical, dense, and fused scores.

## X. Research Extensions

### A. Zero-Shot Cross-Lingual Transfer (Arabic–English → Hindi–English)

To test whether representations learned exclusively on Arabic/Arabizi–English code-switching generalize to an unseen Romanized language pair, we evaluate four trained LID models zero-shot on all 744 development sentences (15,446 tokens) of LinCE Hindi–English [3] (mapping Romanized Hindi to the non-English matrix slot). As shown in Table VIII, both **MARBERTv2 LID (0.8115)** and **XLM-RoBERTa-large LID (0.8106)** transfer remarkably well without seeing a single Hindi example—achieving 0.89–0.90 F1 on English tokens and routing 64.6%–75.4% of Romanized Hindi words cleanly to the non-English matrix slot.

*TABLE VIII: Zero-Shot LID Transfer from Arabic–English Training to Unseen LinCE Hindi–English (744 Dev Sentences).*

<!-- AUTO_BLOCK:ZERO_SHOT -->
| Model (Trained on AR–EN) | Hin–Eng Macro-F1 ↑ | EN F1 | OTHER F1 | L1/Hindi Slot F1 | Hindi → Non-EN Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 1 (Scratch Encoder LID) | 0.7097 | 0.8484 | 0.6905 | 0.5902 | 0.4930 |
| Model 2 (MARBERTv2 LID) | **0.8115** | 0.9003 | 0.7212 | 0.8131 | 0.7538 |
| Model 2 (XLM-R-large LID) | 0.8106 | 0.8940 | 0.7811 | 0.7566 | 0.6455 |
| Model 3 (Multitask MARBERTv2) | 0.8054 | 0.8976 | 0.7193 | 0.7993 | 0.7368 |
<!-- END_AUTO_BLOCK:ZERO_SHOT -->

### B. Controlled Code-Switching Robustness Study

We evaluate sentiment stability across 600 `ArSarcasm-v2` test tweets while synthetically substituting Arabic content words with English equivalents across controlled ratios $r \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$. Table IX and Fig. 15 show that all three pretrained sentiment models remain highly stable across swap intensities ($\Delta$ F1 within `[-0.0047, +0.0202]`), with Joint Multitask MARBERTv2 exhibiting the highest baseline Macro-F1 (`0.6719`) and under 5% total prediction flip rate even at $r = 1.0$.

*TABLE IX: Sentiment Macro-F1 Under Controlled Arabic→English Lexical Substitution Ratios (600 ArSarcasm-v2 Test Tweets).*

<!-- AUTO_BLOCK:ROBUSTNESS -->
| Model | r = 0.0 | r = 0.2 | r = 0.4 | r = 0.6 | r = 0.8 | r = 1.0 | Δ F1 (0→1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model 2 (MARBERTv2 Sentiment) | 0.6579 | 0.6757 | 0.6757 | 0.6781 | 0.6776 | 0.6781 | +0.0202 |
| Model 2 (XLM-R-large Sentiment) | 0.6275 | 0.6361 | 0.6260 | 0.6287 | 0.6279 | 0.6283 | +0.0008 |
| Model 3 (Multitask MARBERTv2) | 0.6719 | 0.6686 | 0.6666 | 0.6685 | 0.6732 | 0.6672 | -0.0047 |
<!-- END_AUTO_BLOCK:ROBUSTNESS -->

![Sentiment Macro-F1 and prediction flip rate under controlled Arabic-to-English lexical substitution ratios.](../outputs/figures/robustness_degradation.png)

### C. Self-Annotated Dataset Release & 5-Annotator Inter-Annotator Agreement

We release our 200-utterance (2,203-token) Egyptian–Franco–English corpus annotated across all five team members (40 shared overlap posts covering 427 tokens, plus 32 unique posts per teammate). As detailed in Section II, **Word-Level LID was pre-annotated and human-verified**, yielding near-perfect agreement (**Fleiss' $\kappa = 0.8195$**, mean pairwise Cohen's $\kappa = 0.8465$, Krippendorff's $\alpha = 0.8196$; 64 majority-adjudicated edits concentrated on numeral-free Romanized Franco words such as `beygeebo`, `qeder`, and `talaby`). By contrast, **Sentence-Level Sentiment was independently annotated blind** by all five teammates, achieving **Fleiss' $\kappa = 0.6675$** (mean pairwise Cohen's $\kappa = 0.6671$, Krippendorff's $\alpha = 0.6692$), corresponding to *substantial* multi-rater agreement on the Landis & Koch scale [8], with 17 disagreements driven primarily by neutral queries carrying mild complaint framing or Egyptian irony (Table X).

*TABLE X: Five-Annotator Inter-Annotator Agreement Across the 40 Shared Overlap Posts (427 Tokens).*

<!-- AUTO_BLOCK:IAA -->
| Task | Raters | Items Evaluated | Raw Agr. | Mean Pairwise Cohen's $\kappa$ | Fleiss' $\kappa$ | Krippendorff's $\alpha$ | Disagr. |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word-Level LID (AR/EN/OTHER) | 5 | 427 tokens | 0.9391 | 0.8465 | **0.8195** | 0.8196 | 64 |
| Sentence Sentiment (NEG/NEU/POS) | 5 | 40 sentences | 0.7875 | 0.6671 | **0.6675** | 0.6692 | 17 |
<!-- END_AUTO_BLOCK:IAA -->

## XI. Ethics & AI-Assistance Disclosure

All self-annotated social media posts are drawn from public corpora/forums with personal usernames and personally identifiable information removed prior to release under CC-BY-4.0 for academic research. In accordance with Alexandria National University academic integrity policies, **AI coding assistance** (Google Antigravity / Gemini) was used to accelerate modular repository scaffolding, training/evaluation boilerplate, unit test structuring, and report/slide formatting utilities. All architectural choices, manual from-scratch Transformer AST compliance verification, full-GPU experimental executions on NVIDIA L4, independent 5-teammate sentiment annotations and human LID verification, and synchronized quantitative results were executed, audited, and verified by the five team members.

## References

1. S. Shehadi and S. Wintner, "Identifying Code-Switching in Arabizi," in *Proc. 7th Arabic Natural Language Processing Workshop (WANLP)*, 2022, pp. 194–204.
2. I. Abu Farha, W. Zaghouani, and W. Magdy, "Overview of the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic (ArSarcasm-v2)," in *Proc. 6th Arabic Natural Language Processing Workshop (WANLP)*, 2021, pp. 296–305.
3. G. Aguilar, S. Kar, and T. Solorio, "LinCE: A Centralized Benchmark for Linguistic Code-switching Evaluation," in *Proc. 12th Language Resources and Evaluation Conference (LREC)*, 2020, pp. 1803–1813.
4. M. Abdul-Mageed, A. Elmadany, and E. M. B. Nagoudi, "ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic," in *Proc. 59th Annual Meeting of the ACL*, 2021, pp. 7088–7105.
5. A. Conneau et al., "Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa)," in *Proc. 58th Annual Meeting of the ACL*, 2020, pp. 8440–8451.
6. A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
7. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. 34th Int. Conf. on Machine Learning (ICML)*, 2017, pp. 1321–1330.
8. J. R. Landis and G. G. Koch, "The Measurement of Observer Agreement for Categorical Data," *Biometrics*, vol. 33, no. 1, pp. 159–174, 1977.

## Appendix A: Reproducibility & Artifact Map

Every quantitative table in this paper is programmatically synchronized from `outputs/metrics/results.json` via `src/evaluation/report_sync.py`. Core repository artifacts are cataloged in Table XI.

*TABLE XI: Repository Reproducibility and Artifact Map.*

| Component | Repository Path | Purpose |
| :--- | :--- | :--- |
| Master Metrics & Figures | `outputs/metrics/results.json`, `outputs/figures/` | Verified full-GPU ledger (12 checkpoints, 19 figures) & 5-rater IAA |
| Model Implementations | `src/models/scratch_transformer.py`, `pretrained_separate.py`, `multitask_model.py`, `char_features.py` | Manual Model 1 (+ beam search), Model 2, Model 3, and Char-CNN/BiLSTM |
| Preprocessing & Evaluation | `src/data/preprocessing.py`, `normalizer.py`, `src/evaluation/iaa.py`, `error_analysis.py`, `zero_shot.py`, `robustness.py` | Franco-safe cleaning, normalization, slicing, bonuses, and Fleiss' $\kappa$ |
| Interactive App & RAG | `src/app/streamlit_app.py`, `inference.py`, `src/rag/pipeline.py`, `knowledge_base.py` | Checkpoint-backed Streamlit UI (MPS-safe CPU float32) & hybrid RAG |
| Team Corpus & Guidelines | `data/self_annotated/sample_gold.jsonl`, `team_annotation_sheet.xlsx`, `docs/annotation_guidelines.md` | 200-utterance 5-teammate dataset, adjudication log, and IAA guidelines |
| Executed Notebooks & Colab | `notebooks/01_`–`05_*.ipynb`, `colab_full_training_launcher.ipynb` | Executed submission notebooks & full-GPU Colab training launcher |
| Paper, Report & Slides | `docs/paper.pdf`, `docs/report.pdf`, `docs/presentation.pptx`, `scripts/export_paper_pdf.py`, `scripts/export_report_pdf.py`, `scripts/build_presentation.py` | IEEE two-column research paper, technical project report, and 11-slide widescreen deck |
