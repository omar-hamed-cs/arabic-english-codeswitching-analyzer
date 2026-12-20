# Model Architectures & Ablations Guide

## 1. System Overview
The Cross-Lingual Code-Switching Analyzer solves three coupled NLP tasks on mixed Arabic-script, Franco/Arabizi, and English social media text (e.g., `"el movie كانت gamda gedan"`):
1. **Word-Level Language Identification (LID):** Classifies every token into `AR` (Arabic script or Franco/Arabizi), `EN` (English), or `OTHER` (Named Entities, punctuation, numbers, URLs, third languages).
2. **Script & Variant Normalization:** Converts Franco/Arabizi words (preserving digits `2, 3, 5, 6, 7, 8, 9` as Arabic phonemes) into natural Arabic script while keeping genuine English words intact, and handles English written in Arabic letters (e.g., `الموفي`, `اوفر ريتد`).
3. **Downstream 3-Class Sentiment Classification:** Predicts `NEG`, `NEU`, or `POS` robustly across code-switched and dialectal text.

---

## 2. Model 1 — From-Scratch PyTorch Transformer (Encoder + Decoder)
Implemented strictly from scratch in `src/models/scratch_transformer.py` without using PyTorch's built-in `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention` modules (verified automatically by an AST audit in `tests/test_scratch_transformer.py`).

### Manual Components
- **Padding Mask (`make_padding_mask`):** Shape `(B, 1, 1, L)` preventing attention to `<PAD>` positions.
- **Causal / Look-Ahead Mask (`make_causal_mask`):** Lower-triangular `(1, 1, L, L)` preventing decoder position $t$ from attending to positions $> t$.
- **Sinusoidal Positional Encoding (`SinusoidalPositionalEncoding`):** Deterministic Vaswani et al. (2017) sin/cos wave encoding.
- **Scaled Dot-Product Attention (`ScaledDotProductAttention`):** Manual $\text{softmax}(QK^\top / \sqrt{d_k})V$ with fp16-safe mask sentinels (`-1e4` in fp16, `-1e9` in fp32) to prevent NaN overflow under AMP.
- **Multi-Head Attention (`ScratchMultiHeadAttention`):** Manual linear projections `W_q, W_k, W_v, W_o`, tensor splitting to `(B, H, L, d_k)`, and head concatenation.
- **Pre-LayerNorm Encoder & Decoder Layers:** Residual connections around masked self-attention, encoder–decoder cross-attention, and GELU position-wise FFN.

### Dual Task Heads
- **Model 1A (`ScratchSeq2SeqNormalizer`):** Full character-level Encoder–Decoder trained on `medievalo/arabizi-msa-transliteration` (36k pairs) with label smoothing (0.05) and autoregressive greedy decoding to transliterate Franco/Arabizi into Arabic script.
- **Model 1B (`ScratchEncoderLID`):** Token-classification linear head attached directly on top of `ScratchTransformerEncoder` for word-level LID (`AR`/`EN`/`OTHER`), optionally fused with Char-CNN or Char-BiLSTM.
- **Model 1C (`ScratchEncoderSentiment`):** Masked mean-pooled classification baseline on `ScratchTransformerEncoder` for 3-class sentiment.

---

## 3. Model 2 — Fine-Tuned Multilingual Encoders (Separate Models)
Implemented in `src/models/pretrained_separate.py`, fine-tuning two complementary pretrained encoders separately for LID (`PretrainedTokenLID`) and Sentiment (`PretrainedSentimentClassifier`):
- **`UBC-NLP/MARBERTv2` (~163M params):** Pretrained on 1B Arabic tweets + massive dialectal corpora (WordPiece, 100k vocabulary). Excels on Egyptian Arabic and Arabic-script social media nuances, but fragments Romanized Franco words heavily into short Latin subwords.
- **`FacebookAI/xlm-roberta-large` (~560M params):** Pretrained on 2.5TB CommonCrawl across 100 languages (SentencePiece Unigram, 250k vocabulary). Strong cross-lingual alignment across English, Arabic script, and Latin-script code-switching, requiring gradient checkpointing and gradient accumulation on 16GB GPUs (Colab T4 / Kaggle P100).

### Subword-to-Word Alignment (LID)
Word-level LID tags are aligned to the **first subword** of each word, while continuation subwords and special tokens (`[CLS]`/`<s>`, `[SEP]`/`</s>`, `<pad>`) receive label `-100` so cross-entropy loss ignores them cleanly.

---

## 4. Model 3 — Joint Multitask Model (Shared Encoder)
Implemented in `src/models/multitask_model.py` (`JointMultitaskAnalyzer`).
- Uses **one shared pretrained encoder** (`UBC-NLP/MARBERTv2` or `FacebookAI/xlm-roberta-large`) feeding **two task heads**:
  1. Token-level LID head (`Linear(H, 3)`)
  2. Sentence-level Sentiment head (blended `[CLS]` + masked-mean pooling → 2-layer GELU MLP → `3` classes)
- **Balanced Interleaved Training (`src/training/trainer_multitask.py`):** Every optimizer step accumulates gradients from both a LID mini-batch and a Sentiment mini-batch before updating shared weights, preventing task dominance or catastrophic forgetting.
- **Operational Advantage:** Halves total deployed parameter count and performs single-pass simultaneous LID + Sentiment inference compared to Model 2's two separate models.

---

## 5. Required Ablations
1. **Ablation 1 — With vs. Without Franco / Transliteration Normalization:** Evaluates LID and Sentiment on raw mixed-script inputs vs. Franco-normalized inputs produced by `FrancoDialectNormalizer` (combining Model 1's neural Seq2Seq normalizer with an Egyptian Franco lexicon and English-preservation gate).
2. **Ablation 2 — With vs. Without Character-Level Features (`src/models/char_features.py`):** Compares models without character encoders against models augmented with **Char-CNN** (multi-kernel `k=2,3,4,5` max-pooled convolutions) or **Char-BiLSTM**, integrated via gated residual fusion (`CharFeatureFusion`). Character features directly expose Franco phoneme numerals (`2, 3, 5, 7, 8, 9`) and Arabic/English affixes even when words are OOV or fragmented.

---

## 6. Research Bonuses (Section 6)
- **5.3a Zero-Shot Cross-Lingual Transfer (`src/evaluation/zero_shot.py`):** Models trained exclusively on Arabic/Arabizi–English LID are evaluated zero-shot on unseen **LinCE Hindi–English (`lid_hineng`)**, analyzing how `EN` and `OTHER` transfer cleanly while Romanized Hindi tests cross-lingual non-English discrimination.
- **5.3b Robustness Study (`src/evaluation/robustness.py`):** Synthetically swaps Arabic content words with English equivalents at controlled ratios `r ∈ {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}` to measure Sentiment Macro-F1 degradation and prediction flip rate.
- **5.3c Self-Annotated Dataset Release & 5-Annotator IAA (`src/evaluation/iaa.py`):** Releases 200 real Egyptian/Franco/English utterances (2,203 tokens; 40 shared overlap posts across 5 teammates) with `docs/annotation_guidelines.md`, Fleiss' $\kappa$, mean pairwise Cohen's $\kappa$, and Krippendorff's $\alpha$.
