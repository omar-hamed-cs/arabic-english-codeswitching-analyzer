# Cross-Lingual Code-Switching Analyzer (NLP Final Project — Option 1)

A complete, reproducible NLP system for mixed-language social media text combining **Arabic script** (MSA & Egyptian dialect), **Franco / Arabizi** (Romanized Arabic with phoneme digits `2, 3, 5, 6, 7, 8, 9`), and **English** (including English written in Arabic letters).

> **Example Input:** `"el movie كانت gamda gedan"`
> 1. **Word-Level Language Identification (LID):** `el/AR  movie/EN  كانت/AR  gamda/AR  gedan/AR`
> 2. **Script & Variant Normalization:** `"ال movie كانت جامدة جدا"`
> 3. **Downstream 3-Class Sentiment:** `POS` (`NEG` / `NEU` / `POS`)

---

## Key Features & Specification Coverage

| Requirement | Implementation |
| :--- | :--- |
| **Model 1 (From-Scratch PyTorch Transformer)** | 100% manual `ScaledDotProductAttention`, `ScratchMultiHeadAttention`, `SinusoidalPositionalEncoding`, Pre-LN Encoder/Decoder layers, padding & causal masks (`src/models/scratch_transformer.py`). Zero `nn.Transformer*` or `nn.MultiheadAttention` usage (verified by AST unit test). Used as Seq2Seq Normalizer + Encoder LID + Encoder Sentiment baseline. |
| **Model 2 (Fine-Tuned Multilingual Encoders)** | Separate fine-tuning of **`UBC-NLP/MARBERTv2`** and **`FacebookAI/xlm-roberta-large`** for Token LID and 3-class Sentiment (`src/models/pretrained_separate.py`), with explicit Arabic vs. Franco subword fertility analysis (`src/evaluation/tokenizer_analysis.py`). |
| **Model 3 (Joint Multitask Model)** | Single shared pretrained encoder with dual heads (Token LID + Sentence Sentiment) trained jointly via balanced interleaved batches (`src/models/multitask_model.py`, `src/training/trainer_multitask.py`). |
| **Ablation 1 (Franco Normalization)** | Evaluates LID and Sentiment on raw text vs. Franco-normalized text via `FrancoDialectNormalizer` (Model 1 Seq2Seq + Egyptian Franco lexicon + English preservation gate). |
| **Ablation 2 (Character-Level Features)** | Multi-kernel `CharCNNEncoder` and `CharBiLSTMEncoder` integrated via gated residual fusion (`src/models/char_features.py`). |
| **Error Analysis (Mandatory Slicing)** | Slices performance by **(a) Switch Point** (intra-sentential vs. inter-sentential & switch boundary tokens), **(b) Script** (Arabic script vs. Franco/Arabizi vs. English), and **(c) Dialect** (`msa`, `egypt`, `gulf`, `levant`, `magreb`) in `src/evaluation/error_analysis.py`. |
| **Bonus 5.1 (Interactive Web App)** | Multi-tab Streamlit app (`src/app/streamlit_app.py`) connected strictly to live trained checkpoints in `checkpoints/` (no hardcoded outputs): single-text analysis, side-by-side model comparison, batch `.txt`/`.csv` upload, and user feedback logging. |
| **Bonus 5.2 (Documentation RAG Chatbot)** | Hybrid Dense + TF-IDF Reciprocal Rank Fusion RAG pipeline (`src/rag/pipeline.py`) indexing project docs + live metrics JSON, showing grounded citations and visible retrieved chunks. |
| **Bonus 5.3a (Zero-Shot Transfer)** | Evaluates Arabic–English LID models zero-shot on unseen **LinCE Hindi–English (`lid_hineng`)** (`src/evaluation/zero_shot.py`). |
| **Bonus 5.3b (Robustness Study)** | Synthetically swaps Arabic content words with English equivalents across controlled ratios `0.0 → 1.0` and plots Macro-F1 & flip-rate degradation (`src/evaluation/robustness.py`). |
| **Bonus 5.3c (Dataset Release & IAA)** | Releases 90 balanced Egyptian/Franco/English utterances (`data/self_annotated/`), written guidelines (`docs/annotation_guidelines.md`), and Cohen's $\kappa$ / Krippendorff's $\alpha$ (`src/evaluation/iaa.py`). |
| **Exact Metric Synchronization** | All numbers are written to `outputs/metrics/results.json` and auto-injected into `docs/report.md` via `src/evaluation/report_sync.py`. |

---

## Repository Structure

```text
NLP project/
├── configs/default.yaml                     # Unified hyperparameters for smoke (local M1) & full (Colab/Kaggle GPU)
├── data/self_annotated/                     # 90-sentence self-annotated gold corpus, IAA passes & Dataset Card
├── docs/
│   ├── annotation_guidelines.md             # Formal team annotation guidelines (LID, Normalization, Sentiment, IAA)
│   ├── architecture_guide.md                # Model 1, 2, 3, Ablations & Bonus technical documentation (RAG KB)
│   ├── app_user_guide.md                    # Interactive Streamlit app documentation (RAG KB)
│   ├── dataset_and_preprocessing.md         # Dataset cards, Franco-safe preprocessing & biases (RAG KB)
│   └── report.md                            # Complete 8-section (+ Bonus sections) report auto-synced with metrics JSON
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_model1_scratch_transformer.ipynb
│   ├── 03_model2_pretrained_separate.ipynb
│   ├── 04_model3_multitask_and_ablations.ipynb
│   ├── 05_evaluation_and_bonuses.ipynb
│   └── colab_full_training_launcher.ipynb   # One-click Google Colab / Kaggle GPU full training notebook
├── scripts/
│   ├── build_self_annotated_dataset.py      # Reproducible self-annotated JSONL/CSV builder
│   ├── generate_notebooks.py                # Reproducible nbformat v4 notebook generator
│   └── run_pipeline.py                      # End-to-end CLI runner (--mode smoke|full --stage all|...)
├── src/
│   ├── app/                                 # CheckpointInferenceEngine + Streamlit UI (Bonus 5.1)
│   ├── data/                                # Loaders, Franco-safe preprocessing, Normalizer, Tokenizers, Datasets
│   ├── evaluation/                          # Metrics, Error Analysis, Tokenizer Analysis, Zero-Shot, Robustness, IAA, Report Sync
│   ├── models/                              # Scratch Transformer, CharCNN/BiLSTM, Pretrained Separate, Joint Multitask
│   ├── rag/                                 # Documentation KB chunker + Hybrid RAG pipeline (Bonus 5.2)
│   ├── training/                            # Trainers for Models 1, 2, and 3
│   └── utils/                               # Seeding, device detection, config & JSON metrics ledger
└── tests/                                   # Automated pytest suite (including AST prohibition audit for Model 1)
```

---

## Quickstart

### 1. Environment Setup
```bash
pip install -r requirements.txt
pytest -q
```

### 2. Fast Local Verification (Apple M1 / CPU Smoke Run)
Trains real lightweight checkpoints on subsampled public data across all 3 models, both ablations, all 3 research bonuses, plots figures, and syncs `docs/report.md`:
```bash
python3 scripts/run_pipeline.py --mode smoke --stage all
```

### 3. Full-Scale GPU Training (Google Colab A100 `bf16` or T4/P100 `fp16`)
To fine-tune both **`UBC-NLP/MARBERTv2`** and **`FacebookAI/xlm-roberta-large`** on the full datasets:
1. Open `notebooks/colab_full_training_launcher.ipynb` on Google Colab (**A100 40GB/80GB** auto-selects `--mode a100` with native `bf16`, larger batch sizes, and per-stage Google Drive checkpointing/auto-resume; T4/P100 uses `--mode full` with `fp16`), OR run directly on a CUDA machine:
```bash
# Colab A100 (40GB/80GB) — native bf16 + larger batch sizes
python3 scripts/run_pipeline.py --mode a100 --stage all

# T4 / P100 (16GB) — fp16 + gradient checkpointing
python3 scripts/run_pipeline.py --mode full --stage all
```
2. Download `trained_artifacts_a100.zip` (or `checkpoints/`, `outputs/`, and `docs/report.md`) from your Google Drive `MyDrive/NLP_CodeSwitching_Artifacts/` back into your local project root.

### 4. Importing Your Team's 5-Annotator Google Sheet CSV (Bonus 5.3c Fleiss' $\kappa$)
Export your Google Sheet as CSV (supports both **wide** 5-annotator columns and **long** stacked `annotator` rows, plus inline `token/LABEL` or space-separated labels) and run:
```bash
# Export a ready-to-upload 5-annotator template if needed:
python3 scripts/import_google_sheet_annotations.py --export-template wide

# Validate & import your team's Google Sheet CSV + compute 5-annotator Fleiss' kappa & pairwise Cohen's kappa:
python3 scripts/import_google_sheet_annotations.py --csv path/to/team_annotations.csv --replace-existing
```

### 5. Launch the Interactive Web App & RAG Chatbot (Bonuses 5.1 & 5.2)
```bash
streamlit run src/app/streamlit_app.py
```

---

## AI-Assistance Disclosure
In accordance with course academic integrity guidelines, **AI coding assistance** (Google Antigravity / Gemini) was used during development to help architect the modular `src/` repository, implement boilerplate training/evaluation loops, draft documentation and annotation templates, and structure unit tests. All architectural design decisions, dataset selections, manual from-scratch Transformer verification, experimental runs, checkpoint evaluations, and final report figures/tables are programmatically verified from live code executions (`outputs/metrics/results.json`) and reviewed by the project author(s). Before final course submission, human team members should independently verify/complete `data/self_annotated/annotator_b.jsonl` following `docs/annotation_guidelines.md` and run full GPU training (`--mode full`) on Colab/Kaggle to populate final full-scale benchmark metrics.
