# Cross-Lingual Code-Switching Analyzer (NLP Final Project — Option 1)

**University:** Alexandria National University — Final Project: Natural Language Processing (Option 1: Cross-Lingual Code-Switching Analyzer)
**GitHub Repository:** [https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer](https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer)

### Team Members
| Name | Student ID |
| :--- | :---: |
| Omar Elsayed | `2305057` |
| Malak Gehad | `2305249` |
| Yasser Ali Mohamed | `2305268` |
| Mohamed Elsayed Mohamed Ahmed | `2305273` |
| Mohamed Ashraf Fathy | `2305181` |

---

A complete, reproducible NLP system for mixed-language social media text combining **Arabic script** (MSA & Egyptian dialect), **Franco / Arabizi** (Romanized Arabic with phoneme digits `2, 3, 5, 6, 7, 8, 9`), and **English** (including English written in Arabic letters).

> **Example Input:** `"el movie كانت gamda gedan"`
> 1. **Word-Level Language Identification (LID):** `el/AR  movie/EN  كانت/AR  gamda/AR  gedan/AR`
> 2. **Script & Variant Normalization:** `"ال movie كانت جامدة جدا"`
> 3. **Downstream 3-Class Sentiment:** `POS` (`NEG` / `NEU` / `POS`)

---

## Key Features & Specification Coverage

| Requirement | Implementation |
| :--- | :--- |
| **Model 1 (From-Scratch PyTorch Transformer)** | 100% manual `ScaledDotProductAttention`, `ScratchMultiHeadAttention`, `SinusoidalPositionalEncoding`, Pre-LN Encoder/Decoder layers, padding & causal masks (`src/models/scratch_transformer.py`). Zero `nn.Transformer*` or `nn.MultiheadAttention` usage (verified by AST unit test). Used as Seq2Seq Normalizer (CER `0.2676`, Char-F1 `0.8593`) + Encoder LID (`0.8851` → `0.9135` with Char-CNN) + Encoder Sentiment baseline (`0.5217`). |
| **Model 2 (Fine-Tuned Multilingual Encoders)** | Separate fine-tuning of **`UBC-NLP/MARBERTv2`** (LID `0.9349`, Sentiment `0.6692`) and **`FacebookAI/xlm-roberta-large`** (LID `0.9358`, Sentiment `0.6290`) on full datasets (`src/models/pretrained_separate.py`), with explicit Arabic vs. Franco subword fertility analysis (`src/evaluation/tokenizer_analysis.py`). |
| **Model 3 (Joint Multitask Model)** | Single shared pretrained encoder with dual heads (Token LID + Sentence Sentiment) trained jointly via balanced interleaved batches (`src/models/multitask_model.py`, `src/training/trainer_multitask.py`): **MARBERTv2** achieves LID `0.9363` / Sentiment `0.6670` (halving params), and **XLM-R-large** achieves the overall best LID Macro-F1 of **`0.9384`**. |
| **Ablation 1 (Franco Normalization)** | Evaluates LID and Sentiment on raw text vs. Franco-normalized text via `FrancoDialectNormalizer` (Model 1 Seq2Seq + Egyptian Franco lexicon + English preservation gate) — boosting Sentiment Macro-F1 by **`+0.1779`** (MARBERTv2) and **`+0.2123`** (Multitask MARBERTv2) on code-switched Franco text. |
| **Ablation 2 (Character-Level Features)** | Multi-kernel `CharCNNEncoder` and `CharBiLSTMEncoder` integrated via gated residual fusion (`src/models/char_features.py`), boosting Model 1 Scratch LID by **`+0.0284`** (`0.8851 → 0.9135`). |
| **Error Analysis (Mandatory Slicing)** | Slices performance by **(a) Switch Point** (intra-sentential vs. inter-sentential & switch boundary tokens), **(b) Script** (Arabic script `98.91%`, Arabizi `94.51%`, English `98.02%`), and **(c) Dialect** (`msa`, `egypt`, `gulf`, `levant`, `magreb`) in `src/evaluation/error_analysis.py`. |
| **Bonus 5.1 (Interactive Web App)** | Multi-tab Streamlit app (`src/app/streamlit_app.py`) connected strictly to live trained checkpoints in `checkpoints/` (no hardcoded outputs): single-text analysis, side-by-side model comparison, batch `.txt`/`.csv` upload, and user feedback logging. |
| **Bonus 5.2 (Documentation RAG Chatbot)** | Hybrid Dense + TF-IDF Reciprocal Rank Fusion RAG pipeline (`src/rag/pipeline.py`) indexing project docs + live metrics JSON, showing grounded citations and visible retrieved chunks. |
| **Bonus 5.3a (Zero-Shot Transfer)** | Evaluates Arabic–English LID models zero-shot on unseen **LinCE Hindi–English (`lid_hineng`, 744 sentences / 15,446 tokens)** (`src/evaluation/zero_shot.py`), reaching **`0.8115`** Macro-F1 (`MARBERTv2 LID`). |
| **Bonus 5.3b (Robustness Study)** | Swaps Arabic content words with English equivalents across controlled ratios `0.0 → 1.0` and plots Macro-F1 & flip-rate degradation (`src/evaluation/robustness.py`). |
| **Bonus 5.3c (Dataset Release & 5-Annotator IAA)** | Releases **200 real Egyptian–Franco–English utterances (`2,203` tokens)** in `data/self_annotated/` annotated by all 5 teammates (40 shared overlap posts + 32 unique posts/teammate; LID pre-annotated & human-verified, Sentiment independently annotated), with written guidelines (`docs/annotation_guidelines.md`), Fleiss' $\kappa$ (`0.8195` LID / `0.6675` Sentiment), mean pairwise Cohen's $\kappa$, and Krippendorff's $\alpha$ (`src/evaluation/iaa.py`). |
| **Exact Metric Synchronization** | All full-GPU numbers and live 5-annotator IAA scores are stored in `outputs/metrics/results.json` and auto-injected into `docs/report.md` (exported to `docs/report.pdf`) via `src/evaluation/report_sync.py`. |

---

## Repository Structure

```text
arabic-english-codeswitching-analyzer/
├── configs/default.yaml                     # Unified hyperparameters for smoke (local M1/CPU), full (L4/T4/P100), & a100 (bf16)
├── data/self_annotated/                     # 200-utterance 5-teammate gold corpus (sample_gold.jsonl/.csv), 5 annotator_*.jsonl passes, adjudication_log.csv, team_annotation_sheet.xlsx & DATASET_CARD.md
├── docs/
│   ├── annotation_guidelines.md             # Formal team annotation guidelines (LID, Normalization, Sentiment, 5-Annotator IAA)
│   ├── architecture_guide.md                # Model 1, 2, 3, Ablations & Bonus technical documentation (RAG KB)
│   ├── app_user_guide.md                    # Interactive Streamlit app documentation (RAG KB)
│   ├── dataset_and_preprocessing.md         # Dataset cards, Franco-safe preprocessing & biases (RAG KB)
│   ├── paper.md                             # IEEE two-column research paper source auto-synced with outputs/metrics/results.json
│   ├── paper.pdf                            # Publication-ready 11-page IEEE two-column research paper (TABLE I–XI, Fig. 1–15)
│   ├── report.md                            # Comprehensive single-column technical project report auto-synced with results.json
│   ├── report.pdf                           # Modern single-column technical project report PDF with cover page, KPI scorecard & runbook
│   └── presentation.pptx                    # 11-slide 16:9 widescreen defense presentation deck with speaker notes
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_model1_scratch_transformer.ipynb
│   ├── 03_model2_pretrained_separate.ipynb
│   ├── 04_model3_multitask_and_ablations.ipynb
│   ├── 05_evaluation_and_bonuses.ipynb
│   └── colab_full_training_launcher.ipynb   # One-click Google Colab GPU full training notebook with per-stage Drive sync
├── outputs/
│   ├── figures/                             # 19 full-GPU plots (EDA, tokenizer fertility, loss curves, confusion matrices, robustness)
│   └── metrics/results.json                 # Master full-GPU metrics + live 5-annotator Fleiss' kappa IAA ledger
├── scripts/
│   ├── build_presentation.py                # Generates 11-slide widescreen docs/presentation.pptx dynamically from results.json & figures
│   ├── export_paper_pdf.py                  # Renders Mermaid diagrams & exports docs/paper.md -> IEEE two-column docs/paper.pdf
│   ├── export_report_pdf.py                 # Renders Mermaid diagrams & exports docs/report.md -> Technical Project Report docs/report.pdf
│   ├── generate_notebooks.py                # Reproducible nbformat v4 notebook generator (absolute `from src...` imports)
│   ├── import_google_sheet_annotations.py   # Multi-tab .xlsx / .csv 5-annotator importer & non-destructive IAA ledger merger
│   ├── run_pipeline.py                      # End-to-end CLI runner (--mode smoke|full|a100 --stage all|...)
│   └── sync_full_gpu_checkpoints.py         # Full-checkpoint evaluation & figure rebuild utility
├── src/
│   ├── app/                                 # CheckpointInferenceEngine + Streamlit UI (Bonus 5.1)
│   ├── data/                                # Loaders, Franco-safe preprocessing, Normalizer, Tokenizers, Datasets
│   ├── evaluation/                          # Metrics, Error Analysis, Tokenizer Analysis, Zero-Shot, Robustness, IAA, Report Sync
│   ├── models/                              # Scratch Transformer, CharCNN/BiLSTM, Pretrained Separate, Joint Multitask
│   ├── rag/                                 # Documentation KB chunker + Hybrid RAG pipeline (Bonus 5.2)
│   ├── training/                            # Trainers for Models 1, 2, and 3
│   └── utils/                               # Seeding, device detection, config & JSON metrics ledger
└── tests/                                   # Automated pytest suite (including AST prohibition audit for Model 1 & 5-annotator IAA)
```

> **Note on `checkpoints/`:** Heavy PyTorch `.pt` weights (~7.7 GB total across all 12 full-GPU checkpoints) are intentionally gitignored. All verified full-GPU evaluation metrics (`outputs/metrics/results.json`), figures (`outputs/figures/`), and imported 5-teammate annotations (`data/self_annotated/`) are tracked directly in this repository.

---

## Quickstart

### 1. Environment Setup & Unit Tests
```bash
pip install -r requirements.txt
pytest -q
```

### 2. Re-Importing the 5-Teammate Excel Workbook & Recomputing Fleiss' $\kappa$
Our real 5-teammate dataset (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) is already imported in `data/self_annotated/` and used by default across all scripts, notebooks, and tests. To re-run the import from `data/self_annotated/team_annotation_sheet.xlsx` (supporting both full `AR EN OTHER` tags and `a/e/o` shorthand) and non-destructively refresh `bonuses.iaa` in `outputs/metrics/results.json`:
```bash
python3 scripts/import_google_sheet_annotations.py \
  --input data/self_annotated/team_annotation_sheet.xlsx \
  --replace-existing \
  --merge-metrics outputs/metrics/results.json
```

### 3. Full-Scale GPU Training (Google Colab A100 `bf16` or L4/T4/P100 `fp16`)
To reproduce full-scale training for all 12 checkpoints (including both **`UBC-NLP/MARBERTv2`** and **`FacebookAI/xlm-roberta-large`**):
1. Open `notebooks/colab_full_training_launcher.ipynb` on Google Colab (**A100 40GB/80GB** auto-selects `--mode a100` with native `bf16`; L4/T4/P100 uses `--mode full` with `fp16` and per-stage Google Drive checkpointing/auto-resume), OR run directly on a CUDA machine:
```bash
# Colab A100 (40GB/80GB) — native bf16 + larger batch sizes
python3 scripts/run_pipeline.py --mode a100 --stage all

# L4 / T4 / P100 (16–24GB) — fp16 + gradient checkpointing
python3 scripts/run_pipeline.py --mode full --stage all
```
2. For fast local verification on Apple Silicon MPS / CPU:
```bash
python3 scripts/run_pipeline.py --mode smoke --stage all
```

### 4. Launch the Interactive Web App & RAG Chatbot (Bonuses 5.1 & 5.2)
Place trained checkpoints into `checkpoints/` and run:
```bash
streamlit run src/app/streamlit_app.py
```

---

## AI-Assistance Disclosure
In accordance with Alexandria National University academic integrity guidelines, **AI coding assistance** (Google Antigravity / Gemini) was used during development to help architect the modular `src/` repository, implement training/evaluation boilerplate, refine documentation and PDF export tooling, and structure unit tests. All architectural design decisions, dataset selections, manual from-scratch Transformer AST compliance verification, full-GPU experimental runs on NVIDIA L4 (`outputs/metrics/results.json`), independent 5-teammate sentiment annotations and human LID verification (`data/self_annotated/team_annotation_sheet.xlsx`), and final report figures/tables were executed, audited, and verified by the team members listed above.
