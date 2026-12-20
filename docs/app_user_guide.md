# Interactive Web App & RAG Chatbot User Guide

## 1. Launching the App
From the project root directory, run:
```bash
streamlit run src/app/streamlit_app.py
```
The app automatically discovers all real trained PyTorch checkpoints inside `checkpoints/` and loads live metrics from `outputs/metrics/results.json`. **No predictions are ever hardcoded.** If a checkpoint (such as `model2_xlmr_lid.pt`) has not yet been trained on GPU, the UI explicitly displays its status as unavailable until the checkpoint file is placed in `checkpoints/`.

## 2. Tabs & Features
### Tab 1 — Single-Text Analyzer
- Enter any mixed Arabic, Egyptian dialect, Franco/Arabizi, or English text (or click one of the curated preset buttons such as `"el movie كانت gamda gedan"`).
- Select any loaded model:
  - **Model 1 (From-Scratch Transformer):** Uses `model1_scratch_lid.pt`, `model1_scratch_norm.pt`, and `model1_scratch_sent.pt`.
  - **Model 2 (MARBERTv2 Separate):** Uses `model2_marbert_lid.pt` and `model2_marbert_sent.pt`.
  - **Model 2 (XLM-RoBERTa-large Separate):** Available automatically after running full GPU training (`--mode full`).
  - **Model 3 (Joint Multitask MARBERTv2 / XLM-R):** Performs single-pass simultaneous LID + Sentiment inference from one shared checkpoint.
- **Live Ablation Toggle ("Apply Franco Normalization before Inference"):** Observe in real time how normalizing Franco/Arabizi tokens (`3ayez → عايز`, `gamda → جامدة`) affects subword tokenization, LID confidence, and sentiment polarity.
- **Outputs Displayed:**
  1. Color-coded Word-Level LID tags (`AR`, `EN`, `OTHER`) with per-token confidence.
  2. Script & Variant Normalization output plus a word-by-word transformation diff table.
  3. Downstream Sentiment classification (`POS`, `NEU`, `NEG`) with probability distribution bar chart.
  4. Subword Tokenizer Split Inspector showing exactly how the selected model splits each token.
- **User Feedback Widget:** Rate the model output (`Helpful` / `Incorrect`), optionally supply the corrected sentiment label and a short note, and save directly to `outputs/feedback_log.jsonl`.

### Tab 2 — Side-by-Side Model Comparison
- Runs the same input text through ALL available checkpoints simultaneously.
- Displays a structured comparison table of predicted sentiment, confidence, inference latency (ms), and aligned token-by-token LID tags so users can inspect where Scratch, Separate Pretrained, and Joint Multitask models agree or disagree.

### Tab 3 — Batch Upload (`.txt` / `.csv`)
- Upload a newline-delimited `.txt` file or a `.csv` file containing a `text` column.
- Runs live inference across every row using the chosen checkpoint and provides a one-click CSV download containing normalized text, token LID sequences, predicted sentiment, and confidence.

### Tab 4 — Documentation RAG Chatbot (Bonus 5.2)
- Ask any question about the project's models, datasets, preprocessing rules, ablations, evaluation results, or app usage.
- Powered by `src/rag/pipeline.py`, which indexes `docs/*.md`, `README.md`, `data/self_annotated/DATASET_CARD.md`, and live metrics from `outputs/metrics/results.json` using hybrid Dense + TF-IDF Reciprocal Rank Fusion (RRF).
- Every answer displays inline source citations AND an expandable **"Retrieved Evidence Chunks"** inspector listing the exact retrieved passages, source files, section titles, and similarity scores.

### Tab 5 — Experiment Metrics & Feedback Log
- Displays the live contents of `outputs/metrics/results.json`, generated loss/confusion/robustness/fertility figures from `outputs/figures/`, and a live log of submitted user feedback from `outputs/feedback_log.jsonl`.

## 3. Upgrading from Local Smoke Checkpoints to Full GPU Checkpoints
1. Run `notebooks/colab_full_training_launcher.ipynb` on Google Colab (T4/L4/A100) or Kaggle (P100).
2. Download the resulting `checkpoints/` and `outputs/` archive into your local project root.
3. Restart `streamlit run src/app/streamlit_app.py` — the app immediately uses the full-scale MARBERTv2, XLM-RoBERTa-large, Multitask, and Scratch checkpoints.
