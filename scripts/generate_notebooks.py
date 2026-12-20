"""Build all 6 project Jupyter notebooks cleanly using nbformat v4."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_ROOT / "notebooks"


def _make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}
    for ctype, content in cells:
        if ctype == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(content.strip()))
        else:
            nb.cells.append(nbf.v4.new_code_cell(content.strip()))
    return nb


def build_all_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Notebook 01: EDA, Preprocessing & Tokenization Analysis
    # ------------------------------------------------------------------
    nb01 = _make_nb([
        ("md", """# Notebook 01 — Exploratory Data Analysis, Preprocessing & Tokenization Analysis
**Project:** Cross-Lingual Code-Switching Analyzer (Arabic Script + Franco/Arabizi + Egyptian Dialect + English)
**University:** Alexandria National University — Final Project: Natural Language Processing (Option 1)

This notebook covers:
1. Loading & auditing all verified public datasets (`HaifaCLG/Arabizi` LID, `medievalo/arabizi-msa-transliteration` & `rabeeeehh/arabizi-kit-corpus` Normalization, `arbml/ArSarcasm_v2` Sentiment, `LinCE` Hindi–English Zero-Shot) plus our 200-utterance 5-annotator Egyptian team dataset (`data/self_annotated/sample_gold.jsonl`).
2. Detecting missing values, duplicates, malformed rows, sequence length distributions, class imbalance, and dialect skew.
3. Language-aware preprocessing preserving Franco digits (`2, 3, 5, 6, 7, 8, 9`) and punctuation.
4. Explicit tokenizer splitting & subword fertility analysis comparing **`UBC-NLP/MARBERTv2`** vs. **`FacebookAI/xlm-roberta-large`** on Arabic script vs. Franco/Arabizi vs. English."""),
        ("code", """import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed, get_hardware_summary
from src.utils.config import load_config, ensure_dirs
from src.data.loaders import (
    load_lid_dataset,
    load_normalization_dataset,
    load_sentiment_dataset,
    load_zero_shot_hineng_lid,
    load_self_annotated_dataset,
)
from src.data.preprocessing import clean_social_text, tokenize_social_text, detect_token_script
from src.data.normalizer import FrancoDialectNormalizer
from src.evaluation.tokenizer_analysis import inspect_tokenizer_splitting

MODE = "full"  # Set to "smoke" for quick local CPU/MPS verification
cfg = load_config(mode=MODE)
ensure_dirs(cfg)
set_seed(cfg["project"]["seed"])
print("Hardware:", get_hardware_summary())"""),
        ("md", "## 1. Load & Audit All Datasets"),
        ("code", """lid_splits, lid_eda = load_lid_dataset(cache_dir=PROJECT_ROOT / "data/cache", seed=42, max_samples=None)
norm_splits, norm_eda = load_normalization_dataset(seed=42, max_train_samples=None)
sent_splits, sent_eda = load_sentiment_dataset(seed=42, max_samples=None)
hineng_recs, hineng_eda = load_zero_shot_hineng_lid(max_samples=None, seed=42)
self_recs = load_self_annotated_dataset(PROJECT_ROOT / "data/self_annotated/sample_gold.jsonl")

print("=== LID (HaifaCLG/Arabizi) EDA ===")
for k, v in lid_eda.items():
    print(f"  {k}: {v}")

print("\\n=== Normalization EDA ===")
for k, v in norm_eda.items():
    print(f"  {k}: {v}")

print("\\n=== Sentiment (ArSarcasm_v2) EDA ===")
for k, v in sent_eda.items():
    print(f"  {k}: {v}")

print("\\n=== Zero-Shot LinCE Hin-Eng EDA ===")
print(" ", hineng_eda)
print(f"\\n=== Team Self-Annotated Dataset: {len(self_recs)} sentences ({sum(len(r['tokens']) for r in self_recs)} tokens) ===")"""),
        ("md", "## 2. Language-Aware Preprocessing Verification (Preserving Franco Digits & Punctuation)"),
        ("code", """examples = [
    "el movie كانت gamda gedan",
    "ana 3ayez 7aga 7elwa w saree3a el-naharda!! @friend https://example.com",
    "الموفي كان بجد اوفر ريتد and waste of time...",
    "msh fahem leh el app keeps crashing ba3d el update?!",
]
normalizer = FrancoDialectNormalizer(normalize_english_in_arabic=True)

rows = []
for ex in examples:
    cleaned = clean_social_text(ex)
    toks = tokenize_social_text(cleaned)
    scripts = [detect_token_script(t) for t in toks]
    norm_res = normalizer.normalize_text(cleaned)
    rows.append({
        "raw": ex,
        "cleaned": cleaned,
        "tokens_and_scripts": list(zip(toks, scripts)),
        "normalized": norm_res["normalized_text"],
    })
pd.set_option("display.max_colwidth", 120)
display(pd.DataFrame(rows))"""),
        ("md", "## 3. Pretrained Tokenizer Comparison: `UBC-NLP/MARBERTv2` vs. `FacebookAI/xlm-roberta-large`\nNotice how **MARBERTv2** keeps Arabic-script words almost intact (fertility ~1.1) while aggressively splitting Romanized Franco words (`3ayez`, `gamda`, `gedan`) into short subwords, whereas **XLM-RoBERTa-large** handles English and Latin subwords smoothly while splitting Arabic dialect morphology slightly more."),
        ("code", """fig_path = PROJECT_ROOT / "outputs/figures/tokenizer_fertility.png"
tok_report = inspect_tokenizer_splitting(
    tokenizer_names=("UBC-NLP/MARBERTv2", "FacebookAI/xlm-roberta-large"),
    lid_records=lid_splits["test"],
    figure_path=fig_path,
)

for name, splits in tok_report["sentence_examples"].items():
    print(f"\\n=== {name} ===")
    for sent, pieces in splits.items():
        print(f"  Input : {sent}")
        print(f"  Pieces ({len(pieces)}): {pieces}")

for fig_name in ["eda_distributions.png", "tokenizer_fertility.png"]:
    fp = PROJECT_ROOT / "outputs/figures" / fig_name
    if fp.exists():
        display(Image(filename=str(fp)))"""),
    ])
    nbf.write(nb01, NB_DIR / "01_eda_and_preprocessing.ipynb")

    # ------------------------------------------------------------------
    # Notebook 02: Model 1 — From-Scratch PyTorch Transformer
    # ------------------------------------------------------------------
    nb02 = _make_nb([
        ("md", """# Notebook 02 — Model 1: From-Scratch PyTorch Transformer (Encoder + Decoder)
Strictly implements every Transformer component manually without `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`:
- **Model 1A (`ScratchSeq2SeqNormalizer`):** Full Encoder–Decoder for character-level Franco/Arabizi → Arabic normalization.
- **Model 1B (`ScratchEncoderLID`):** Token-classification head on the Scratch Encoder for word-level LID (with Ablation 2: Char-CNN & Char-BiLSTM).
- **Model 1C (`ScratchEncoderSentiment`):** Pooled Scratch Encoder baseline for 3-class Sentiment."""),
        ("code", """import ast
import sys
from pathlib import Path
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 1. Automated AST Prohibition Audit
src_path = PROJECT_ROOT / "src/models/scratch_transformer.py"
tree = ast.parse(src_path.read_text(encoding="utf-8"))
FORBIDDEN = {"Transformer", "TransformerEncoder", "TransformerDecoder", "TransformerEncoderLayer", "TransformerDecoderLayer", "MultiheadAttention"}
used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
violations = FORBIDDEN & used
assert not violations, f"Prohibited modules detected: {violations}"
print("AST Compliance Audit PASSED — zero prohibited PyTorch Transformer modules referenced.")"""),
        ("md", "## 2. Train Model 1A (Seq2Seq Normalization), Model 1B (LID + Char Ablations), and Model 1C (Sentiment)"),
        ("code", """from scripts.run_pipeline import run_pipeline

MODE = "full"  # Set to "smoke" for fast local CPU/MPS verification
run_pipeline(mode=MODE, stage="model1")"""),
        ("md", "## 3. Inspect Model 1 Metrics, Loss Curves & Sample Transliterations"),
        ("code", """import pandas as pd
from src.utils.io import load_json

ledger = load_json(PROJECT_ROOT / "outputs/metrics/results.json")
m1_keys = [k for k in ledger.get("models", {}) if k.startswith("model1_")]
rows = [{
    "model": k,
    "backbone": ledger["models"][k].get("backbone"),
    "lid_macro_f1": ledger["models"][k].get("lid_macro_f1"),
    "sent_macro_f1": ledger["models"][k].get("sentiment_macro_f1"),
    "norm_cer": ledger["models"][k].get("norm_cer"),
    "norm_exact_match": ledger["models"][k].get("norm_exact_match"),
    "params_M": ledger["models"][k].get("params_millions"),
    "train_sec": ledger["models"][k].get("train_time_sec"),
} for k in m1_keys]
display(pd.DataFrame(rows))

print("\\nSample Model 1A Seq2Seq Normalization Predictions:")
display(pd.DataFrame(ledger["models"]["model1_scratch_norm"].get("sample_predictions", [])))

for fig_name in [
    "loss_model1_norm.png",
    "loss_model1_lid.png",
    "loss_model1_lid_char_cnn.png",
    "loss_model1_lid_char_bilstm.png",
    "loss_model1_sent.png",
]:
    fp = PROJECT_ROOT / "outputs/figures" / fig_name
    if fp.exists():
        display(Image(filename=str(fp)))"""),
    ])
    nbf.write(nb02, NB_DIR / "02_model1_scratch_transformer.ipynb")

    # ------------------------------------------------------------------
    # Notebook 03: Model 2 — Fine-Tuned Multilingual Encoders (Separate)
    # ------------------------------------------------------------------
    nb03 = _make_nb([
        ("md", """# Notebook 03 — Model 2: Fine-Tuned Multilingual Encoders (Separate Models)
Fine-tunes **`UBC-NLP/MARBERTv2`** and **`FacebookAI/xlm-roberta-large`** separately for:
- **Model 2A:** Token-level Language Identification (`AR`, `EN`, `OTHER`) — without & with Char-CNN fusion (Ablation 2)
- **Model 2B:** Sentence-level 3-class Sentiment (`NEG`, `NEU`, `POS`) with class-balanced cross-entropy loss"""),
        ("code", """import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_pipeline import run_pipeline
from src.utils.io import load_json

MODE = "full"  # Set MODE = "smoke" for fast local CPU/MPS verification
run_pipeline(mode=MODE, stage="model2")"""),
        ("md", "## Inspect Model 2 Metrics, Loss Curves, and Confusion Matrices"),
        ("code", """ledger = load_json(PROJECT_ROOT / "outputs/metrics/results.json")
m2_keys = [k for k in ledger.get("models", {}) if k.startswith("model2_")]
rows = [{
    "model": k,
    "backbone": ledger["models"][k].get("backbone"),
    "lid_macro_f1": ledger["models"][k].get("lid_macro_f1"),
    "sent_macro_f1": ledger["models"][k].get("sentiment_macro_f1"),
    "params_M": ledger["models"][k].get("params_millions"),
    "train_sec": ledger["models"][k].get("train_time_sec"),
    "peak_vram_gb": ledger["models"][k].get("peak_vram_gb"),
} for k in m2_keys]
display(pd.DataFrame(rows))

for fig_name in [
    "loss_model2_marbert_lid.png",
    "loss_model2_marbert_lid_char_cnn.png",
    "loss_model2_marbert_sent.png",
    "loss_model2_xlmr_lid.png",
    "loss_model2_xlmr_sent.png",
    "cm_model2_marbert_lid.png",
    "cm_model2_marbert_sent.png",
]:
    fp = PROJECT_ROOT / "outputs/figures" / fig_name
    if fp.exists():
        display(Image(filename=str(fp)))"""),
    ])
    nbf.write(nb03, NB_DIR / "03_model2_pretrained_separate.ipynb")

    # ------------------------------------------------------------------
    # Notebook 04: Model 3 — Joint Multitask & Both Required Ablations
    # ------------------------------------------------------------------
    nb04 = _make_nb([
        ("md", """# Notebook 04 — Model 3 (Joint Multitask) & Required Ablations (1 & 2)
1. Trains **Model 3 (`JointMultitaskAnalyzer`)**: one shared pretrained encoder with simultaneous Token-LID and Sentence-Sentiment heads trained via balanced interleaved mini-batches.
2. Compares Model 3 directly against Model 2's separately fine-tuned models.
3. Executes **Ablation 1 (With vs. Without Franco/Transliteration Normalization)** and consolidates **Ablation 2 (With vs. Without Character-Level Features)**."""),
        ("code", """import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_pipeline import run_pipeline
from src.utils.io import load_json

MODE = "full"  # Set MODE = "smoke" for fast local CPU/MPS verification
run_pipeline(mode=MODE, stage="model3")
run_pipeline(mode=MODE, stage="ablations")"""),
        ("md", "## Head-to-Head Comparison (Model 3 vs. Model 2) & Ablation Results"),
        ("code", """ledger = load_json(PROJECT_ROOT / "outputs/metrics/results.json")

print("=== Model 2 vs. Model 3 Comparison ===")
cmp_keys = [k for k in ledger.get("models", {}) if k.startswith("model2_") or k.startswith("model3_")]
display(pd.DataFrame([{
    "model": k,
    "backbone": ledger["models"][k].get("backbone"),
    "lid_macro_f1": ledger["models"][k].get("lid_macro_f1"),
    "sentiment_macro_f1": ledger["models"][k].get("sentiment_macro_f1"),
    "params_M": ledger["models"][k].get("params_millions"),
    "train_sec": ledger["models"][k].get("train_time_sec"),
} for k in cmp_keys]))

print("\\n=== Ablation 1: With vs. Without Franco Normalization ===")
display(pd.DataFrame.from_dict(ledger.get("ablation_normalization", {}), orient="index"))

print("\\n=== Ablation 2: With vs. Without Character-Level Features ===")
display(pd.DataFrame.from_dict(ledger.get("ablation_char_features", {}), orient="index"))

for fig_name in [
    "loss_model3_multitask_marbert.png",
    "loss_model3_multitask_xlmr.png",
    "cm_model3_lid.png",
    "cm_model3_sent.png",
]:
    fp = PROJECT_ROOT / "outputs/figures" / fig_name
    if fp.exists():
        display(Image(filename=str(fp)))"""),
    ])
    nbf.write(nb04, NB_DIR / "04_model3_multitask_and_ablations.ipynb")

    # ------------------------------------------------------------------
    # Notebook 05: Unified Evaluation, Error Analysis, Bonuses & Report Sync
    # ------------------------------------------------------------------
    nb05 = _make_nb([
        ("md", """# Notebook 05 — Evaluation, Error Analysis, Research Bonuses (5.2 & 5.3) & Report Sync
Covers:
1. Mandatory Error Analysis sliced by **(a) Switch Point**, **(b) Script**, and **(c) Dialect**, plus qualitative correct & incorrect predictions.
2. **Bonus 5.3a — Zero-Shot Transfer:** Arabic–English LID models evaluated zero-shot on unseen **LinCE Hindi–English (`lid_hineng`)**.
3. **Bonus 5.3b — Robustness Study:** Controlled Arabic→English word-swapping ratios `0.0 → 1.0` degradation curves.
4. **Bonus 5.3c — 5-Annotator Team Dataset IAA:** Fleiss' $\\kappa$, Mean Pairwise Cohen's $\\kappa$, & Krippendorff's $\\alpha$ across all 5 teammates (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) using our real imported dataset in `data/self_annotated/`.
5. **Bonus 5.2 — Documentation RAG Chatbot Demo** with visible retrieved chunks.
6. Automatic synchronization of `docs/report.md` directly from `outputs/metrics/results.json`."""),
        ("code", """import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_pipeline import run_pipeline
from src.utils.io import load_json
from src.evaluation.iaa import compute_iaa_report
from src.evaluation.report_sync import build_summary_tables, sync_report
from src.rag.pipeline import DocumentationRAGPipeline

# Compute 5-annotator IAA directly on our real team dataset in data/self_annotated/
iaa_live = compute_iaa_report(self_annotated_dir=PROJECT_ROOT / "data/self_annotated")
print(
    f"5-Annotator IAA ({iaa_live['num_annotators']} teammates, {iaa_live['num_shared_sentences']} overlap posts): "
    f"LID Fleiss' kappa = {iaa_live['lid_iaa']['fleiss_kappa']:.4f} | "
    f"Sentiment Fleiss' kappa = {iaa_live['sentiment_iaa']['fleiss_kappa']:.4f}"
)

# Re-run bonuses stage only if checkpoints are present locally; otherwise inspect live results.json
if (PROJECT_ROOT / "checkpoints" / "model2_marbert_lid.pt").exists():
    MODE = "full"
    run_pipeline(mode=MODE, stage="bonuses")
sync_report(PROJECT_ROOT / "outputs/metrics/results.json", PROJECT_ROOT / "docs/report.md")"""),
        ("md", "## 1. Synchronized Quantitative Tables (100% Exact Code Match)"),
        ("code", """ledger = load_json(PROJECT_ROOT / "outputs/metrics/results.json")
tables = build_summary_tables(ledger)
for title, md in tables.items():
    display(Markdown(f"### {title}\\n{md}"))"""),
        ("md", "## 2. Qualitative Correct & Incorrect Predictions (Error Analysis)"),
        ("code", """ea = ledger.get("error_analysis", {})
print("=== LID Qualitative Incorrect Examples ===")
display(pd.DataFrame(ea.get("best_lid", {}).get("qualitative_incorrect", [])))
print("\\n=== Sentiment Qualitative Incorrect Examples ===")
display(pd.DataFrame(ea.get("best_sentiment", {}).get("qualitative_incorrect", [])))

rob_fig = PROJECT_ROOT / "outputs/figures/robustness_degradation.png"
if rob_fig.exists():
    display(Image(filename=str(rob_fig)))"""),
        ("md", "## 3. Bonus 5.2 — Documentation RAG Chatbot Demonstration (Visible Retrieved Chunks)"),
        ("code", """rag = DocumentationRAGPipeline(PROJECT_ROOT, use_dense=False)
for q in [
    "How is Model 1 implemented from scratch without nn.Transformer?",
    "What preprocessing safeguards preserve Franco digits 2, 3, 5, and 7?",
    "What are the live evaluation metrics and IAA scores?",
]:
    res = rag.answer(q, top_k=3)
    print("=" * 80)
    print("Q:", q)
    print(res["answer"])
    print("Retrieved Chunks:")
    for i, ch in enumerate(res["retrieved_chunks"], 1):
        print(f"  [{i}] {ch['source_file']} § {ch['section_title']} (score={ch['hybrid_score']})")"""),
    ])
    nbf.write(nb05, NB_DIR / "05_evaluation_and_bonuses.ipynb")

    # ------------------------------------------------------------------
    # Notebook 06: Disconnect-Proof Colab A100 / L4 / T4 GPU Launcher with Per-Stage Drive Sync
    # ------------------------------------------------------------------
    nb06 = _make_nb([
        ("md", """# Disconnect-Proof Colab GPU Full Training Launcher (Per-Stage Drive Sync)
Run this notebook on **Google Colab A100 (40GB / 80GB)**, **L4 (24GB)**, or **T4 / Kaggle P100 (16GB)** to train the complete project:
- **Model 1** (From-Scratch Transformer Encoder–Decoder Normalizer + Encoder LID + Char-CNN/BiLSTM + Sentiment)
- **Model 2** (`UBC-NLP/MARBERTv2` **AND** `FacebookAI/xlm-roberta-large` separate models)
- **Model 3** (Joint Multitask `MARBERTv2` & `xlm-roberta-large`)
- **Ablations 1 & 2** + **Bonuses 5.3a (Zero-Shot), 5.3b (Robustness), 5.3c (5-Annotator Fleiss' $\\kappa$ IAA on our real team dataset in `data/self_annotated/`)** + **Auto-Synced Report**

### Built-In Safety & Speed Features
1. **Hardware-Aware Precision (`MODE = "a100"` vs. `"full"`):** Automatically selects native `torch.bfloat16` on A100 GPUs (30GB+ VRAM) and `fp16` with gradient checkpointing on L4/T4/P100 GPUs.
2. **Per-Stage Google Drive Sync & Auto-Resume:** After **every single stage** (`eda`, `model1`, `model2`, `model3`, `ablations`, `bonuses`, `report`), `checkpoints/`, `outputs/`, and `docs/report.md` are synced immediately to Google Drive (`MyDrive/NLP_CodeSwitching_Artifacts`).
3. **Real 5-Teammate Dataset Pre-Loaded:** Uses the imported 200-utterance, 5-annotator (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) dataset directly from `data/self_annotated/` by default."""),
        ("code", """# 1. Verify GPU Hardware & Auto-Select Optimal Profile ("a100" bf16 vs "full" fp16)
!nvidia-smi
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | VRAM: {vram_gb} GB | Native BF16: {bf16_ok}")
    MODE = "a100" if (bf16_ok and vram_gb >= 30.0) else "full"
else:
    MODE = "smoke"

print(f"\\n>>> Selected Training Profile: MODE = '{MODE}'")"""),
        ("code", """# 2. Mount Google Drive, Set Up Fast Local Working Copy & Per-Stage Sync Helpers
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in globals() else False
REPO_URL = "https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer.git"

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

    DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/NLP_CodeSwitching_Artifacts")
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/NLP project")
    LOCAL_PROJECT_DIR = Path("/content/arabic-english-codeswitching-analyzer")

    if LOCAL_PROJECT_DIR.exists():
        PROJECT_DIR = LOCAL_PROJECT_DIR
    elif Path("/content/NLP_project").exists():
        PROJECT_DIR = Path("/content/NLP_project")
    elif DRIVE_PROJECT_DIR.exists():
        print(f"Copying project code from {DRIVE_PROJECT_DIR} to fast local SSD {LOCAL_PROJECT_DIR}...")
        shutil.copytree(
            DRIVE_PROJECT_DIR,
            LOCAL_PROJECT_DIR,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
        )
        PROJECT_DIR = LOCAL_PROJECT_DIR
    else:
        print(f"Cloning repository from {REPO_URL}...")
        subprocess.run(["git", "clone", REPO_URL, str(LOCAL_PROJECT_DIR)], check=True)
        PROJECT_DIR = LOCAL_PROJECT_DIR
else:
    PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DRIVE_BACKUP_DIR = PROJECT_DIR / "drive_backup_local"
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)

os.chdir(PROJECT_DIR)
MANIFEST_PATH = DRIVE_BACKUP_DIR / f"completed_stages_{MODE}.json"
SKIP_COMPLETED_STAGES = True  # Set False to force re-running stages already synced to Drive


def _sync_dir(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(["rsync", "-ah", "--inplace", f"{src}/", f"{dst}/"], check=True)
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)


def restore_from_drive() -> list[str]:
    \"\"\"Restore any previously synced checkpoints/ and outputs/ from Google Drive after a disconnect.\"\"\"
    for folder in ("checkpoints", "outputs"):
        src = DRIVE_BACKUP_DIR / folder
        if src.exists():
            print(f"[Drive Restore] Restoring {folder}/ from {src}...")
            _sync_dir(src, PROJECT_DIR / folder)
    if (DRIVE_BACKUP_DIR / "report.md").exists():
        shutil.copy2(DRIVE_BACKUP_DIR / "report.md", PROJECT_DIR / "docs" / "report.md")
    if MANIFEST_PATH.exists():
        completed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("completed", [])
        print(f"[Drive Restore] Previously completed stages for mode='{MODE}': {completed}")
        return completed
    return []


def sync_to_drive(stage_name: str) -> None:
    \"\"\"Immediately persist checkpoints/, outputs/, and docs/report.md to Google Drive after a stage.\"\"\"
    print(f"\\n[Drive Sync] Syncing checkpoints/, outputs/, and docs/report.md after stage '{stage_name}'...")
    _sync_dir(PROJECT_DIR / "checkpoints", DRIVE_BACKUP_DIR / "checkpoints")
    _sync_dir(PROJECT_DIR / "outputs", DRIVE_BACKUP_DIR / "outputs")
    report_src = PROJECT_DIR / "docs" / "report.md"
    if report_src.exists():
        shutil.copy2(report_src, DRIVE_BACKUP_DIR / "report.md")

    completed = []
    if MANIFEST_PATH.exists():
        completed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("completed", [])
    if stage_name not in completed:
        completed.append(stage_name)
    MANIFEST_PATH.write_text(
        json.dumps({"mode": MODE, "completed": completed, "updated_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8",
    )
    print(f"[Drive Sync] Stage '{stage_name}' safely persisted to {DRIVE_BACKUP_DIR}!")


def run_stage_and_sync(stage_name: str) -> None:
    \"\"\"Run one pipeline stage and immediately back up all artifacts to Google Drive.\"\"\"
    completed = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("completed", []) if MANIFEST_PATH.exists() else []
    if SKIP_COMPLETED_STAGES and stage_name in completed:
        print(f"[Skip] Stage '{stage_name}' already completed & synced on Drive (set SKIP_COMPLETED_STAGES=False to rerun).")
        return
    print(f"\\n{'=' * 72}\\n>>> RUNNING STAGE: {stage_name} (mode={MODE})\\n{'=' * 72}")
    cmd = ["python3", "scripts/run_pipeline.py", "--mode", MODE, "--stage", stage_name]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    subprocess.run(cmd, check=True, env=env)
    sync_to_drive(stage_name)


print("Working directory :", Path.cwd())
print("Drive backup dir  :", DRIVE_BACKUP_DIR)
ALREADY_DONE = restore_from_drive()"""),
        ("code", """# 3. Install Dependencies, Verify Team Self-Annotated Dataset & Run Unit Tests
!pip install -q -r requirements.txt
from pathlib import Path
ann_files = sorted((Path("data/self_annotated")).glob("annotator_*.jsonl"))
print(f"Team annotation passes ready ({len(ann_files)}): {[p.name for p in ann_files]}")
!pytest -q"""),
        ("md", "## 4. Run Pipeline Stage-by-Stage with Automatic Google Drive Checkpointing\nEvery cell below syncs `checkpoints/`, `outputs/`, and `docs/report.md` to Google Drive as soon as it finishes."),
        ("code", """# Stage 1/7: EDA + Tokenizer Fertility Analysis (MARBERTv2 vs XLM-RoBERTa-large)
run_stage_and_sync("eda")"""),
        ("code", """# Stage 2/7: Model 1 — From-Scratch Transformer (Seq2Seq Norm + Encoder LID + Char-CNN/BiLSTM + Sentiment)
run_stage_and_sync("model1")"""),
        ("code", """# Stage 3/7: Model 2 — Fine-Tuned UBC-NLP/MARBERTv2 & FacebookAI/xlm-roberta-large (Separate LID & Sentiment)
run_stage_and_sync("model2")"""),
        ("code", """# Stage 4/7: Model 3 — Joint Multitask (Shared MARBERTv2 & Shared XLM-RoBERTa-large)
run_stage_and_sync("model3")"""),
        ("code", """# Stage 5/7: Ablation 1 (With vs. Without Franco Normalization) & Ablation 2 Consolidation
run_stage_and_sync("ablations")"""),
        ("code", """# Stage 6/7: Research Bonuses (5.3a Zero-Shot Hin-Eng, 5.3b Robustness Curve, 5.3c 5-Annotator Fleiss' Kappa IAA)
run_stage_and_sync("bonuses")"""),
        ("code", """# Stage 7/7: Auto-Sync docs/report.md Directly From outputs/metrics/results.json
run_stage_and_sync("report")"""),
        ("code", """# 5. Package Final Zip Straight Into Google Drive for 1-Click Download
zip_dest = DRIVE_BACKUP_DIR / f"trained_artifacts_{MODE}.zip"
!zip -r -q "{zip_dest}" checkpoints/ outputs/ docs/report.md data/self_annotated/
print(f"All done! Final archive saved directly to Google Drive: {zip_dest}")"""),
    ])
    nbf.write(nb06, NB_DIR / "colab_full_training_launcher.ipynb")

    print(f"Generated 6 notebooks in {NB_DIR}")


if __name__ == "__main__":
    build_all_notebooks()
