"""Knowledge base loader and heading-aware semantic chunker for Bonus 5.2 RAG Chatbot.

Indexes:
  - All project documentation (`docs/*.md`, `README.md`, `data/self_annotated/DATASET_CARD.md`)
  - Live quantitative results summary synthesized directly from `outputs/metrics/results.json`
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.utils.io import load_json


@dataclass
class DocChunk:
    chunk_id: str
    source_file: str
    section_title: str
    content: str


def _split_markdown_by_headings(text: str, source_file: str, max_chars: int = 850, overlap_chars: int = 120) -> List[DocChunk]:
    """Split a Markdown file by headings, further windowing long sections with overlap."""
    lines = text.splitlines()
    sections: List[tuple[str, List[str]]] = []
    cur_title = "Overview"
    cur_lines: List[str] = []

    for line in lines:
        m = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if m:
            if cur_lines:
                sections.append((cur_title, cur_lines))
            cur_title = m.group(2).strip()
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_title, cur_lines))

    chunks: List[DocChunk] = []
    idx = 0
    for title, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if len(body) < 35:
            continue
        if len(body) <= max_chars:
            chunks.append(DocChunk(f"{source_file}#{idx}", source_file, title, body))
            idx += 1
        else:
            start = 0
            while start < len(body):
                end = min(len(body), start + max_chars)
                # Snap to paragraph or sentence boundary when possible
                if end < len(body):
                    snap = body.rfind("\n", start + max_chars // 2, end)
                    if snap != -1:
                        end = snap
                piece = body[start:end].strip()
                if len(piece) >= 35:
                    chunks.append(DocChunk(f"{source_file}#{idx}", source_file, title, piece))
                    idx += 1
                if end >= len(body):
                    break
                start = max(start + 1, end - overlap_chars)
    return chunks


def _build_metrics_chunks(metrics_path: Path) -> List[DocChunk]:
    """Convert live `outputs/metrics/results.json` into concise searchable prose chunks."""
    if not metrics_path.exists():
        return []
    ledger = load_json(metrics_path)
    chunks: List[DocChunk] = []
    meta = ledger.get("metadata", {})
    mode = meta.get("run_mode", "unknown")

    models = ledger.get("models", {})
    if models:
        lines = [f"Live Model Evaluation Results (run_mode={mode}, updated={meta.get('last_updated_utc', 'N/A')}):"]
        for k, v in models.items():
            parts = [f"- {k} ({v.get('backbone', 'N/A')}):"]
            if v.get("lid_macro_f1") is not None:
                parts.append(f"LID Macro-F1={v['lid_macro_f1']:.4f}, LID Weighted-F1={v.get('lid_weighted_f1', 0):.4f}")
            if v.get("sentiment_macro_f1") is not None:
                parts.append(f"Sentiment Macro-F1={v['sentiment_macro_f1']:.4f}, Accuracy={v.get('sentiment_accuracy', 0):.4f}")
            if v.get("norm_cer") is not None:
                parts.append(f"Normalization CER={v['norm_cer']:.4f}, Exact Match={v.get('norm_exact_match', 0):.4f}")
            if v.get("params_millions") is not None:
                parts.append(f"Params={v['params_millions']}M, TrainTime={v.get('train_time_sec', 'N/A')}s")
            lines.append(" ".join(parts))
        chunks.append(DocChunk("results.json#models", "outputs/metrics/results.json", "Live Model Metrics", "\n".join(lines)))

    ab1 = ledger.get("ablation_normalization", {})
    ab2 = ledger.get("ablation_char_features", {})
    if ab1 or ab2:
        lines = [f"Live Ablation Results (run_mode={mode}):"]
        for name, d in ab1.items():
            lines.append(
                f"- Ablation 1 (Franco Norm) {name}: raw Macro-F1={d.get('raw_macro_f1')}, normalized Macro-F1={d.get('norm_macro_f1')}, raw Franco acc={d.get('raw_franco_acc')}, norm Franco acc={d.get('norm_franco_acc')}."
            )
        for name, d in ab2.items():
            lines.append(
                f"- Ablation 2 (Char Features) {name}: without char={d.get('without_char_macro_f1')}, with Char-CNN={d.get('with_char_cnn_macro_f1')}, with Char-BiLSTM={d.get('with_char_bilstm_macro_f1')}."
            )
        chunks.append(DocChunk("results.json#ablations", "outputs/metrics/results.json", "Live Ablation Metrics", "\n".join(lines)))

    bonuses = ledger.get("bonuses", {})
    if bonuses:
        lines = [f"Live Research Bonus Results (run_mode={mode}):"]
        for mname, d in bonuses.get("zero_shot_hineng", {}).items():
            lines.append(
                f"- Bonus 5.3a Zero-Shot Transfer (AR-EN -> LinCE Hindi-English) {mname}: Macro-F1={d.get('metrics', {}).get('macro_f1')}, Hindi->Non-EN rate={d.get('hindi_slot_transfer', {}).get('mapped_to_non_en_slot_rate')}."
            )
        for mname, d in bonuses.get("robustness", {}).get("models", {}).items():
            lines.append(
                f"- Bonus 5.3b Robustness Study {mname}: Macro-F1 change from 0% to 100% swap ratio = {d.get('f1_drop_0_to_1')}."
            )
        iaa = bonuses.get("iaa", {})
        if iaa:
            n_ann = iaa.get("num_annotators", "N/A")
            n_shared = iaa.get("num_shared_sentences", "N/A")
            lines.append(
                f"- Bonus 5.3c Self-Annotated IAA ({n_ann} annotators, {n_shared} overlap sentences): "
                f"LID Fleiss' kappa={iaa.get('lid_iaa', {}).get('fleiss_kappa')}, "
                f"mean pairwise Cohen's kappa={iaa.get('lid_iaa', {}).get('cohen_kappa')}, "
                f"Krippendorff's alpha={iaa.get('lid_iaa', {}).get('krippendorff_alpha')}; "
                f"Sentiment Fleiss' kappa={iaa.get('sentiment_iaa', {}).get('fleiss_kappa')}, "
                f"mean pairwise Cohen's kappa={iaa.get('sentiment_iaa', {}).get('cohen_kappa')}, "
                f"Krippendorff's alpha={iaa.get('sentiment_iaa', {}).get('krippendorff_alpha')}."
            )
        chunks.append(DocChunk("results.json#bonuses", "outputs/metrics/results.json", "Live Bonus Experiments", "\n".join(lines)))

    return chunks


def load_knowledge_base(project_root: str | Path) -> List[DocChunk]:
    """Load all documentation markdown files and live metrics into structured chunks."""
    root = Path(project_root)
    candidate_files = [
        root / "README.md",
        root / "docs" / "architecture_guide.md",
        root / "docs" / "app_user_guide.md",
        root / "docs" / "dataset_and_preprocessing.md",
        root / "docs" / "annotation_guidelines.md",
        root / "data" / "self_annotated" / "DATASET_CARD.md",
        root / "docs" / "report.md",
    ]
    chunks: List[DocChunk] = []
    for path in candidate_files:
        if path.exists():
            rel = str(path.relative_to(root))
            chunks.extend(_split_markdown_by_headings(path.read_text(encoding="utf-8"), source_file=rel))

    chunks.extend(_build_metrics_chunks(root / "outputs" / "metrics" / "results.json"))
    return chunks


def resolve_rag_embedder_device() -> str:
    """Return a safe device string for SentenceTransformer embeddings (`cuda` if available, else `cpu`).

    Explicitly avoids Apple Silicon MPS (`torch.backends.mps.is_available()`) when no CUDA GPU
    is present to prevent Metal `MPSNDArrayMatrixMultiplication` assertion failures in Streamlit.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def load_dense_embedder(model_name: str, device: str | None = None) -> Any:
    """Load a SentenceTransformer dense embedder safely in float32 (CUDA on GPU hosts, CPU on Apple Silicon)."""
    from sentence_transformers import SentenceTransformer

    target_device = device or resolve_rag_embedder_device()
    embedder = SentenceTransformer(model_name, device=target_device)
    if hasattr(embedder, "float"):
        embedder = embedder.float()
    if hasattr(embedder, "to"):
        embedder = embedder.to(target_device)
    if hasattr(embedder, "eval"):
        embedder.eval()
    return embedder
