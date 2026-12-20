"""Tests for Bonus 5.2 (RAG), Bonus 5.3a (Zero-Shot), Bonus 5.3b (Robustness), and Bonus 5.3c (IAA)."""

from __future__ import annotations

import random
from pathlib import Path

from src.evaluation.error_analysis import analyze_lid_errors, analyze_sentiment_errors
from src.evaluation.iaa import compute_iaa_report
from src.evaluation.robustness import run_robustness_study, synthesize_code_switched_text
from src.evaluation.zero_shot import evaluate_zero_shot_transfer
from src.rag.pipeline import DocumentationRAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_iaa_computation_on_self_annotated_files():
    report = compute_iaa_report(self_annotated_dir=PROJECT_ROOT / "data" / "self_annotated")
    assert report["num_annotators"] == 5
    assert set(report["annotator_names"]) == {"Omar", "Malak", "Yasser", "Sayed", "Ashraf"}
    assert report["num_shared_sentences"] == 40
    assert report["skipped_misaligned_lid_sentences"] == 0
    assert 0.80 <= report["lid_iaa"]["fleiss_kappa"] <= 1.0
    assert 0.60 <= report["sentiment_iaa"]["fleiss_kappa"] <= 1.0
    assert 0.60 <= report["sentiment_iaa"]["krippendorff_alpha"] <= 1.0


def test_robustness_synthetic_swapper():
    rng = random.Random(42)
    orig = "الفيلم ده جميل جدا والأكل ممتاز"
    p0, r0 = synthesize_code_switched_text(orig, 0.0, rng)
    p1, r1 = synthesize_code_switched_text(orig, 1.0, rng)
    assert p0 == orig and r0 == 0.0
    assert r1 > 0.3 and p1 != orig

    recs = [{"text": orig, "label_id": 2}, {"text": "الخدمة سيئة جدا", "label_id": 0}]
    res = run_robustness_study(recs, {"dummy": lambda txts: [2, 0]}, swap_ratios=(0.0, 0.5, 1.0))
    assert len(res["models"]["dummy"]["curve"]) == 3


def test_zero_shot_evaluator_and_error_analysis():
    hin = [
        {"tokens": ["Good", "vibe", "Bahi", "."], "label_ids": [1, 1, 0, 2], "raw_scripts": ["english", "english", "arabizi", "other_punct"], "switch_type": "intra_sentential"}
    ]
    zs = evaluate_zero_shot_transfer(hin, lambda recs: [[1, 1, 0, 2]], "dummy")
    assert zs["metrics"]["macro_f1"] == 1.0

    ea = analyze_lid_errors([{"tokens": ["el", "movie"], "gold_ids": [0, 1], "pred_ids": [0, 0], "raw_scripts": ["arabizi", "english"], "switch_type": "intra_sentential"}])
    assert "intra_sentential" in ea["by_switch_sentence"]
    assert "at_switch_point" in ea["by_switch_boundary"]
    assert "arabizi" in ea["by_script"]

    sea = analyze_sentiment_errors([{"text": "حلو", "dialect": "egypt", "gold_id": 2, "pred_id": 2, "confidence": 0.9}])
    assert "egypt" in sea["by_dialect"]


def test_rag_pipeline_retrieves_grounded_chunks():
    rag = DocumentationRAGPipeline(PROJECT_ROOT, use_dense=False)
    assert len(rag.chunks) > 10
    ans = rag.answer("How does Model 1 avoid nn.Transformer and implement attention from scratch?", top_k=3)
    assert len(ans["retrieved_chunks"]) == 3
    assert "Grounded Answer" in ans["answer"]
    assert any("architecture_guide" in ch["source_file"] or "report" in ch["source_file"] for ch in ans["retrieved_chunks"])


def test_report_sync_handles_latex_backslashes(tmp_path):
    from src.evaluation.report_sync import sync_report
    metrics = PROJECT_ROOT / "outputs" / "metrics" / "results.json"
    if metrics.exists():
        dst = tmp_path / "report_copy.md"
        dst.write_text((PROJECT_ROOT / "docs" / "report.md").read_text(encoding="utf-8"), encoding="utf-8")
        sync_report(metrics, dst)
        synced = dst.read_text(encoding="utf-8")
        assert "Cohen's $\\kappa$" in synced
        assert "Fleiss' $\\kappa$" in synced
        assert "outputs/metrics/results.json" in synced


def test_five_annotator_fleiss_kappa_and_google_sheet_importer(tmp_path):
    import pandas as pd
    from src.evaluation.iaa import fleiss_kappa, krippendorff_alpha_nominal_multi
    from scripts.import_google_sheet_annotations import import_google_sheet_csv

    # 1. Mathematical sanity check for Fleiss' kappa on 5 annotators
    perfect = [["POS"] * 5, ["NEG"] * 5, ["NEU"] * 5]
    assert abs(fleiss_kappa(perfect, ["NEG", "NEU", "POS"]) - 1.0) < 1e-6
    assert abs(krippendorff_alpha_nominal_multi(perfect) - 1.0) < 1e-6

    # 2. Wide 5-annotator Google Sheet CSV import + automatic 5-annotator IAA
    wide_rows = [
        {
            "id": "g_001", "text": "el movie كانت gamda gedan", "normalized_text": "ال movie كانت جامدة جدا", "dialect": "egypt",
            "ann1_lid": "AR EN AR AR AR", "ann1_sentiment": "POS",
            "ann2_lid": "AR EN AR AR AR", "ann2_sentiment": "Positive",
            "ann3_lid": "Franco English Arabic Arabizi Arabizi", "ann3_sentiment": "POS",
            "ann4_lid": "AR EN AR AR AR", "ann4_sentiment": "POS",
            "ann5_lid": "OTHER EN AR AR AR", "ann5_sentiment": "POS",
        },
        {
            "id": "g_002", "text": "el delivery متأخر جدا", "normalized_text": "ال delivery متأخر جدا", "dialect": "egypt",
            "ann1_lid": "AR EN AR AR", "ann1_sentiment": "NEG",
            "ann2_lid": "AR EN AR AR", "ann2_sentiment": "Negative",
            "ann3_lid": "AR EN AR AR", "ann3_sentiment": "NEG",
            "ann4_lid": "AR EN AR AR", "ann4_sentiment": "NEU",
            "ann5_lid": "AR EN AR AR", "ann5_sentiment": "NEG",
        },
        {
            "id": "g_003", "text": "3ayez meeting bokra ?", "normalized_text": "عايز meeting بكرة ?", "dialect": "egypt",
            "ann1_lid": "AR EN AR OTHER", "ann1_sentiment": "NEU",
            "ann2_lid": "AR EN AR OTHER", "ann2_sentiment": "Neutral",
            "ann3_lid": "AR EN AR OTHER", "ann3_sentiment": "NEU",
            "ann4_lid": "AR EN AR OTHER", "ann4_sentiment": "NEU",
            "ann5_lid": "AR EN AR OTHER", "ann5_sentiment": "NEU",
        },
    ]
    wide_csv = tmp_path / "team_wide.csv"
    pd.DataFrame(wide_rows).to_csv(wide_csv, index=False)

    out_wide = tmp_path / "wide_out"
    res = import_google_sheet_csv(wide_csv, out_dir=out_wide, replace_existing=True)
    assert res["detected_format"] == "wide"
    assert len(res["annotators_imported"]) == 5
    assert res["warnings_count"] == 0
    iaa = res["iaa_report"]
    assert iaa["num_annotators"] == 5
    assert len(iaa["lid_iaa"]["pairwise_cohen_kappa"]) == 10  # C(5, 2) = 10 pairs
    assert iaa["lid_iaa"]["fleiss_kappa"] > 0.85
    assert iaa["sentiment_iaa"]["fleiss_kappa"] > 0.70

    # 3. Long / stacked 5-annotator Google Sheet CSV import with inline token/LABEL syntax
    long_rows = []
    for k in range(1, 6):
        long_rows.append({
            "id": "l_001", "annotator": f"member_{k}", "text": "el movie كانت gamda",
            "lid_labels": "el/AR movie/EN كانت/AR gamda/AR", "sentiment": "POS",
        })
        long_rows.append({
            "id": "l_002", "annotator": f"member_{k}", "text": "bad service جدا",
            "lid_labels": "bad/EN service/EN جدا/AR", "sentiment": "NEG" if k <= 4 else "NEU",
        })
    long_csv = tmp_path / "team_long.csv"
    pd.DataFrame(long_rows).to_csv(long_csv, index=False)
    res_long = import_google_sheet_csv(long_csv, out_dir=tmp_path / "long_out", replace_existing=True)
    assert res_long["detected_format"] == "long"
    assert res_long["iaa_report"]["num_annotators"] == 5
    assert res_long["iaa_report"]["lid_iaa"]["fleiss_kappa"] == 1.0


def test_multitab_xlsx_shorthand_and_non_destructive_merge(tmp_path):
    import json
    import pandas as pd
    from scripts.import_google_sheet_annotations import import_google_sheet_csv, merge_iaa_into_results

    xlsx_path = tmp_path / "team_multi.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame([{"Rule": "Ignore this helper tab"}]).to_excel(writer, sheet_name="Instructions", index=False)
        for name, lid_str, sent_str in [
            ("Omar", "AR EN AR", "POS"),
            ("Malak", "a e a", "p"),
            ("Yasser", "A E A", "Positive"),
            ("Sayed", "ar en ar", "POS"),
            ("Ashraf", "a e o", "NEU"),
        ]:
            pd.DataFrame([
                {"id": "EG_001", "source": "reddit:r/Egypt", "text": "el movie جامدة", "lid": lid_str, "sentiment": sent_str}
            ]).to_excel(writer, sheet_name=name, index=False)

    res = import_google_sheet_csv(xlsx_path, out_dir=tmp_path / "xlsx_out", replace_existing=True)
    assert res["detected_format"] == "multi_tab_xlsx"
    assert res["annotators_imported"] == ["Omar", "Malak", "Yasser", "Sayed", "Ashraf"]
    assert res["warnings_count"] == 0
    assert res["total_gold_sentences"] == 1

    # Verify non-destructive merge preserves pre-existing full-GPU model & bonus keys
    ledger_path = tmp_path / "results.json"
    ledger_path.write_text(json.dumps({
        "metadata": {"run_mode": "full"},
        "models": {"model3_multitask_xlmr": {"lid_macro_f1": 0.9384}},
        "bonuses": {"zero_shot_hineng": {"Model 2": {"macro_f1": 0.8115}}},
    }), encoding="utf-8")
    merge_iaa_into_results(ledger_path, res["iaa_report"], res["total_gold_sentences"], res["total_gold_tokens"])
    merged = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert merged["metadata"]["run_mode"] == "full"
    assert merged["models"]["model3_multitask_xlmr"]["lid_macro_f1"] == 0.9384
    assert "zero_shot_hineng" in merged["bonuses"]
    assert merged["bonuses"]["iaa"]["num_annotators"] == 5


def test_notebooks_use_absolute_imports_and_no_placeholders():
    import json

    gen_src = (PROJECT_ROOT / "scripts" / "generate_notebooks.py").read_text(encoding="utf-8")
    assert "from ..src" not in gen_src
    assert "(Optional) Import Your Team's 5-Annotator Google Sheet" not in gen_src

    nb_files = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) == 6
    for nb_path in nb_files:
        raw = nb_path.read_text(encoding="utf-8")
        assert "from ..src" not in raw, f"Relative import found in {nb_path.name}"
        assert "(Optional) Import Your Team's 5-Annotator Google Sheet" not in raw
        nb = json.loads(raw)
        assert len(nb.get("cells", [])) > 0
        if nb_path.name[:3] in ("01_", "02_", "03_", "04_", "05_"):
            assert "arabic-english-codeswitching-analyzer.git" in raw
            assert "NLP_CodeSwitching_Artifacts/checkpoints" in raw
            assert (
                "RUN_TRAINING = False" in raw
                or "RECOMPUTE_EDA = False" in raw
                or "RUN_BONUSES = False" in raw
            )


def test_presentation_and_report_pdf_deliverables():
    from pptx import Presentation

    paper_pdf = PROJECT_ROOT / "docs" / "paper.pdf"
    report_pdf = PROJECT_ROOT / "docs" / "report.pdf"
    pptx_path = PROJECT_ROOT / "docs" / "presentation.pptx"
    assert paper_pdf.exists() and paper_pdf.stat().st_size > 100_000
    assert report_pdf.exists() and report_pdf.stat().st_size > 100_000
    assert paper_pdf.read_bytes() != report_pdf.read_bytes(), "IEEE paper PDF and Technical Report PDF must be distinct!"
    assert pptx_path.exists() and pptx_path.stat().st_size > 100_000

    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 11
    for idx, slide in enumerate(prs.slides, 1):
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes) > 30, f"Slide {idx} is missing speaker notes"



def test_inference_and_rag_avoid_mps_on_apple_silicon(monkeypatch):
    import sys
    import types
    import torch
    from src.app.inference import CheckpointInferenceEngine, resolve_inference_device
    from src.rag.knowledge_base import load_dense_embedder, resolve_rag_embedder_device

    # Simulate Apple Silicon Mac: MPS available, CUDA unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_inference_device() == torch.device("cpu")
    assert resolve_rag_embedder_device() == "cpu"

    engine = CheckpointInferenceEngine(PROJECT_ROOT)
    assert engine.device == torch.device("cpu")

    # Verify fp16 checkpoint models are explicitly cast to float32 on CPU in eval mode
    half_layer = torch.nn.Linear(4, 3).half()
    prepared = engine._prepare_model_for_inference(half_layer)
    assert prepared.weight.dtype == torch.float32
    assert prepared.weight.device == torch.device("cpu")
    assert not prepared.training

    # Verify load_dense_embedder routes SentenceTransformer to CPU float32 when MPS is active
    captured = {}

    class _DummyST:
        def __init__(self, model_name, device=None):
            captured["model_name"] = model_name
            captured["device"] = device
            self.dtype = "fp16"
            self.is_eval = False

        def float(self):
            self.dtype = "fp32"
            return self

        def to(self, dev):
            captured["to_device"] = dev
            return self

        def eval(self):
            self.is_eval = True
            return self

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _DummyST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    emb = load_dense_embedder("dummy-model")
    assert captured["device"] == "cpu"
    assert captured["to_device"] == "cpu"
    assert emb.dtype == "fp32"
    assert emb.is_eval is True

    # Simulate CUDA GPU host (Colab / Linux): must preserve CUDA acceleration
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_inference_device() == torch.device("cuda")
    assert resolve_rag_embedder_device() == "cuda"
