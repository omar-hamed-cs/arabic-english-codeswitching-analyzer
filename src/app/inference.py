"""Live Checkpoint Inference Engine for the Interactive Streamlit App (ZERO hardcoded outputs).

Discovers and loads real saved PyTorch checkpoints from `checkpoints/` across all 3 modeling families:
  - Model 1: From-Scratch Transformer (Seq2Seq Normalizer + Encoder LID + Encoder Sentiment)
  - Model 2 (MARBERTv2): Fine-tuned `UBC-NLP/MARBERTv2` separate LID & Sentiment models
  - Model 2 (XLM-RoBERTa-large): Fine-tuned `FacebookAI/xlm-roberta-large` separate models (once trained on GPU)
  - Model 3 (Joint Multitask MARBERTv2 / XLM-R): Single shared encoder predicting LID + Sentiment in 1 pass
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.data.loaders import LID_ID2LABEL, SENT_ID2LABEL
from src.data.normalizer import FrancoDialectNormalizer
from src.data.preprocessing import clean_social_text, detect_token_script, tokenize_social_text
from src.data.tokenizers import encode_word_chars
from src.training.trainer_multitask import load_multitask_model
from src.training.trainer_pretrained import load_pretrained_lid, load_pretrained_sentiment
from src.training.trainer_scratch import (
    load_scratch_lid,
    load_scratch_normalizer,
    load_scratch_sentiment,
    predict_scratch_lid_tokens,
    predict_scratch_normalizer_single,
)


def resolve_inference_device() -> torch.device:
    """Select safe inference device: CUDA GPU when available, otherwise CPU float32.

    Explicitly avoids Apple Silicon MPS (`torch.backends.mps.is_available()`) during
    interactive/Streamlit inference to prevent Metal `MPSNDArrayMatrixMultiplication`
    assertion crashes, while keeping CUDA GPU acceleration intact on Colab/Linux.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CheckpointInferenceEngine:
    """Loads real trained checkpoints from disk and runs live end-to-end inference."""

    def __init__(self, project_root: str | Path, device: Optional[torch.device] = None) -> None:
        self.project_root = Path(project_root)
        self.ckpt_dir = self.project_root / "checkpoints"
        self.device = device if device is not None else resolve_inference_device()
        self._cache: Dict[str, Any] = {}
        self.normalizer = self._build_normalizer()

    def _prepare_model_for_inference(self, model: torch.nn.Module) -> torch.nn.Module:
        """Cast loaded checkpoints explicitly to float32 on `self.device` in eval mode."""
        model = model.float().to(self.device)
        model.eval()
        return model

    def _build_normalizer(self) -> FrancoDialectNormalizer:
        norm_ckpt = self.ckpt_dir / "model1_scratch_norm.pt"
        neural_fn = None
        if norm_ckpt.exists():
            m, sv, tv = load_scratch_normalizer(norm_ckpt, self.device)
            m = self._prepare_model_for_inference(m)
            self._cache["model1_norm"] = (m, sv, tv)
            neural_fn = lambda w: predict_scratch_normalizer_single(m, sv, tv, w, self.device, max_len=32)
        return FrancoDialectNormalizer(neural_transliterator=neural_fn, normalize_english_in_arabic=True)

    def available_models(self) -> Dict[str, Dict[str, Any]]:
        """Discover which model families have real trained checkpoints on disk."""
        catalog = {
            "Model 1 — From-Scratch PyTorch Transformer": {
                "key": "model1",
                "lid_ckpt": self.ckpt_dir / "model1_scratch_lid_char_cnn.pt"
                if (self.ckpt_dir / "model1_scratch_lid_char_cnn.pt").exists()
                else self.ckpt_dir / "model1_scratch_lid.pt",
                "sent_ckpt": self.ckpt_dir / "model1_scratch_sent.pt",
                "norm_ckpt": self.ckpt_dir / "model1_scratch_norm.pt",
            },
            "Model 2 — Fine-Tuned MARBERTv2 (Separate)": {
                "key": "model2_marbert",
                "lid_ckpt": self.ckpt_dir / "model2_marbert_lid.pt",
                "sent_ckpt": self.ckpt_dir / "model2_marbert_sent.pt",
            },
            "Model 2 — Fine-Tuned XLM-RoBERTa-large (Separate)": {
                "key": "model2_xlmr",
                "lid_ckpt": self.ckpt_dir / "model2_xlmr_lid.pt",
                "sent_ckpt": self.ckpt_dir / "model2_xlmr_sent.pt",
            },
            "Model 3 — Joint Multitask (MARBERTv2 Shared)": {
                "key": "model3_marbert",
                "mt_ckpt": self.ckpt_dir / "model3_multitask_marbert.pt",
            },
            "Model 3 — Joint Multitask (XLM-R-large Shared)": {
                "key": "model3_xlmr",
                "mt_ckpt": self.ckpt_dir / "model3_multitask_xlmr.pt",
            },
        }
        status: Dict[str, Dict[str, Any]] = {}
        for display_name, info in catalog.items():
            if "mt_ckpt" in info:
                ready = info["mt_ckpt"].exists()
            else:
                ready = info["lid_ckpt"].exists() and info["sent_ckpt"].exists()
            status[display_name] = {**info, "ready": ready}
        return status

    def _get_loaded(self, model_key: str, info: Dict[str, Any]) -> Any:
        if model_key in self._cache:
            return self._cache[model_key]
        # On memory-constrained non-CUDA hosts (e.g., 8GB Apple Silicon Mac), evict heavy models before loading another
        if self.device.type != "cuda" and model_key != "model1":
            heavy_keys = [k for k in list(self._cache.keys()) if k not in ("model1", "model1_norm")]
            if len(heavy_keys) >= 1:
                for hk in heavy_keys:
                    del self._cache[hk]
                import gc
                gc.collect()
                if self.device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
        if model_key == "model1":
            lid_m, wv, cv = load_scratch_lid(info["lid_ckpt"], self.device)
            sent_m, swv = load_scratch_sentiment(info["sent_ckpt"], self.device)
            lid_m = self._prepare_model_for_inference(lid_m)
            sent_m = self._prepare_model_for_inference(sent_m)
            loaded = {"lid": (lid_m, wv, cv), "sent": (sent_m, swv)}
        elif model_key in ("model2_marbert", "model2_xlmr"):
            lid_m, lid_tok, lid_cv = load_pretrained_lid(info["lid_ckpt"], self.device)
            sent_m, sent_tok, sent_cv = load_pretrained_sentiment(info["sent_ckpt"], self.device)
            lid_m = self._prepare_model_for_inference(lid_m)
            sent_m = self._prepare_model_for_inference(sent_m)
            loaded = {"lid": (lid_m, lid_tok, lid_cv), "sent": (sent_m, sent_tok, sent_cv)}
        elif model_key in ("model3_marbert", "model3_xlmr"):
            mt_m, mt_tok, mt_cv = load_multitask_model(info["mt_ckpt"], self.device)
            mt_m = self._prepare_model_for_inference(mt_m)
            loaded = {"mt": (mt_m, mt_tok, mt_cv)}
        else:
            raise ValueError(f"Unknown model_key={model_key}")
        self._cache[model_key] = loaded
        return loaded

    @torch.no_grad()
    def analyze(
        self,
        text: str,
        display_name: str,
        apply_franco_normalization: bool = False,
    ) -> Dict[str, Any]:
        """Run full LID + Normalization + Sentiment inference using a real saved checkpoint."""
        avail = self.available_models()
        if display_name not in avail or not avail[display_name]["ready"]:
            raise FileNotFoundError(f"Checkpoint for '{display_name}' is not present on disk.")

        info = avail[display_name]
        model_key = info["key"]
        loaded = self._get_loaded(model_key, info)

        t0 = time.perf_counter()
        cleaned = clean_social_text(text, replace_urls=True, replace_mentions=True, collapse_elongations=True)
        norm_trace = self.normalizer.normalize_text(cleaned)

        raw_tokens = norm_trace["original_tokens"]
        active_tokens = norm_trace["normalized_tokens"] if apply_franco_normalization else raw_tokens
        active_text = norm_trace["normalized_text"] if apply_franco_normalization else cleaned

        token_results: List[Dict[str, Any]] = []
        subword_splits: List[str] = []
        sent_probs: List[float] = [0.33, 0.34, 0.33]

        if model_key == "model1":
            lid_m, wv, cv = loaded["lid"]
            pred_ids, lid_probs = predict_scratch_lid_tokens(lid_m, wv, cv, active_tokens, self.device)
            subword_splits = [t if t.lower() in wv.stoi else f"{t} (<UNK>)" for t in active_tokens]
            for orig_t, act_t, pid, pr in zip(raw_tokens, active_tokens, pred_ids, lid_probs):
                token_results.append({
                    "token": orig_t,
                    "model_input_token": act_t,
                    "lid": LID_ID2LABEL[pid],
                    "confidence": round(float(max(pr)), 4),
                    "script": detect_token_script(orig_t),
                })

            sent_m, swv = loaded["sent"]
            s_ids = swv.encode_tokens(active_tokens or ["<UNK>"], max_len=int(sent_m.config["max_len"]) - 2)
            x = torch.tensor([s_ids], dtype=torch.long, device=self.device)
            s_logits = sent_m(x)["logits"][0].float()
            sent_probs = torch.softmax(s_logits, dim=-1).cpu().tolist()

        elif model_key in ("model2_marbert", "model2_xlmr"):
            lid_m, lid_tok, lid_cv = loaded["lid"]
            enc = lid_tok(active_tokens, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
            word_ids = enc.word_ids(batch_index=0)
            subword_splits = lid_tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())
            char_tensor = None
            if lid_m.use_char_features and lid_cv is not None:
                mat = encode_word_chars(active_tokens, lid_cv)
                pad_row = [lid_cv.pad_id] * 16
                sub_chars = [pad_row if (wid is None or wid >= len(mat)) else mat[wid] for wid in word_ids]
                char_tensor = torch.tensor([sub_chars], dtype=torch.long, device=self.device)

            lid_logits = lid_m(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                char_ids=char_tensor,
            )["logits"][0].float()
            lid_probs_all = torch.softmax(lid_logits, dim=-1).cpu().tolist()
            seen_w = set()
            for pos, wid in enumerate(word_ids):
                if wid is not None and wid not in seen_w and wid < len(raw_tokens):
                    seen_w.add(wid)
                    pr = lid_probs_all[pos]
                    pid = int(max(range(len(pr)), key=lambda idx: pr[idx]))
                    token_results.append({
                        "token": raw_tokens[wid],
                        "model_input_token": active_tokens[wid],
                        "lid": LID_ID2LABEL[pid],
                        "confidence": round(float(pr[pid]), 4),
                        "script": detect_token_script(raw_tokens[wid]),
                    })

            sent_m, sent_tok, sent_cv = loaded["sent"]
            s_enc = sent_tok(active_text, truncation=True, max_length=128, return_tensors="pt")
            s_logits = sent_m(
                input_ids=s_enc["input_ids"].to(self.device),
                attention_mask=s_enc["attention_mask"].to(self.device),
            )["logits"][0].float()
            sent_probs = torch.softmax(s_logits, dim=-1).cpu().tolist()

        elif model_key in ("model3_marbert", "model3_xlmr"):
            mt_m, mt_tok, mt_cv = loaded["mt"]
            # SINGLE-PASS simultaneous LID + Sentiment!
            enc = mt_tok(active_tokens, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
            word_ids = enc.word_ids(batch_index=0)
            subword_splits = mt_tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())
            out = mt_m(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                task="both",
            )
            lid_probs_all = torch.softmax(out["lid_logits"][0].float(), dim=-1).cpu().tolist()
            seen_w = set()
            for pos, wid in enumerate(word_ids):
                if wid is not None and wid not in seen_w and wid < len(raw_tokens):
                    seen_w.add(wid)
                    pr = lid_probs_all[pos]
                    pid = int(max(range(len(pr)), key=lambda idx: pr[idx]))
                    token_results.append({
                        "token": raw_tokens[wid],
                        "model_input_token": active_tokens[wid],
                        "lid": LID_ID2LABEL[pid],
                        "confidence": round(float(pr[pid]), 4),
                        "script": detect_token_script(raw_tokens[wid]),
                    })
            sent_probs = torch.softmax(out["sentiment_logits"][0].float(), dim=-1).cpu().tolist()

        sent_pred_id = int(max(range(len(sent_probs)), key=lambda i: sent_probs[i]))
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "model": display_name,
            "input_text": text,
            "normalized_text": norm_trace["normalized_text"],
            "normalization_changes": norm_trace["changes"],
            "normalization_applied_to_model": apply_franco_normalization,
            "tokens": token_results,
            "sentiment": SENT_ID2LABEL[sent_pred_id],
            "sentiment_confidence": round(float(sent_probs[sent_pred_id]), 4),
            "sentiment_probs": {SENT_ID2LABEL[i]: round(float(sent_probs[i]), 4) for i in range(len(sent_probs))},
            "subword_splits": subword_splits,
            "latency_ms": latency_ms,
        }
