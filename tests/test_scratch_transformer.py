"""Strict compliance & mathematical tests for Model 1 (From-Scratch PyTorch Transformer)."""

from __future__ import annotations

import ast
from pathlib import Path
import torch

from src.models.scratch_transformer import (
    ScratchEncoderLID,
    ScratchEncoderSentiment,
    ScratchSeq2SeqNormalizer,
    make_causal_mask,
    make_padding_mask,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_strict_no_prohibited_pytorch_transformer_modules():
    """AST audit guaranteeing ZERO usage of nn.Transformer* or nn.MultiheadAttention."""
    src_file = PROJECT_ROOT / "src" / "models" / "scratch_transformer.py"
    tree = ast.parse(src_file.read_text(encoding="utf-8"))

    forbidden = {
        "Transformer",
        "TransformerEncoder",
        "TransformerDecoder",
        "TransformerEncoderLayer",
        "TransformerDecoderLayer",
        "MultiheadAttention",
    }
    found_attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    found_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    violations = forbidden & (found_attrs | found_names)
    assert not violations, f"Prohibited PyTorch Transformer modules found: {violations}"


def test_padding_and_causal_masks():
    seq = torch.tensor([[5, 7, 2, 0, 0]])
    pm = make_padding_mask(seq, pad_idx=0)
    assert pm.shape == (1, 1, 1, 5)
    assert pm[0, 0, 0].tolist() == [True, True, True, False, False]

    cm = make_causal_mask(4, torch.device("cpu"))
    assert cm.shape == (1, 1, 4, 4)
    # Upper triangle must be strictly False (no peeking at future tokens)
    assert cm[0, 0, 0, 1].item() is False
    assert cm[0, 0, 1, 2].item() is False
    assert cm[0, 0, 2, 2].item() is True


def test_seq2seq_decoder_causality_no_future_leakage():
    """Changing a future target token must NEVER affect logits at earlier positions."""
    torch.manual_seed(0)
    model = ScratchSeq2SeqNormalizer(
        src_vocab_size=30, tgt_vocab_size=30, d_model=32, num_heads=4,
        num_encoder_layers=2, num_decoder_layers=2, d_ff=64, dropout=0.0,
    )
    model.eval()
    src = torch.tensor([[2, 5, 6, 7, 3]])
    tgt1 = torch.tensor([[2, 10, 11, 12, 13]])
    tgt2 = torch.tensor([[2, 10, 11, 25, 26]])  # differs only at positions 3, 4

    with torch.no_grad():
        logits1, _ = model(src, tgt1)
        logits2, _ = model(src, tgt2)

    # Positions 0, 1, 2 must be mathematically identical!
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5)


def test_scratch_seq2seq_forward_backward_and_greedy_decode():
    model = ScratchSeq2SeqNormalizer(
        src_vocab_size=25, tgt_vocab_size=25, d_model=32, num_heads=4,
        num_encoder_layers=2, num_decoder_layers=2, d_ff=64,
    )
    src = torch.tensor([[2, 5, 6, 3, 0], [2, 8, 9, 10, 3]])
    tgt_in = torch.tensor([[2, 4, 5, 6], [2, 7, 8, 0]])
    logits, cross_maps = model(src, tgt_in)
    assert logits.shape == (2, 4, 25)
    assert len(cross_maps) == 2
    loss = logits.sum()
    loss.backward()
    assert model.lm_head.weight.grad is not None

    gen = model.greedy_decode(src, bos_id=2, eos_id=3, max_len=10)
    assert gen.shape[0] == 2
    assert gen.shape[1] <= 10


def test_scratch_encoder_lid_with_and_without_char_features():
    for use_char, ctype in [(False, "cnn"), (True, "cnn"), (True, "bilstm")]:
        model = ScratchEncoderLID(
            vocab_size=50, num_labels=3, d_model=32, num_heads=4, num_layers=2, d_ff=64,
            use_char_features=use_char, char_vocab_size=40 if use_char else 0,
            char_dim=16, char_encoder_type=ctype,
        )
        x = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]])
        c = torch.randint(0, 40, (2, 4, 8)) if use_char else None
        y = torch.tensor([[0, 1, 2, -100], [1, 0, 2, 1]])
        out = model(input_ids=x, char_ids=c, labels=y)
        assert out["logits"].shape == (2, 4, 3)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()


def test_scratch_encoder_sentiment():
    model = ScratchEncoderSentiment(vocab_size=50, num_labels=3, d_model=32, num_heads=4, num_layers=2, d_ff=64)
    x = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]])
    y = torch.tensor([0, 2])
    out = model(x, labels=y)
    assert out["logits"].shape == (2, 3)
    assert torch.isfinite(out["loss"])


def test_a100_config_profile_and_bf16_stability():
    from src.utils.config import load_config
    from src.utils.seed import resolve_amp_config

    cfg = load_config(mode="a100")
    assert cfg["run"]["run_xlmr_large"] is True
    assert cfg["run"]["pretrained"]["precision"] == "bf16"
    assert cfg["run"]["scratch_norm"]["precision"] == "bf16"
    assert cfg["run"]["multitask"]["precision"] == "bf16"
    assert cfg["run"]["pretrained"]["xlmr_batch_size"] == 32

    # On CPU/MPS, resolve_amp_config must gracefully resolve to fp32 without error
    use_amp, dtype, use_scaler, label = resolve_amp_config({"precision": "bf16"}, torch.device("cpu"))
    assert (use_amp, dtype, use_scaler, label) == (False, torch.float32, False, "fp32")

    # Verify Model 1 Seq2Seq runs stably in bfloat16 (no -inf/NaN mask overflow!)
    model = ScratchSeq2SeqNormalizer(
        src_vocab_size=25, tgt_vocab_size=25, d_model=32, num_heads=4,
        num_encoder_layers=2, num_decoder_layers=2, d_ff=64,
    ).to(dtype=torch.bfloat16)
    src = torch.tensor([[2, 5, 6, 3, 0]])
    tgt = torch.tensor([[2, 4, 5, 6]])
    logits, _ = model(src, tgt)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def test_scratch_seq2seq_beam_search_decode_and_length_penalty():
    """Verify manual beam search (beam_size=4 and beam_size=1) matches greedy when k=1 and stays valid."""
    torch.manual_seed(7)
    model = ScratchSeq2SeqNormalizer(
        src_vocab_size=28, tgt_vocab_size=28, d_model=32, num_heads=4,
        num_encoder_layers=2, num_decoder_layers=2, d_ff=64, dropout=0.0,
    )
    model.eval()
    src = torch.tensor([[2, 5, 6, 7, 3, 0], [2, 9, 10, 11, 12, 3]])

    greedy = model.greedy_decode(src, bos_id=2, eos_id=3, max_len=12)
    beam1 = model.beam_search_decode(src, bos_id=2, eos_id=3, max_len=12, beam_size=1)
    assert torch.equal(greedy, beam1)

    beam4 = model.beam_search_decode(src, bos_id=2, eos_id=3, max_len=12, beam_size=4, length_penalty=0.6)
    beam4_repeat = model.beam_search_decode(src, bos_id=2, eos_id=3, max_len=12, beam_size=4, length_penalty=0.6)
    assert beam4.shape[0] == 2
    assert 1 <= beam4.shape[1] <= 12
    assert (beam4[:, 0] == 2).all()
    assert ((beam4 >= 0) & (beam4 < 28)).all()
    assert torch.equal(beam4, beam4_repeat)


def test_arabic_orthographic_normalization_and_metrics():
    from src.evaluation.metrics import compute_normalization_metrics, normalize_arabic_orthography

    assert normalize_arabic_orthography("إحنا جامدة أوى") == "احنا جامده اوي"
    assert normalize_arabic_orthography("نظّفت الفوندو") == "نظفت الفوندو"

    # Strict exact match is 0.0 due to alef hamza / taa-marbuta / yaa variants,
    # while orthographic-normalized exact match & word accuracy must be 1.0!
    refs = ["إحنا جميلة أوى", "المكان ممتاز"]
    preds = ["احنا جميله اوي", "المكان ممتاز"]
    m = compute_normalization_metrics(refs, preds)
    assert m["exact_match"] == 0.5
    assert m["ortho_exact_match"] == 1.0
    assert m["ortho_cer"] == 0.0
    assert m["ortho_word_accuracy"] == 1.0
    assert 0.0 <= m["word_accuracy"] <= 1.0
    assert 0.0 <= m["char_f1"] <= 1.0

