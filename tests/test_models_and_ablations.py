"""Fast structural forward/backward tests for Model 2, Model 3, and Ablation 2 (tiny configs)."""

from __future__ import annotations

import torch
from transformers import BertConfig

from src.models.multitask_model import JointMultitaskAnalyzer
from src.models.pretrained_separate import PretrainedSentimentClassifier, PretrainedTokenLID


def _tiny_bert_config() -> BertConfig:
    return BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )


def test_model2_separate_lid_and_sentiment_with_char_ablation():
    cfg = _tiny_bert_config()
    x = torch.randint(1, 120, (2, 10))
    mask = torch.ones((2, 10), dtype=torch.long)
    c = torch.randint(0, 30, (2, 10, 8))
    y_tok = torch.randint(0, 3, (2, 10))
    y_tok[:, 0] = -100
    y_sent = torch.tensor([0, 2])

    for use_char, ctype in [(False, "cnn"), (True, "cnn"), (True, "bilstm")]:
        lid = PretrainedTokenLID(
            backbone_name="tiny-bert", num_labels=3, use_char_features=use_char,
            char_vocab_size=30 if use_char else 0, char_dim=16, char_encoder_type=ctype,
            load_pretrained=False, backbone_config=cfg,
        )
        out_l = lid(x, mask, char_ids=c if use_char else None, labels=y_tok)
        assert out_l["logits"].shape == (2, 10, 3)
        assert torch.isfinite(out_l["loss"])
        out_l["loss"].backward()

        sent = PretrainedSentimentClassifier(
            backbone_name="tiny-bert", num_labels=3, use_char_features=use_char,
            char_vocab_size=30 if use_char else 0, char_dim=16, char_encoder_type=ctype,
            load_pretrained=False, backbone_config=cfg,
        )
        out_s = sent(x, mask, char_ids=c if use_char else None, labels=y_sent)
        assert out_s["logits"].shape == (2, 3)
        assert torch.isfinite(out_s["loss"])
        out_s["loss"].backward()


def test_model3_joint_multitask_both_heads_single_pass():
    cfg = _tiny_bert_config()
    model = JointMultitaskAnalyzer(
        backbone_name="tiny-bert",
        use_char_features=True,
        char_vocab_size=30,
        char_dim=16,
        char_encoder_type="cnn",
        use_uncertainty_weighting=True,
        load_pretrained=False,
        backbone_config=cfg,
    )
    x = torch.randint(1, 120, (2, 10))
    mask = torch.ones((2, 10), dtype=torch.long)
    c = torch.randint(0, 30, (2, 10, 8))
    y_tok = torch.randint(0, 3, (2, 10))
    y_sent = torch.tensor([1, 2])

    out = model(x, mask, task="both", char_ids=c, lid_labels=y_tok, sentiment_labels=y_sent)
    assert out["lid_logits"].shape == (2, 10, 3)
    assert out["sentiment_logits"].shape == (2, 3)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
