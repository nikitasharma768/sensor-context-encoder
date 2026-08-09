import sys
import pathlib

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.encoder import SensorEncoder, Projector
from src.context_model import ContextEmbeddingModel


class MockTokenizer:
    """
    Minimal stand-in for a HF tokenizer so we can test the splicing logic
    without network access to download a real tokenizer. Maps whitespace
    tokens to arbitrary ids within the tiny model's vocab range.
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        words = text.split()
        ids = [
            (abs(hash(w)) % (self.vocab_size - 2)) + 1 for w in words
        ]
        if add_special_tokens:
            ids = [0] + ids
        if not ids:
            ids = [0]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def build_tiny_llm():
    config = LlamaConfig(
        vocab_size=200,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def test_context_model_forward_shape_and_frozen_llm():
    llm = build_tiny_llm()
    tokenizer = MockTokenizer(vocab_size=llm.config.vocab_size)

    enc = SensorEncoder(out_dim=16)
    proj = Projector(in_dim=enc.out_dim, llm_hidden_dim=llm.config.hidden_size)

    model = ContextEmbeddingModel(enc, proj, llm, tokenizer, num_classes=6)

    x = torch.randn(3, 128, 9)
    logits = model(x)
    assert logits.shape == (3, 6)

    # LLM params must stay frozen.
    for p in model.llm.parameters():
        assert not p.requires_grad

    # Gradients should flow into encoder/projector/head, not into the LLM.
    loss = logits.sum()
    loss.backward()
    assert enc.out.weight.grad is not None
    assert proj.net[-1].weight.grad is not None
    assert model.head.weight.grad is not None
    for p in model.llm.parameters():
        assert p.grad is None


def test_shuffle_check_actually_changes_the_spliced_embedding():
    llm = build_tiny_llm()
    tokenizer = MockTokenizer(vocab_size=llm.config.vocab_size)
    enc = SensorEncoder(out_dim=16)
    proj = Projector(in_dim=enc.out_dim, llm_hidden_dim=llm.config.hidden_size)
    model = ContextEmbeddingModel(enc, proj, llm, tokenizer, num_classes=6)
    model.eval()

    torch.manual_seed(0)
    x = torch.randn(5, 128, 9)

    with torch.no_grad():
        normal_logits = model(x)
        # A derangement-ish permutation (shift by one) so every embedding
        # is guaranteed to move.
        perm = torch.tensor([4, 0, 1, 2, 3])
        shuffled_logits = model.forward_with_shuffled_context(x, perm)

    assert not torch.allclose(normal_logits, shuffled_logits)
