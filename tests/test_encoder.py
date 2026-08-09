import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.encoder import SensorEncoder, DirectClassifier, Projector, count_trainable_params

BUDGET = 10_000_000


def test_direct_classifier_forward_shape():
    enc = SensorEncoder()
    model = DirectClassifier(enc, num_classes=6)
    x = torch.randn(4, 128, 9)
    logits = model(x)
    assert logits.shape == (4, 6)


def test_direct_classifier_param_budget():
    enc = SensorEncoder()
    model = DirectClassifier(enc, num_classes=6)
    n = count_trainable_params(model)
    print(f"Direct classifier trainable params: {n:,}")
    assert n < BUDGET


def test_encoder_plus_projector_plus_head_param_budget():
    # This mirrors the context-embedding model's trainable budget:
    # encoder + projector + classification head, sized for a
    # SmolLM2-360M-Instruct hidden dim of 960.
    enc = SensorEncoder()
    proj = Projector(in_dim=enc.out_dim, llm_hidden_dim=960)
    head = torch.nn.Linear(960, 6)
    n = count_trainable_params(enc, proj, head)
    print(f"Encoder+projector+head trainable params: {n:,}")
    assert n < BUDGET


def test_projector_output_shape():
    enc = SensorEncoder()
    proj = Projector(in_dim=enc.out_dim, llm_hidden_dim=960)
    x = torch.randn(4, 128, 9)
    feats = enc(x)
    context = proj(feats)
    assert context.shape == (4, 960)
