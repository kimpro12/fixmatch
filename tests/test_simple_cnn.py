import torch
from src.models import SimpleCNN, build_model


def test_simple_cnn_forward_and_grad():
    m = SimpleCNN(channels=(32, 64, 128), num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    out = m(x)
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()
    loss = out.sum()
    loss.backward()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_build_model_default_simple_cnn():
    m = build_model({"model": {"name": "simple_cnn", "channels": [16, 32, 64]}})
    assert isinstance(m, SimpleCNN)
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
