import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cv_pipeline.models import ResidualAdapter


def test_adapter_initially_identity_and_receives_gradients():
    torch.manual_seed(0)
    adapter = ResidualAdapter(8, 4)
    x = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    assert torch.allclose(adapter(x), x, atol=1e-6)
    target = torch.randn(6, 8)
    loss = (adapter(x) - target).square().mean()
    loss.backward()
    assert adapter.net[-1].weight.grad.abs().sum() > 0
    assert not x.requires_grad
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
    optimizer.step()
    assert not torch.allclose(adapter(x), x)


def test_jitter_keeps_valid_box_inside_image():
    from cv_pipeline.training import jitter_box

    b = jitter_box(np.array([0.0, 0.0, 8.0, 8.0]), 8, 8, np.random.default_rng(1), 0.4)
    assert (b >= 0).all() and (b <= 8).all() and b[2] > b[0] and b[3] > b[1]
