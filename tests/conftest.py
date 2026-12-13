import pytest
import torch
from loopskip.models import ElasticDiT, ModelConfig


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    m = ElasticDiT(ModelConfig(action_dim=2, proprio_dim=4, horizon=3, hidden_dim=16, heads=2, num_tasks=2))
    # Make layers nonidentity so graph-equivalence tests cannot pass trivially.
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * .05)
    return m


@pytest.fixture
def inputs():
    return torch.randn(2, 3, 2), torch.tensor([.2, .8]), {"proprio": torch.randn(2, 4), "task_id": torch.tensor([0, 1])}

