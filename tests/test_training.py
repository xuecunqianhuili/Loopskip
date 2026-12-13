from pathlib import Path
import pytest
import torch
from loopskip.train import train
from loopskip.models import ModelConfig, ElasticDiT
from loopskip.models.depth_router import DepthRouter
from loopskip.flow.rectified_flow import sample
from loopskip.utils.runtime import load_config


def test_resume_matches_uninterrupted_training(tmp_path):
    import importlib.util
    source = Path(__file__).resolve().parents[1] / "scripts/make_smoke_data.py"
    spec = importlib.util.spec_from_file_location("smoke_data", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.make_data(tmp_path / "fixture")
    config = load_config(tmp_path / "fixture/stage1.yaml")
    config["train"].update(steps=4, save_every=2, val_batches=1)
    config["output"] = str(tmp_path / "full")
    train(config)
    config["output"] = str(tmp_path / "resumed")
    train(config, str(tmp_path / "full/step_0000002.pt"))
    full = torch.load(tmp_path / "full/latest.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/latest.pt", weights_only=False)
    for key in full["model"]:
        torch.testing.assert_close(full["model"][key], resumed["model"][key], atol=0, rtol=0)


@pytest.mark.parametrize("vision_encoder", ["tiny", "resnet18"])
def test_multimodal_lora_and_dynamic_routing(vision_encoder):
    torch.set_num_threads(1)
    model = ElasticDiT(ModelConfig(action_dim=2, proprio_dim=4, horizon=3, hidden_dim=16, heads=2,
                                  num_tasks=2, num_views=2, language_dim=5, vision_encoder=vision_encoder, lora_rank=2))
    obs = {"proprio": torch.randn(1, 4), "task_id": torch.tensor([0]), "images": torch.rand(1, 2, 3, 16, 16), "language": torch.randn(1, 5)}
    x, t = torch.randn(1, 3, 2), torch.tensor([.4])
    model(x, t, obs, gear=6).sum().backward()
    assert model.core[0].lora_up[0].weight.grad is not None
    model.eval()
    router = DepthRouter(16, 4, width=8, allowed_gears=[0])
    action, trace = sample(model, obs, router=router, noise=x)
    direct, _ = sample(model, obs, gear=0, noise=x)
    torch.testing.assert_close(action, direct)
    assert all(r["gear"] == 0 for r in trace)
