"""CPU-only contract check from raw observation to the harness, with step-zero weights. No rollout in an environment."""

import numpy as np
import torch
from common import OUT, DATA, STATS, VAE, digest, read, save
from data30 import Norm
from model30 import load_model
from inference import initial_noise, rollout
from adapter.eval_libero import to_libero_actions
from loopedwam.data.text import TextCache
from loopedwam.models.donors import load_wan21_vae
from loopedwam.data.latents import LatentCache
from common import SIZE


@torch.inference_mode()
def check():
    assert not torch.cuda.is_initialized()
    file = OUT / "checks/bench_images.pt"
    assert digest(file) == read(OUT / "checks/bench_images.json")["sha256"]
    img = torch.load(file, weights_only=True, map_location="cpu")[:1]
    vae = load_wan21_vae(VAE, device="cpu", dtype=torch.float32)
    lat = vae.model.encode(img.unsqueeze(2), vae.scale).float()
    vae.model.clear_cache()
    ref = LatentCache(DATA / "observations", SIZE, (16, 1, 28, 56)).read([0])
    sim = torch.nn.functional.cosine_similarity(lat.flatten(), ref.flatten(), dim=0)
    assert lat.shape == ref.shape and torch.isfinite(lat).all() and sim > 0.99
    data = np.load(DATA / "windows.npz")
    stats = read(STATS)
    prop = Norm(stats["state"]).encode(torch.from_numpy(data["states"][:1]))
    prompt = read(DATA / "prompts.json")[int(data["prompt_id"][0])]
    ctx, mask = TextCache(DATA / "text")(prompt)
    net = load_model("M1", "cpu").eval()
    obs = dict(latents=lat, proprio=prop, mask=mask[None], context=ctx[None].float())
    net.trace = dict(video=[], action=[])
    cond = net.prefill(obs)
    actions = []
    calls = {}
    for k in (1, 2):
        net.trace["action"] = []
        z = rollout(net, initial_noise(1, "cpu"), cond, k, 5)
        assert torch.isfinite(z).all()
        command = to_libero_actions(Norm(stats["action"]).decode(z)[0].numpy())
        assert (
            command.shape == (32, 7) and np.isfinite(command).all() and set(command[:, 6]) <= {-1.0, 0.0, 1.0}
        )
        calls[k] = len(net.trace["action"])
        assert calls[k] == (30 + (k - 1) * 10) * 5
        actions.append(z)
    assert len(net.trace["video"]) == 30
    delta = float((actions[0] - actions[1]).abs().max())
    assert delta < 1e-5 and not torch.cuda.is_initialized()
    report = dict(
        purpose="CPU_STEP_ZERO_ONLY",
        device="cpu",
        image_shape=list(img.shape),
        latents_shape=list(lat.shape),
        visual_blocks=len(net.trace["video"]),
        action_blocks_N5=calls,
        vae_fp32_vs_cached_bf16_cosine=float(sim),
        vae_fp32_vs_cached_bf16_rmse=float((lat - ref).square().mean().sqrt()),
        output_shape=list(command.shape),
        max_abs_K1_K2_N5=delta,
        episodes=0,
        status="PASS",
    )
    save(OUT / "checks/cpu_flow.json", report)
    print(report)


if __name__ == "__main__":
    check()
