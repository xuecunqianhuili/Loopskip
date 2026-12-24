"""CPU-only equivalence against upstream 32-step rollout and a short-horizon shape smoke test."""
import torch
import os
from inference import Resident, samples, initial_noise
from evaluate import plan, make_server
from eval_cases import spec
from common import OUT, save

@torch.inference_mode()
def main():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    case = "Ruler1"
    pl = plan(case)
    assert sum(row["count"] for row in pl["jobs"]) == 20
    assert len(plan("B0_32_8_N5")["jobs"]) == 40
    policy = Resident(case, *spec(case), device="cpu")
    server = make_server(case, pl, policy, 0)
    assert server.chunk_size == 8
    args = policy.inputs(*(x[:1] for x in samples()))
    frames, states, ctx, mask, z = args
    latents = policy.net.parent.encode_image(frames)
    truth = policy.net.rollout(dict(first_frame_latents=latents, proprio=policy.state.forward(states)[:,None],
                                    context=ctx, context_mask=mask), (4,)*5, z)
    pred = policy.steps(z, states, ctx, mask, latents, lambda _: None)
    assert torch.isfinite(pred).all() and pred.shape == (1, 32, 7)
    assert torch.equal(truth, pred)
    print("H=32 matched official rollout")
    policy.action_horizon = 8
    short = policy.steps(initial_noise(1,"cpu",8), states, ctx, mask, latents, lambda _: None)
    assert torch.isfinite(short).all() and short.shape == (1, 8, 7)
    save(OUT / "checks/eval_cpu.json", dict(status="PASS", device="cpu", weight=pl["config"]["sha256"],
                                            long_shape=list(pred.shape), max_error=(pred-truth).abs().max().item(),
                                            h8_shape_smoke=list(short.shape)))
    print("H=8 shape OK")

if __name__ == "__main__":
    main()
