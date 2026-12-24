"""Compare the timed LoopedWAM-E runner with upstream inference on a fixed LIBERO demonstration."""

from common import (
    OUT,
    DATA,
    read,
    save,
    OFFICIAL_MODEL,
    OFFICIAL_STATS,
    OFFICIAL_SHA,
    OFFICIAL_STATS_SHA,
    action_blocks,
)
import torch
from inference import Resident, select_evaluations, TIMING_CASES
from data30 import Frames
from adapter.eval_libero import to_libero_actions
import numpy as np


@torch.inference_mode()
def main():
    assert not torch.cuda.is_initialized()
    inputs = torch.load(OUT / "checks/bench_images.pt", map_location="cpu", weights_only=True)
    ds = Frames()
    prompts = read(DATA / "prompts.json")
    policy = Resident("B0_N5", device="cpu")
    sample = policy.inputs(inputs[:1], ds.states[:1], [prompts[int(ds.labels[0])]])
    im, states, ctx, m, z = sample
    stats = {}
    for case in ("B0_N2", "B0_N5"):
        policy.select(case)
        assert action_blocks(case) == policy.n * 30
        pred = policy.plan(sample)
        ref = policy.net.infer_action(
            im[0], policy.state.forward(states[0]), ctx[0], m[0], seed=42, action_loops=4, steps=policy.n
        )
        out = policy.action.backward(ref[None])
        delta = float((pred - out).abs().max())
        assert delta < 1e-5 and np.array_equal(
            to_libero_actions(pred[0].numpy())[:, 6], to_libero_actions(out[0].numpy())[:, 6]
        )
        stats[case] = dict(
            max_abs=delta,
            shape=list(pred.shape),
            K_a=policy.k,
            N=policy.n,
            action_blocks=action_blocks(case),
            gripper_identical=True,
        )
        print(case, stats[case], flush=True)
    for m1, expected in ((5.7, True), (6.7, False), (6.5, False)):
        fake = {
            k: dict(total_ms=dict(mean=(m1 if k == "E1b" else float(v[2])))) for k, v in TIMING_CASES.items()
        }
        d = select_evaluations(fake)
        assert d["run_n6"] == expected and len(d["eval_cases"]) == 5 + int(expected)
    save(
        OUT / "checks/official_contract.json",
        dict(
            status="PASS",
            device="cpu",
            dtype="FP32",
            inputs="first training demonstration, no simulator",
            weights=str(OFFICIAL_MODEL),
            sha256=OFFICIAL_SHA,
            stats=str(OFFICIAL_STATS),
            stats_sha256=OFFICIAL_STATS_SHA,
            normalization="native min/max",
            upstream_check=stats,
            n6_switch_and_tie_tests=True,
            official_episodes=0,
        ),
    )


if __name__ == "__main__":
    main()
