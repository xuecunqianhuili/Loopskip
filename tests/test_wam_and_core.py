"""Automated verification tests for native LoopSkip fixes and LoopedWAM-Skip 7-Gear + 2D Router modules."""
from pathlib import Path
import json

import torch
import pytest
from torch import nn

from loopskip.eval.gates import evaluate as eval_gates
from loopskip.eval.oracle_labeller import errors as native_oracle_errors
from loopskip.flow.losses import objective
from loopskip.models.elastic_dit import DEPTHS, ElasticDiT
from loopskip.upstream import ensure_loopedwam_path
from loopskip.wam.collect_results import EXPECTED_SUITES, horizon_score, main as collect_main
from loopskip.wam.model import (
    ACTION_GEAR_DEPTHS,
    ACTION_GEAR_SLOTS,
    FAST_COMPATIBLE_GEARS,
    VIDEO_FAST_SLOTS,
    LoopedWAMSkip,
    balanced_gear_step_sequence,
)
from loopskip.wam.router import (
    VideoFastGate,
    WAMDepthRouter,
    load_wam_router,
    save_wam_router,
    wam_joint_features,
    wam_state_features,
    wam_video_gate_features,
)
from loopskip.wam.stage2 import choose_oracle_gears, compute_wam_gear_errors


class _DummyVAE(nn.Module):
    temporal_downsample_factor = 4

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))


def _make_tiny_loopedwam():
    ensure_loopedwam_path()
    from loopedwam.models.action_dit import ActionDiT
    from loopedwam.models.loopedwam import LoopedWAM
    from loopedwam.models.wan_video_dit import WanVideoDiT

    common = dict(text_dim=24, freq_dim=32, eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=12)
    video = WanVideoDiT(
        **common,
        hidden_dim=24,
        ffn_dim=48,
        in_dim=4,
        out_dim=4,
        patch_size=(1, 2, 2),
        has_image_input=False,
        seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal",
    )
    action = ActionDiT(**common, hidden_dim=24, ffn_dim=48, action_dim=7)
    model = LoopedWAM(video, action, _DummyVAE(), proprio_dim=8)
    # Match tiny text_dim=24 instead of full Wan2.1 4096
    model.proprio_encoder = nn.Linear(8, 24)
    return model


def test_native_elastic_dit_qk_norm_and_distill_ablation():
    model = ElasticDiT(
        state_dim=19, action_dim=7, vocab=5, words=1, views=0,
        width=32, heads=4, horizon=6, qk_norm=True, rank=4,
    )
    batch = {"state": torch.randn(2, 19), "words": torch.ones(2, 1, dtype=torch.long)}
    noisy = torch.randn(2, 6, 7)
    time = torch.tensor([0.25, 0.75])
    exits = model(batch, noisy, time, skip=1)
    assert set(exits.keys()) == {1, 3, 4, 5, 6}
    assert DEPTHS == (2, 4, 7, 12, 22, 32, 42)

    target = torch.randn(2, 6, 7)
    mask = torch.ones(2, 6, 7)
    loss_no_distill, _ = objective(exits, target, mask, skip=1, weighting="final_only", distill_weight=0.0)
    assert torch.isfinite(loss_no_distill)


def test_native_oracle_tail_normalization_eliminates_padding_shrinkage():
    preds = torch.zeros(2, 7, 16, 7)
    preds[:, 0] = 1.0  # Constant unit velocity error on Gear 0 across all 16 steps
    mask = torch.ones(2, 16, 7)
    mask[1, 1:, :] = 0.0  # Sample 1 only has 1 valid step at trajectory tail
    dev = native_oracle_errors(preds, mask, gripper_weight=5.0)
    torch.testing.assert_close(dev[0, 0], dev[1, 0], rtol=1e-5, atol=1e-5)


def test_gates_custom_router_tags():
    rows = [
        {"steps": "4", "identity": "base12", "mode": "3", "task": "lift", "group": "easy", "success": "0.90", "mean_depth": "12", "profile_ms": "4.0", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "base12", "mode": "3", "task": "square", "group": "hard", "success": "0.70", "mean_depth": "12", "profile_ms": "4.0", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "1", "task": "lift", "group": "easy", "success": "0.88", "mean_depth": "4", "profile_ms": "1.0", "jerk": "0.01", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "1", "task": "square", "group": "hard", "success": "0.40", "mean_depth": "4", "profile_ms": "1.0", "jerk": "0.01", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "3", "task": "lift", "group": "easy", "success": "0.90", "mean_depth": "12", "profile_ms": "2.5", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "3", "task": "square", "group": "hard", "success": "0.72", "mean_depth": "12", "profile_ms": "2.5", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "6", "task": "lift", "group": "easy", "success": "0.92", "mean_depth": "42", "profile_ms": "7.5", "jerk": "0.03", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "6", "task": "square", "group": "hard", "success": "0.82", "mean_depth": "42", "profile_ms": "7.5", "jerk": "0.03", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "oracle", "task": "lift", "group": "easy", "success": "0.92", "mean_depth": "5", "profile_ms": "", "jerk": "0.02", "device": "", "backend": ""},
        {"steps": "4", "identity": "el1", "mode": "oracle", "task": "square", "group": "hard", "success": "0.81", "mean_depth": "16", "profile_ms": "", "jerk": "0.02", "device": "", "backend": ""},
        {"steps": "4", "identity": "el1", "mode": "joint_d12", "task": "lift", "group": "easy", "success": "0.92", "mean_depth": "6", "profile_ms": "1.8", "jerk": "0.018", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "joint_d12", "task": "square", "group": "hard", "success": "0.81", "mean_depth": "18", "profile_ms": "3.4", "jerk": "0.020", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "skip_d12", "task": "lift", "group": "easy", "success": "0.90", "mean_depth": "8", "profile_ms": "2.6", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "skip_d12", "task": "square", "group": "hard", "success": "0.71", "mean_depth": "12", "profile_ms": "2.8", "jerk": "0.02", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "loop_d12", "task": "lift", "group": "easy", "success": "0.92", "mean_depth": "14", "profile_ms": "3.5", "jerk": "0.025", "device": "3090", "backend": "graph"},
        {"steps": "4", "identity": "el1", "mode": "loop_d12", "task": "square", "group": "hard", "success": "0.80", "mean_depth": "22", "profile_ms": "4.8", "jerk": "0.025", "device": "3090", "backend": "graph"},
    ]
    res = eval_gates(rows, "el1", "base12", 4, joint_name="joint_d12", skip_name="skip_d12", loop_name="loop_d12")
    assert res["gate1"]["passed"] is True
    assert res["gate2"]["joint_d12"]["passed"] is True
    assert res["gate3"]["passed"] is True


@pytest.mark.parametrize("horizon,prefix", [(32, 10), (8, 8)])
def test_wam_skip_7gears_fast_video_and_zero_init_teacher_match(horizon, prefix):
    assert ACTION_GEAR_DEPTHS == (4, 6, 9, 12, 18, 24, 30)
    for g in FAST_COMPATIBLE_GEARS:
        assert set(ACTION_GEAR_SLOTS[g]).issubset(set(VIDEO_FAST_SLOTS))

    seq = balanced_gear_step_sequence(42, 42)
    assert len(set(seq[:21])) == 21 and len(set(seq[21:42])) == 21

    parent = _make_tiny_loopedwam()
    wam_skip = LoopedWAMSkip(parent, action_horizon=horizon, end_prefix=prefix, gripper_loss=True, enable_fast_video=True)
    sample = {
        "first_frame_latents": torch.randn(2, 4, 1, 4, 4),
        "proprio": torch.randn(2, 1, 8),
        "context": torch.randn(2, 5, 24),
        "context_mask": torch.ones(2, 5, dtype=torch.bool),
        "action": torch.randn(2, 32, 7),
        "action_is_pad": torch.zeros(2, 32, dtype=torch.bool),
        "action_scale": torch.ones(7),
        "action_offset": torch.zeros(7),
        "sample_valid": torch.ones(2, dtype=torch.bool),
    }

    # At initialization (zero-init step/gear/coda/video tables), Gear 6 student velocity must match Teacher!
    ctx, mask, full_k, full_v, attn = wam_skip.prefill(sample, video_mode="full30")
    full_cache = (full_k, full_v, attn)
    t_cond = wam_skip.conditioning(wam_skip.parent.action_expert, ctx, mask)
    s_cond = wam_skip.conditioning(wam_skip.student_action, ctx, mask)
    z = torch.randn(2, horizon, 7)
    tau = torch.tensor([0.5, 1.0])
    assert attn.shape[-2] == horizon
    v_student_g6 = wam_skip.velocity(z, tau, s_cond, full_cache, teacher=False, gear=6, d=0.5)
    if horizon == 32:
        v_teacher = wam_skip.velocity(z, tau, t_cond, full_cache, teacher=True)
        torch.testing.assert_close(v_student_g6, v_teacher, rtol=1e-5, atol=1e-5)

    # Verify fast12 video prefill works for Gears 0..3 and shared slot 0 matches all_gears_at_step
    _, _, fast_k, fast_v, _ = wam_skip.prefill(sample, video_mode="fast12")
    fast_cache = (fast_k, fast_v, attn)
    x1, all_fast = wam_skip.all_gears_at_step(
        z, tau, s_cond, fast_cache, d=0.5, video_mode="fast12", allowed_gears=FAST_COMPATIBLE_GEARS
    )
    assert x1.shape == (2, horizon, 24)
    feat = wam_joint_features(x1, fast_v[0], sample["proprio"][:, 0], tau, tau, tau, exec_prefix=prefix)
    assert torch.isfinite(feat).all()
    if horizon == prefix:
        assert not feat[:, 24:48].count_nonzero()
    for g in FAST_COMPATIBLE_GEARS:
        direct = wam_skip.velocity(z, tau, s_cond, fast_cache, teacher=False, gear=g, d=0.5, video_mode="fast12")
        torch.testing.assert_close(all_fast[g], direct, rtol=1e-5, atol=1e-5)

    # Verify full training loss & backward pass
    noise = torch.randn(2, 32, 7)
    anchor_noise = torch.randn(2, 32, 7)
    anchor_tau = torch.tensor([0.3, 0.7])
    loss, logs = wam_skip(sample, gear=1, steps=2, noise=noise, anchor_noise=anchor_noise, anchor_tau=anchor_tau)
    assert torch.isfinite(loss)
    loss.backward()
    assert wam_skip.coda_gear_condition.table.grad is not None
    assert set(logs.keys()) == {"local", "end", "grip", "anchor"}


def test_error_predicting_2d_router_zero_retrain_monotonicity(tmp_path: Path):
    b = 4
    act_s0 = torch.randn(b, 32, 32)
    vid_s0 = torch.randn(b, 16, 32)
    prop = torch.randn(b, 8)
    tau = torch.tensor([1.0, 0.75, 0.5, 0.25])
    step_d = torch.full((b,), 0.5)
    contact = torch.tensor([0.0, 0.0, 0.05, 0.08])
    latents = torch.randn(b, 16, 1, 8, 8)

    j_feat = wam_joint_features(act_s0, vid_s0, prop, tau, step_d, contact)
    s_feat_a = wam_state_features(vid_s0, prop, contact)
    s_feat_b = wam_state_features(vid_s0, prop, contact)
    vg_feat = wam_video_gate_features(latents, prop, contact)
    torch.testing.assert_close(s_feat_a, s_feat_b, rtol=0, atol=0)

    router = WAMDepthRouter(j_feat.size(-1), family="joint", width=64)
    vgate = VideoFastGate(vg_feat.size(-1), width=32)

    # Tighter threshold must never pick a shallower gear than a looser threshold!
    g_tight = router.select_gear(j_feat, tau, decision_mode="error_threshold", epsilon=(0.01, 0.01))
    g_loose = router.select_gear(j_feat, tau, decision_mode="error_threshold", epsilon=(10.0, 10.0))
    assert (g_tight >= g_loose).all()

    g_fast_restricted = router.select_gear(
        j_feat, tau, decision_mode="error_threshold", epsilon=(0.0, 0.0), restrict_fast_video=True
    )
    assert set(g_fast_restricted.tolist()).issubset(set(FAST_COMPATIBLE_GEARS))

    ckpt_path = tmp_path / "joint.pt"
    save_wam_router(ckpt_path, router, "id123", {"family": "joint"}, {"epoch": 1}, video_gate=vgate)
    r_loaded, vg_loaded, _ = load_wam_router(ckpt_path, device="cpu", expected_identity="id123")
    assert vg_loaded is not None
    torch.testing.assert_close(router(j_feat)[0], r_loaded(j_feat)[0])

    # Oracle error tail-padding invariance
    preds = {g: torch.ones(2, 32, 7) * (6 - g) * 0.1 for g in range(7)}
    pad = torch.zeros(2, 32, dtype=torch.bool)
    pad[1, 5:] = True
    errs = compute_wam_gear_errors(preds, preds[6], pad)
    torch.testing.assert_close(errs[0], errs[1], rtol=1e-5, atol=1e-5)
    chosen, _ = choose_oracle_gears(errs, torch.tensor([0.5, 0.5]), torch.zeros(2), torch.arange(7), epsilon=(0.25, 0.25))
    assert (chosen < 6).all()


def test_horizon_score_needs_all_four_suites():
    suites = {k: dict(tasks_completed=10, trials=500, successes=500) for k in EXPECTED_SUITES}
    summary = {"suites": suites}
    suites["libero_10"]["successes"] = 470
    assert horizon_score(summary)["macro_percent"] == 98.5
    assert horizon_score(summary)["meets_98_5"]
    suites["libero_10"]["successes"] -= 1
    assert not horizon_score(summary)["meets_98_5"]
    del suites["libero_10"]
    assert horizon_score(summary) == {"status": "incomplete"}


def test_collect_results_aggregation(tmp_path: Path, monkeypatch):
    root = tmp_path / "results/libero"
    for mode, tag, succ, depth in [("6", "static_g6_n2", 1, 30.0), ("router", "joint2d_dual_balanced_n2", 1, 9.5)]:
        rdir = root / ("static_gears" if mode == "6" else "dynamic_routing") / tag
        sdir = rdir / "libero_10"
        sdir.mkdir(parents=True)
        (sdir / "task00.json").write_text(
            json.dumps(
                {
                    "suite": "libero_10",
                    "task_id": 0,
                    "task_name": "demo_task",
                    "episodes": [
                        {
                            "episode": 0,
                            "initial_state_sha256": "abc123",
                            "success": bool(succ),
                            "trace": [
                                {"physical_step": 0, "mean_action_depth": depth, "video_depth": 12, "contact_delta": 0.01},
                                {"physical_step": 10, "mean_action_depth": 24.0, "video_depth": 30, "contact_delta": 0.06},
                            ],
                        }
                    ],
                }
            )
        )
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "experiment_tag": tag,
                    "mode": mode,
                    "steps": 2,
                    "video_mode": "auto",
                    "epsilon": [0.08, 0.16],
                    "overall": {
                        "trials": 1,
                        "macro_success_rate": float(succ),
                        "wilson_ci95": [0.2, 1.0],
                        "mean_action_depth": depth,
                        "mean_video_depth": 18.0,
                        "action_blocks_per_chunk": depth * 2,
                        "mean_jerk_2nd_mse": 0.01,
                        "observed_rollout_chunk_ms": 22.0,
                    },
                    "suites": {"libero_10": {"success_rate": float(succ)}},
                }
            )
        )
    monkeypatch.setattr("sys.argv", ["collect_results", str(root)])
    collect_main()
    assert (root / "paired_stats_and_plots/master_table.csv").is_file()
    assert (root / "paired_stats_and_plots/paired_comparisons.json").is_file()
    assert (root / "paired_stats_and_plots/pareto_frontier.png").is_file()
