"""Real-time Batch=1 deployment policy for LoopedWAM-Skip with dynamic 2D routing & component timing."""
from __future__ import annotations

from functools import partial
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from loopskip.upstream import ensure_loopedwam_path

ensure_loopedwam_path()

from loopedwam.data.normalizer import MODES, load_normalizers  # noqa: E402
from loopedwam.data.text import DEFAULT_PROMPT, PromptEncoder  # noqa: E402

from .model import (  # noqa: E402
    ACTION_GEAR_DEPTHS,
    FAST_COMPATIBLE_GEARS,
    VIDEO_FAST_SLOTS,
    VIDEO_FULL_SLOTS,
    load_wam_skip,
)
from .router import (  # noqa: E402
    ALLOWED_FAMILIES,
    load_wam_router,
    wam_joint_features,
    wam_state_features,
    wam_video_gate_features,
)
from .stage2 import choose_oracle_gears, compute_wam_gear_errors  # noqa: E402


class WAMSkipPolicy:
    """Unified deployment wrapper supporting static gears (0..6), online Oracle, and 2D/1D Autonomous Routers."""

    def __init__(
        self,
        checkpoint: str,
        dataset_stats: str,
        vae_path: str,
        wan_dir: str,
        *,
        benchmark: str = "libero",
        router_path: Optional[str] = None,
        mode: str = "router",
        steps: int = 2,
        video_mode: str = "auto",
        decision_mode: str = "error_threshold",
        epsilon: Sequence[float] = (0.08, 0.16),
        video_threshold: float = 0.12,
        cost_lambda: float = 0.0,
        contact_weight: float = 25.0,
        gripper_weight: float = 5.0,
        oracle_family: str = "joint",
        fixed_noise: bool = True,
        seed: int = 42,
        backend: str = "eager",
        device: str = "cuda",
        text_cache: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.model, self.payload = load_wam_skip(checkpoint, vae_path, device=str(self.device), use_ema=True)
        self.identity = self.payload.get("identity", "unknown")
        self.normalizer = load_normalizers(dataset_stats, MODES[benchmark])
        self.text = PromptEncoder(wan_dir, str(self.device), text_cache)
        self.action_dim = self.model.parent.action_dim
        self.action_horizon = self.model.action_horizon
        self.exec_prefix = self.model.end_prefix

        self.mode = str(mode)
        self.steps = int(steps)
        self.video_mode = video_mode
        self.decision_mode = decision_mode
        self.epsilon = (float(epsilon[0]), float(epsilon[1]))
        self.video_threshold = float(video_threshold)
        self.cost_lambda = float(cost_lambda)
        self.contact_weight = float(contact_weight)
        self.gripper_weight = float(gripper_weight)
        self.oracle_family = oracle_family
        self.fixed_noise = bool(fixed_noise)
        self.seed = int(seed)
        self.backend = backend
        self._rolling_gen = torch.Generator(device="cpu").manual_seed(self.seed)

        self.router = None
        self.video_gate = None
        if router_path:
            self.router, self.video_gate, self.router_meta = load_wam_router(
                router_path, device=self.device, expected_identity=self.payload.get("identity")
            )
            cfg = self.router_meta["config"]
            if (cfg.get("action_horizon", 32), cfg.get("exec_prefix", 10)) != (self.action_horizon, self.exec_prefix):
                raise ValueError("Router and student prediction/execution horizons must match")
        elif self.mode == "router":
            raise ValueError("mode='router' requires --router checkpoint path")

        self._compiled_slot0 = None
        self._compiled_tails: Dict[int, callable] = {}
        if backend == "compile":
            self._compile_action_paths()

    def _compile_action_paths(self) -> None:
        self._compiled_slot0 = torch.compile(self.model.forward_prelude_slot0, fullgraph=False, dynamic=False)
        for g in range(7):
            self._compiled_tails[g] = torch.compile(
                partial(self.model.forward_gear_tail, gear=g, teacher=False),
                fullgraph=False,
                dynamic=False,
            )

    def reset_episode(self, episode_idx: int = 0) -> None:
        self._rolling_gen = torch.Generator(device="cpu").manual_seed(self.seed + 10000 * int(episode_idx))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def infer_with_telemetry(
        self,
        image: torch.Tensor,
        raw_state: np.ndarray,
        instruction: str,
        contact_delta: float = 0.0,
        sync_timing: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """Predict a denormalized [horizon, A] action chunk with routing and latency telemetry."""
        proprio = self.normalizer["state"].forward(torch.as_tensor(np.asarray(raw_state, dtype=np.float32)))
        context, ctx_mask = self.text(DEFAULT_PROMPT.format(task=instruction))

        if self.fixed_noise:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
        else:
            gen = self._rolling_gen
        noise = torch.randn((1, self.action_horizon, self.action_dim), generator=gen, dtype=torch.float32)

        img = image.unsqueeze(0) if image.ndim == 3 else image
        prop_gpu = proprio.reshape(1, 1, -1).to(self.device, dtype=torch.float32)
        ctx_gpu = (context.unsqueeze(0) if context.ndim == 2 else context).to(self.device, dtype=torch.float32)
        mask_gpu = (ctx_mask.unsqueeze(0) if ctx_mask.ndim == 1 else ctx_mask).to(self.device, dtype=torch.bool)
        contact_t = torch.tensor([float(contact_delta)], device=self.device, dtype=torch.float32)

        if sync_timing:
            self._sync()
        t_total0 = time.perf_counter_ns()

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            # 1. Frozen Wan2.1 VAE first-frame encoding
            t0 = time.perf_counter_ns()
            latents = self.model.parent.encode_image(img.to(self.device, dtype=torch.float32))
            if sync_timing:
                self._sync()
            vae_ms = (time.perf_counter_ns() - t0) / 1e6

            # 2. Optional pre-prefill 1D VideoFastGate (decides 12L fast vs 30L full Video Prefill)
            t_r0 = time.perf_counter_ns()
            active_vmode = "full30"
            video_gate_used = False
            if self.video_mode in ("full30", "fast12"):
                active_vmode = self.video_mode
            elif self.video_mode == "auto":
                if self.mode.isdigit() and int(self.mode) in FAST_COMPATIBLE_GEARS and self.model.enable_fast_video:
                    active_vmode = "fast12"
                elif self.mode == "router" and self.video_gate is not None and self.model.enable_fast_video:
                    vg_feat = wam_video_gate_features(latents, prop_gpu[:, 0], contact_t)
                    video_gate_used = True
                    if bool(self.video_gate.should_use_fast12(vg_feat, self.video_threshold).item()):
                        active_vmode = "fast12"
            if sync_timing:
                self._sync()
            router_ms = (time.perf_counter_ns() - t_r0) / 1e6

            # Safety guard: gears 4, 5, 6 require 30-layer KV cache
            if self.mode.isdigit() and int(self.mode) not in FAST_COMPATIBLE_GEARS:
                active_vmode = "full30"
            if self.mode == "oracle":
                active_vmode = "full30"

            # 3. Video Expert KV-Cache Prefill (12L fast or 30L full)
            t_v0 = time.perf_counter_ns()
            sample = {
                "first_frame_latents": latents,
                "proprio": prop_gpu,
                "context": ctx_gpu,
                "context_mask": mask_gpu,
            }
            ctx_full, mask_full, keys, values, attn = self.model.prefill(sample, video_mode=active_vmode)
            cache = (keys, values, attn)
            cond = self.model.conditioning(self.model.student_action, ctx_full, mask_full)
            if sync_timing:
                self._sync()
            video_prefill_ms = (time.perf_counter_ns() - t_v0) / 1e6

            # 4. N-Step Action Denoising with Dynamic 2D/1D Gear Dispatch
            z = noise.to(self.device)
            n = self.steps
            d_val = 1.0 / n
            times, deltas = self.model.parent.infer_action_scheduler.build_inference_schedule(
                n, self.device, z.dtype, shift_override=1.0
            )

            # 1D State router decides ONCE outside the denoising loop
            state_chosen_gear: Optional[int] = None
            if self.mode == "router" and self.router.family == "state":
                t_rs = time.perf_counter_ns()
                s_feat = wam_state_features(values[0], prop_gpu[:, 0], contact_t)
                state_chosen_gear = int(
                    self.router.select_gear(
                        s_feat,
                        None,
                        decision_mode=self.decision_mode,
                        epsilon=self.epsilon,
                        cost_lambda=self.cost_lambda,
                        restrict_fast_video=(active_vmode == "fast12"),
                    ).item()
                )
                if sync_timing:
                    self._sync()
                router_ms += (time.perf_counter_ns() - t_rs) / 1e6

            action_denoise_ms = 0.0
            selected_gears: List[int] = []
            slot0_fn = self._compiled_slot0 or self.model.forward_prelude_slot0

            for t_native, delta in zip(times, deltas):
                tau = (t_native / 1000.0).expand(1)
                nat_vec = t_native.expand(1)

                t_a0 = time.perf_counter_ns()
                tmod_base = self.model.base_tmod(
                    tau, teacher=False, d=d_val, video_mode=active_vmode, native_timestep=nat_vec
                )
                x1 = slot0_fn(z, tmod_base, cond, cache, teacher=False)
                if sync_timing:
                    self._sync()
                action_denoise_ms += (time.perf_counter_ns() - t_a0) / 1e6

                if self.mode == "oracle":
                    allowed = ALLOWED_FAMILIES[self.oracle_family]
                    preds = {
                        g: self.model.forward_gear_tail(x1, tmod_base, cond, cache, gear=g, teacher=False)
                        for g in set(allowed) | {6}
                    }
                    pad_mask = torch.zeros((1, self.action_horizon), dtype=torch.bool, device=self.device)
                    # Evaluate full 7-gear vector (fill unrequested slots with Gear 6)
                    full_preds = {g: preds.get(g, preds[6]) for g in range(7)}
                    errs = compute_wam_gear_errors(full_preds, preds[6], pad_mask, exec_prefix=self.exec_prefix,
                                                 gripper_weight=self.gripper_weight)
                    allowed_t = torch.tensor(allowed, dtype=torch.long, device=self.device)
                    idx, _ = choose_oracle_gears(
                        errs, tau, contact_t, allowed_t, epsilon=self.epsilon, contact_weight=self.contact_weight
                    )
                    gear = int(allowed_t[idx].item())
                    vel = preds[gear]
                else:
                    if self.mode == "router":
                        if state_chosen_gear is not None:
                            gear = state_chosen_gear
                        else:
                            t_rj = time.perf_counter_ns()
                            d_t = tau.new_full((1,), d_val)
                            j_feat = wam_joint_features(x1, values[0], prop_gpu[:, 0], tau, d_t, contact_t,
                                                        exec_prefix=self.exec_prefix)
                            gear = int(
                                self.router.select_gear(
                                    j_feat,
                                    tau,
                                    decision_mode=self.decision_mode,
                                    epsilon=self.epsilon,
                                    cost_lambda=self.cost_lambda,
                                    restrict_fast_video=(active_vmode == "fast12"),
                                ).item()
                            )
                            if sync_timing:
                                self._sync()
                            router_ms += (time.perf_counter_ns() - t_rj) / 1e6
                    else:
                        gear = int(self.mode)

                    t_a1 = time.perf_counter_ns()
                    if gear in self._compiled_tails:
                        vel = self._compiled_tails[gear](x1, tmod_base, cond, cache)
                    else:
                        vel = self.model.forward_gear_tail(x1, tmod_base, cond, cache, gear=gear, teacher=False)
                    z = z + vel * delta
                    if sync_timing:
                        self._sync()
                    action_denoise_ms += (time.perf_counter_ns() - t_a1) / 1e6

                if self.mode == "oracle":
                    z = z + vel * delta
                selected_gears.append(gear)

        actions_norm = z[0].float().cpu()
        denorm = self.normalizer["action"].backward(actions_norm[None])[0].numpy()
        if denorm.shape != (self.action_horizon, self.action_dim) or not np.isfinite(denorm).all():
            raise ValueError("Invalid action chunk")
        if sync_timing:
            self._sync()
        total_ms = (time.perf_counter_ns() - t_total0) / 1e6

        video_depth = len(VIDEO_FAST_SLOTS) if active_vmode == "fast12" else len(VIDEO_FULL_SLOTS)
        action_depths = [ACTION_GEAR_DEPTHS[g] for g in selected_gears]
        telemetry = {
            "video_mode": active_vmode,
            "video_gate_used": video_gate_used,
            "video_depth": video_depth,
            "action_gears": selected_gears,
            "action_depths": action_depths,
            "mean_action_depth": float(np.mean(action_depths)),
            "total_action_blocks": int(sum(action_depths)),
            "vae_ms": round(vae_ms, 3),
            "video_prefill_ms": round(video_prefill_ms, 3),
            "router_ms": round(router_ms, 3),
            "action_denoise_ms": round(action_denoise_ms, 3),
            "total_ms": round(total_ms, 3),
        }
        return denorm, telemetry
