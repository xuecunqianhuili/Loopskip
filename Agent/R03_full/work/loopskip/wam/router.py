"""Error-Predicting 2D DepthRouter + 1D VideoFastGate for LoopedWAM-Skip.

Key capabilities:
  1. `WAMDepthRouter` jointly predicts per-gear expected velocity/endpoint error `e_hat[g] >= 0`
     AND discrete Oracle classification logits.
  2. At deployment time, a SINGLE trained router checkpoint sweeps the entire fast-to-slow Pareto
     frontier without retraining simply by varying `epsilon` (`e_hat[g] <= threshold(tau)`) or
     Lagrangian compute weight `cost_lambda` (`argmin_g [e_hat[g] + cost_lambda * depth_g / 30]`).
  3. `VideoFastGate` inspects first-frame VAE latents + proprioception + gripper transition BEFORE
     Video Expert Prefill to select 12-layer Fast Video Prefill (`fast12`) vs 30-layer Full Video
     Prefill (`full30`).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .model import ACTION_GEAR_DEPTHS, FAST_COMPATIBLE_GEARS


ALLOWED_FAMILIES: Dict[str, Tuple[int, ...]] = {
    "joint": (0, 1, 2, 3, 4, 5, 6),  # Full 2D Skip + Loop (4L .. 30L)
    "state": (0, 1, 2, 3, 4, 5, 6),  # 1D State-only (4L .. 30L, once per chunk)
    "skip": (0, 1, 2, 3),            # Pure Skip / <=1x (4L, 6L, 9L, 12L)
    "loop": (3, 4, 5, 6),            # Pure Loop / >=1x (12L, 18L, 24L, 30L — LoopedWAM-E range)
}

LOG_ERR_SCALE = 0.1  # Scale factor inside log1p(error / LOG_ERR_SCALE) for balanced regression gradients


def encode_error_target(errors: torch.Tensor) -> torch.Tensor:
    return torch.log1p(errors.float().clamp_min(0.0) / LOG_ERR_SCALE)


def decode_error_pred(log_pred: torch.Tensor) -> torch.Tensor:
    return LOG_ERR_SCALE * torch.expm1(F.softplus(log_pred.float()))


def wam_joint_features(
    action_slot0: torch.Tensor,
    video_slot0_v: torch.Tensor,
    proprio: torch.Tensor,
    tau: torch.Tensor,
    step_d: torch.Tensor,
    contact: torch.Tensor,
    exec_prefix: int = 10,
) -> torch.Tensor:
    """Decoupled 2D features: executed action prefix + lookahead actions + video context + state + (tau, d, contact)."""
    if not 1 <= exec_prefix <= action_slot0.size(1):
        raise ValueError("Invalid executed action count")
    exec_pool = action_slot0[:, :exec_prefix].float().mean(dim=1)
    # 8/8 replans without a lookahead tail. The mean of an empty slice would be NaN.
    tail = action_slot0[:, exec_prefix:]
    tail_pool = tail.float().mean(dim=1) if tail.size(1) else torch.zeros_like(exec_pool)
    vid_pool = video_slot0_v.float().mean(dim=1)
    state = proprio.float().reshape(len(action_slot0), -1)
    scalars = torch.stack(
        [
            tau.float().reshape(-1),
            step_d.float().reshape(-1),
            contact.float().reshape(-1),
        ],
        dim=1,
    )
    return torch.cat([exec_pool, tail_pool, vid_pool, state, scalars], dim=1)


def wam_state_features(
    video_slot0_v: torch.Tensor,
    proprio: torch.Tensor,
    contact: torch.Tensor,
) -> torch.Tensor:
    """Strictly observation-only 1D features (no flow time `tau`, no step `d`, no noisy actions)."""
    vid_pool = video_slot0_v.float().mean(dim=1)
    state = proprio.float().reshape(len(video_slot0_v), -1)
    c = contact.float().reshape(-1, 1)
    return torch.cat([vid_pool, state, c], dim=1)


def wam_video_gate_features(
    first_frame_latents: torch.Tensor,
    proprio: torch.Tensor,
    contact: torch.Tensor,
) -> torch.Tensor:
    """Pre-prefill lightweight features from VAE latent [B, 16, 1, H, W] -> 2x2 spatial pool (64D) + proprio + contact."""
    lat2d = first_frame_latents[:, :, 0].float()
    pooled = F.adaptive_avg_pool2d(lat2d, (2, 2)).flatten(1)
    state = proprio.float().reshape(len(first_frame_latents), -1)
    c = contact.float().reshape(-1, 1)
    return torch.cat([pooled, state, c], dim=1)


class WAMDepthRouter(nn.Module):
    """Dual-head 2D/1D DepthRouter supporting zero-retrain continuous threshold sweeps and discrete classification."""

    def __init__(self, input_dim: int, family: str = "joint", width: int = 256):
        super().__init__()
        if family not in ALLOWED_FAMILIES:
            raise ValueError(f"Unknown router family {family!r}; expected one of {tuple(ALLOWED_FAMILIES)}")
        self.input_dim = int(input_dim)
        self.family = family
        self.width = int(width)
        gears = ALLOWED_FAMILIES[family]
        depths = [ACTION_GEAR_DEPTHS[g] for g in gears]
        self.register_buffer("gears", torch.tensor(gears, dtype=torch.long))
        self.register_buffer("depths", torch.tensor(depths, dtype=torch.float32))

        self.trunk = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
            nn.SiLU(),
        )
        self.error_head = nn.Linear(self.width, len(gears))
        self.class_head = nn.Linear(self.width, len(gears))

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(pred_errors [B, G], class_logits [B, G])` over `self.gears`."""
        h = self.trunk(features.float())
        pred_errors = decode_error_pred(self.error_head(h))
        logits = self.class_head(h)
        return pred_errors, logits

    def select_gear(
        self,
        features: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        *,
        decision_mode: str = "error_threshold",
        epsilon: Tuple[float, float] = (0.08, 0.16),
        cost_lambda: float = 0.0,
        restrict_fast_video: bool = False,
    ) -> torch.Tensor:
        """Select optimal action gear IDs `[B]` in `{0..6}`.

        decision_mode:
          - 'error_threshold': shallowest gear with predicted error <= linear threshold(tau) (zero-retrain knob!)
          - 'lagrangian':      argmin_g (pred_error[g] + cost_lambda * depth[g] / 30.0)
          - 'classify':        argmax_g class_logits[g]
        """
        pred_errors, logits = self.forward(features)
        gears = self.gears
        if restrict_fast_video:
            keep = torch.isin(gears, gears.new_tensor(FAST_COMPATIBLE_GEARS))
            if keep.any():
                gears = gears[keep]
                pred_errors = pred_errors[:, keep]
                logits = logits[:, keep]
                depths = self.depths[keep]
            else:
                depths = self.depths
        else:
            depths = self.depths

        if decision_mode == "classify":
            idx = logits.argmax(dim=-1)
            return gears[idx]

        if decision_mode == "lagrangian":
            score = pred_errors + float(cost_lambda) * (depths[None, :] / 30.0)
            return gears[score.argmin(dim=-1)]

        if decision_mode != "error_threshold":
            raise ValueError(f"Unknown decision_mode {decision_mode!r}")

        if tau is None:
            thresh = pred_errors.new_full((len(features), 1), float(epsilon[0]))
        else:
            t_col = tau.float().reshape(-1, 1)
            thresh = float(epsilon[0]) + t_col * (float(epsilon[1]) - float(epsilon[0]))
        valid = pred_errors <= thresh
        valid[:, -1] = True  # deepest allowed gear is always fallback
        idx = valid.long().argmax(dim=-1)
        return gears[idx]


class VideoFastGate(nn.Module):
    """Lightweight pre-prefill 1D gate predicting discrepancy of 12-layer Fast Video Prefill vs 30-layer Full."""

    def __init__(self, input_dim: int, width: int = 128):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.net = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
            nn.SiLU(),
            nn.Linear(self.width, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predicted fast12 error `[B]` >= 0."""
        return decode_error_pred(self.net(features.float()).squeeze(-1))

    def should_use_fast12(self, features: torch.Tensor, threshold: float) -> torch.Tensor:
        """Boolean tensor `[B]`: True -> run 12L Fast Video Prefill; False -> run 30L Full Video Prefill."""
        return self.forward(features) <= float(threshold)


def save_wam_router(
    path,
    router: WAMDepthRouter,
    backbone_identity: str,
    config: dict,
    metrics: dict,
    video_gate: Optional[VideoFastGate] = None,
) -> None:
    from pathlib import Path
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "router_type": "wam-depth-router-v1",
        "backbone_identity": backbone_identity,
        "spec": {"input_dim": router.input_dim, "family": router.family, "width": router.width},
        "state_dict": {k: v.detach().cpu() for k, v in router.state_dict().items()},
        "video_gate_spec": (
            {"input_dim": video_gate.input_dim, "width": video_gate.width} if video_gate is not None else None
        ),
        "video_gate_state_dict": (
            {k: v.detach().cpu() for k, v in video_gate.state_dict().items()} if video_gate is not None else None
        ),
        "config": config,
        "metrics": metrics,
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_wam_router(
    path,
    device: str | torch.device = "cuda",
    expected_identity: Optional[str] = None,
) -> Tuple[WAMDepthRouter, Optional[VideoFastGate], dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if expected_identity is not None and payload.get("backbone_identity") not in (None, expected_identity):
        raise ValueError(
            f"Router backbone_identity ({payload.get('backbone_identity')}) != checkpoint ({expected_identity})"
        )
    router = WAMDepthRouter(**payload["spec"]).to(device).eval().requires_grad_(False)
    router.load_state_dict(payload["state_dict"], strict=True)
    video_gate = None
    if payload.get("video_gate_spec") and payload.get("video_gate_state_dict"):
        video_gate = VideoFastGate(**payload["video_gate_spec"]).to(device).eval().requires_grad_(False)
        video_gate.load_state_dict(payload["video_gate_state_dict"], strict=True)
    return router, video_gate, payload
