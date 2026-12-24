"""Unified 7-Gear Skip-and-Loop Action Expert + Fast/Slow Video Prefill on Pretrained LoopedWAM.

Virtual schedule of LoopedWAM (30 slots total):
  - Pre (3 blocks):        slots 0, 1, 2        -> physical blocks 0, 1, 2
  - Core Loop 1 (6 blocks): slots 3..8          -> physical blocks 3..8
  - Core Loop 2 (6 blocks): slots 9..14         -> physical blocks 3..8
  - Core Loop 3 (6 blocks): slots 15..20        -> physical blocks 3..8
  - Core Loop 4 (6 blocks): slots 21..26        -> physical blocks 3..8
  - Coda (3 blocks):       slots 27, 28, 29     -> physical blocks 9, 10, 11

Design invariants:
  1. Every action gear starts with slot 0 (`pre[0]`), modulated WITHOUT gear-specific embedding.
     Thus `slot 0` runs ONCE per denoising step as a shared multimodal Prelude, feeding the
     2D DepthRouter at zero extra compute before dispatching the compiled gear tail.
  2. Fast/Base Action Gears 0, 1, 2, 3 only read KV-cache slots within `VIDEO_FAST_SLOTS`
     (`{0, 1, 2, 21..29}`, 12 layers). Therefore, when the 1D Perception Gate selects
     `video_mode="fast12"` on free-space / simple PnP states, Video Prefill drops from
     30 layers -> 12 layers (2.5x prefill speedup) with zero missing KV cache slots and
     zero backprop required through the 470M frozen Video Expert.
"""
from __future__ import annotations

import copy
import random
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loopskip.upstream import ensure_loopedwam_path

ensure_loopedwam_path()

from loopedwam.models.elastic import (  # noqa: E402
    LOSS_WEIGHTS,
    StepCondition,
    _block,
    cache_text_kv,
    endpoint_losses,
    label_seed,
    teacher_target,
)
from loopedwam.models.loop_mot import LoopMoT  # noqa: E402
from loopedwam.models.loopedwam import (  # noqa: E402
    ACTION_HORIZON,
    ELASTIC_FORMATS,
    FORMATS,
    LoopedWAM,
    load_checkpoint,
    masked_action_loss,
)
from loopedwam.models.wan_video_dit import flash_attention, modulate, sinusoidal_embedding_1d  # noqa: E402


# 7 Nested Action Compute Gears: 3 Intra-Loop Skip gears (<1x) + 4 Looped gears (1x..4x)
ACTION_GEAR_SLOTS: Dict[int, Tuple[int, ...]] = {
    0: (0, 2, 27, 29),                                  # 4L:  Extreme Skip (2 Pre + 0 Core + 2 Coda)
    1: (0, 2, 23, 26, 27, 29),                          # 6L:  Fast PnP Skip (2 Pre + 2 Core + 2 Coda)
    2: (0, 1, 2, 22, 24, 26, 27, 28, 29),               # 9L:  Medium Skip (3 Pre + 3 Core + 3 Coda)
    3: (0, 1, 2, *range(21, 27), 27, 28, 29),           # 12L: 1x Base Loop (matches LoopedWAM-E K_a=1)
    4: (0, 1, 2, *range(15, 27), 27, 28, 29),           # 18L: 2x Loop      (matches LoopedWAM-E K_a=2)
    5: (0, 1, 2, *range(9, 27), 27, 28, 29),            # 24L: 3x Loop
    6: tuple(range(30)),                                # 30L: 4x Full Loop (matches LoopedWAM Teacher K_a=4)
}

ACTION_GEAR_DEPTHS: Tuple[int, ...] = tuple(len(ACTION_GEAR_SLOTS[g]) for g in range(7))
ACTION_GEAR_NAMES: Dict[int, str] = {
    0: "gear0_skip4L",
    1: "gear1_skip6L",
    2: "gear2_skip9L",
    3: "gear3_loop12L",
    4: "gear4_loop18L",
    5: "gear5_loop24L",
    6: "gear6_loop30L",
}

VIDEO_FULL_SLOTS: Tuple[int, ...] = tuple(range(30))
VIDEO_FAST_SLOTS: Tuple[int, ...] = (0, 1, 2, *range(21, 30))  # 12L 1x Video Prefill
FAST_COMPATIBLE_GEARS: Tuple[int, ...] = (0, 1, 2, 3)

# Verify KV-cache subset invariant at import time
for _g in FAST_COMPATIBLE_GEARS:
    assert set(ACTION_GEAR_SLOTS[_g]).issubset(set(VIDEO_FAST_SLOTS)), f"Gear {_g} violates VIDEO_FAST_SLOTS subset"
for _g in range(7):
    assert ACTION_GEAR_SLOTS[_g][0] == 0, f"Gear {_g} must start with shared Prelude slot 0"

# 7 gears x 3 step counts = 21 flat schedules for balanced training
WAM_SKIP_SCHEDULES: Dict[str, Tuple[int, int]] = {
    f"g{g}_n{n}": (g, n) for g in range(7) for n in (2, 5, 10)
}


def balanced_gear_step_sequence(seed: int, updates: int, names: Sequence[str] = tuple(WAM_SKIP_SCHEDULES)) -> List[str]:
    """Every block of len(names) consecutive optimizer updates visits every (gear, steps) budget once."""
    rng = random.Random(f"loopskip-wam-v1:{seed}:{','.join(names)}")
    seq: List[str] = []
    while len(seq) < updates:
        block = list(names)
        rng.shuffle(block)
        seq.extend(block)
    return seq[:updates]


class ZeroInitConditionTable(nn.Module):
    """Zero-initialized AdaLN modulation table [num_entries, 6, width] so student starts identical to teacher."""

    def __init__(self, num_entries: int, width: int = 512):
        super().__init__()
        self.num_entries = num_entries
        self.width = width
        self.table = nn.Parameter(torch.zeros(num_entries, 6, width))

    def forward(self, index: int | torch.Tensor) -> torch.Tensor:
        if isinstance(index, int):
            return self.table[index].unsqueeze(0)
        return self.table[index]


def dense_action_block(mot, block, x, freqs, tmod, context_mask, video_k, video_v, text_k, text_v):
    """The first frame and current actions are fully visible. Text contains padding."""
    io = mot._build_expert_attention_io(mot.mixtures["action"], block, x, freqs, tmod)
    # SDPA under BF16 autocast consumes BF16 keys. Cast only the action suffix
    # when the frozen video prefix has already been converted.
    action_k = io[1].to(video_k.dtype)
    mixed = flash_attention(io[0], torch.cat((video_k, action_k), 1), torch.cat((video_v, io[2]), 1), block.num_heads)
    x = block.gate(io[3], io[4], block.self_attn.o(mixed))
    ca = block.cross_attn
    q = ca.norm_q(ca.q(block.norm3(x)))
    x = x + ca.o(flash_attention(q, text_k, text_v, ca.num_heads, ctx_mask=context_mask.unsqueeze(1)))
    return block.gate(x, io[7], block.ffn(modulate(block.norm2(x), io[5], io[6])))


def prefill_video_cache_subset(
    mot: LoopMoT,
    video_tokens: torch.Tensor,
    video_freqs: torch.Tensor,
    video_t_mod: torch.Tensor,
    video_context: torch.Tensor,
    video_context_mask: torch.Tensor,
    video_attention_mask: Optional[torch.Tensor],
    slots: Sequence[int] = VIDEO_FULL_SLOTS,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    """Run clean observation through selected virtual layers (30L full or 12L fast) into a 30-slot KV list."""
    expert = mot.mixtures["video"]
    schedule = mot.virtual_schedule()
    x = video_tokens
    keys: List[Optional[torch.Tensor]] = [None] * len(schedule)
    values: List[Optional[torch.Tensor]] = [None] * len(schedule)
    for slot in slots:
        phys_idx = schedule[slot][1]
        block = expert.blocks[phys_idx]
        io = mot._build_expert_attention_io(expert, block, x, video_freqs, video_t_mod)
        mixed = (flash_attention(*io[:3], mot.num_heads) if video_attention_mask is None
                 else mot._mixed_attention(*io[:3], video_attention_mask))
        keys[slot] = io[1]
        values[slot] = io[2]
        x = mot._post(block, io, mixed, video_context, video_context_mask)
    return keys, values


class LoopedWAMSkip(nn.Module):
    """Frozen LoopedWAM teacher + 7-Gear Skip-and-Loop Student Action Expert + Fast/Slow Video Prefill."""

    def __init__(
        self,
        parent: LoopedWAM,
        *,
        action_horizon: int = ACTION_HORIZON,
        end_prefix: int = 10,
        gripper_loss: bool = True,
        enable_fast_video: bool = True,
        checkpoint_blocks: bool = False,
        checkpoint_above: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.parent = parent.requires_grad_(False).eval()
        self.action_horizon = int(action_horizon)
        self.end_prefix = int(end_prefix)
        if not 1 <= self.end_prefix <= self.action_horizon <= ACTION_HORIZON:
            raise ValueError("Expected 1 <= end_prefix <= action_horizon <= 32")
        self.gripper_loss = bool(gripper_loss)
        self.enable_fast_video = bool(enable_fast_video)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.checkpoint_above = int(checkpoint_above)
        self.dense_first_frame = False
        self.teacher_block = None
        self.teacher_graph = None
        self.compact_kv = False
        self.activation_budget = None
        self.keep_layers = 0

        action = copy.deepcopy(parent.action_expert).requires_grad_(True)
        width = action.hidden_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(label_seed(f"loopskip-wam-v1:step_condition:{seed}"))
            self.step_condition = StepCondition(width)
        # Gear-aware modulation: `gear_condition` modulates core/tail blocks, `coda_gear_condition`
        # specifically calibrates Coda (slots 27..29) against 4L-vs-30L activation norm shifts.
        self.gear_condition = ZeroInitConditionTable(7, width)
        self.coda_gear_condition = ZeroInitConditionTable(7, width)
        self.video_mode_condition = ZeroInitConditionTable(2, width)  # 0: full30, 1: fast12

        dev = parent.device
        self.step_condition.to(dev)
        self.gear_condition.to(dev)
        self.coda_gear_condition.to(dev)
        self.video_mode_condition.to(dev)
        self.student = LoopMoT({"video": parent.video_expert, "action": action})

    @property
    def student_action(self):
        return self.student.mixtures["action"]

    def train(self, mode: bool = True):
        super().train(mode)
        self.parent.eval()
        self.student.mixtures["video"].eval()
        return self

    def trainable_state_dict(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return {
            "student_action": {k: v.detach().cpu().clone() for k, v in self.student_action.state_dict().items()},
            "step_condition": {k: v.detach().cpu().clone() for k, v in self.step_condition.state_dict().items()},
            "gear_condition": {k: v.detach().cpu().clone() for k, v in self.gear_condition.state_dict().items()},
            "coda_gear_condition": {k: v.detach().cpu().clone() for k, v in self.coda_gear_condition.state_dict().items()},
            "video_mode_condition": {k: v.detach().cpu().clone() for k, v in self.video_mode_condition.state_dict().items()},
        }

    def load_trainable_state_dict(self, payload: dict) -> None:
        self.student_action.load_state_dict(payload["student_action"], strict=True)
        self.step_condition.load_state_dict(payload["step_condition"], strict=True)
        if "gear_condition" in payload:
            self.gear_condition.load_state_dict(payload["gear_condition"], strict=True)
        if "coda_gear_condition" in payload:
            self.coda_gear_condition.load_state_dict(payload["coda_gear_condition"], strict=True)
        if "video_mode_condition" in payload:
            self.video_mode_condition.load_state_dict(payload["video_mode_condition"], strict=True)

    def optimizer_groups(self, action_lr: float = 3e-5, cond_lr: float = 1e-3, weight_decay: float = 0.01):
        cond_params = (
            list(self.step_condition.parameters())
            + list(self.gear_condition.parameters())
            + list(self.coda_gear_condition.parameters())
            + list(self.video_mode_condition.parameters())
        )
        expert_params = list(self.student_action.parameters())
        return [
            dict(params=cond_params, lr=cond_lr, base_lr=cond_lr, weight_decay=0.0),
            dict(params=expert_params, lr=action_lr, base_lr=action_lr, weight_decay=weight_decay),
        ]

    @torch.no_grad()
    def prefill(self, sample: dict, video_mode: str = "full30", *, teacher: bool = False):
        """Encode first-frame video KV cache in either 30-layer full mode or 12-layer fast mode."""
        if video_mode not in ("full30", "fast12"):
            raise ValueError(f"Unknown video_mode {video_mode!r}; expected 'full30' or 'fast12'")
        parent = self.parent
        context, mask = parent._append_proprio_to_context(
            sample["context"], sample["context_mask"], sample["proprio"][:, 0]
        )
        latents = sample["first_frame_latents"]
        video = parent.video_expert.prepare(
            x=latents,
            timestep=latents.new_zeros(len(latents)),
            context=context,
            context_mask=mask,
            action=None,
            fuse_vae_embedding_in_latents=True,
        )
        n = video[0].shape[1]
        horizon = ACTION_HORIZON if teacher else self.action_horizon
        dense = self.dense_first_frame and n == video[9]
        attention = None if dense else parent._build_mot_attention_mask(n, horizon, video[9], latents.device)
        slots = VIDEO_FULL_SLOTS if video_mode == "full30" else VIDEO_FAST_SLOTS
        keys, values = prefill_video_cache_subset(
            parent.mot, video[0], video[5], video[2], video[3], video[4],
            None if dense else attention[:n, :n], slots=slots
        )
        if dense and self.compact_kv and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16:
            for slot in slots:
                keys[slot] = keys[slot].bfloat16()
                values[slot] = values[slot].bfloat16()
        return context, mask, keys, values, None if dense else attention[n:, :]

    def conditioning(self, expert, context: torch.Tensor, mask: torch.Tensor):
        embedded = expert.text_embedding(context)
        horizon = ACTION_HORIZON if expert is self.parent.action_expert else self.action_horizon
        return embedded, mask[:, None, :].expand(-1, horizon, -1), cache_text_kv(expert, embedded)

    def base_tmod(
        self,
        tau: torch.Tensor,
        *,
        teacher: bool = False,
        d: float = 0.0,
        video_mode: str = "full30",
        native_timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mot = self.parent.mot if teacher else self.student
        expert = mot.mixtures["action"]
        native_timestep = tau * 1000.0 if native_timestep is None else native_timestep
        t = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, native_timestep))
        tmod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
        if not teacher:
            v_idx = 1 if video_mode == "fast12" else 0
            tmod = tmod + self.step_condition(tau.new_full(tau.shape, d)) + self.video_mode_condition(v_idx).to(tmod)
        return tmod

    def _run_slot(self, mot, index, slot, x, freqs, tmod, context_mask, keys, values, mask, text_kv,
                  teacher, recompute):
        if mask is None:
            fn = self.teacher_block if teacher and self.teacher_block is not None else dense_action_block
            args = (mot, mot.mixtures["action"].blocks[index], x, freqs, tmod, context_mask,
                    keys[slot], values[slot], *text_kv[index])
        else:
            fn = partial(_block, mot, index, slot)
            args = (x, freqs, tmod, context_mask, keys, values, mask, text_kv)
        if recompute:
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def forward_prelude_slot0(
        self,
        z: torch.Tensor,
        tmod_base: torch.Tensor,
        conditioning,
        cache,
        *,
        teacher: bool = False,
    ) -> torch.Tensor:
        """Run shared Prelude `slot 0` (`pre[0]`) once; output feeds both the 2D Router and any gear tail."""
        mot = self.parent.mot if teacher else self.student
        expert = mot.mixtures["action"]
        _, ctx_mask, text_kv = conditioning
        keys, values, attn_mask = cache
        freqs = expert.get_freqs(z.shape[1])
        x0 = expert.action_encoder(z)
        use_ckpt = self.checkpoint_blocks and self.keep_layers == 0 and not teacher and torch.is_grad_enabled()
        return self._run_slot(mot, 0, 0, x0, freqs, tmod_base, ctx_mask, keys, values,
                              attn_mask, text_kv, teacher, use_ckpt)

    def forward_gear_tail(
        self,
        x_after_slot0: torch.Tensor,
        tmod_base: torch.Tensor,
        conditioning,
        cache,
        *,
        gear: int = 6,
        teacher: bool = False,
        token_hook=None,
    ) -> torch.Tensor:
        """Run remaining slots and project velocity [B, horizon, action_dim]."""
        if gear not in ACTION_GEAR_SLOTS:
            raise ValueError(f"gear must be in 0..6, got {gear}")
        mot = self.parent.mot if teacher else self.student
        expert = mot.mixtures["action"]
        _, ctx_mask, text_kv = conditioning
        keys, values, attn_mask = cache
        freqs = expert.get_freqs(x_after_slot0.shape[1])
        schedule = mot.virtual_schedule()

        if teacher:
            tmod_core = tmod_base
            tmod_coda = tmod_base
        else:
            g_mod = self.gear_condition(gear).to(tmod_base)
            tmod_core = tmod_base + g_mod
            tmod_coda = tmod_core + self.coda_gear_condition(gear).to(tmod_base)

        x = x_after_slot0
        use_ckpt = self.checkpoint_blocks and not teacher and torch.is_grad_enabled()
        for layer, slot in enumerate(ACTION_GEAR_SLOTS[gear][1:], 1):
            if keys[slot] is None:
                raise RuntimeError(f"Gear {gear} requested uncomputed video cache slot {slot}")
            phys_idx = schedule[slot][1]
            slot_tmod = tmod_coda if slot >= 27 else tmod_core
            x = self._run_slot(mot, phys_idx, slot, x, freqs, slot_tmod, ctx_mask, keys, values,
                               attn_mask, text_kv, teacher, use_ckpt and layer >= self.keep_layers)
        if token_hook is not None:
            x = token_hook(x)
        return expert.post(x)

    def velocity(
        self,
        z: torch.Tensor,
        tau: torch.Tensor,
        conditioning,
        cache,
        *,
        teacher: bool = False,
        gear: int = 6,
        d: float = 0.0,
        video_mode: str = "full30",
        native_timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tmod_base = self.base_tmod(
            tau, teacher=teacher, d=d, video_mode=video_mode, native_timestep=native_timestep
        )
        x1 = self.forward_prelude_slot0(z, tmod_base, conditioning, cache, teacher=teacher)
        return self.forward_gear_tail(x1, tmod_base, conditioning, cache, gear=6 if teacher else gear, teacher=teacher)

    @torch.no_grad()
    def all_gears_at_step(
        self,
        z: torch.Tensor,
        tau: torch.Tensor,
        conditioning,
        cache,
        *,
        d: float,
        video_mode: str = "full30",
        allowed_gears: Sequence[int] = tuple(range(7)),
        native_timestep: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Compute shared Prelude `slot 0` once, then evaluate all requested gears for Oracle labelling."""
        tmod_base = self.base_tmod(
            tau, teacher=False, d=d, video_mode=video_mode, native_timestep=native_timestep
        )
        x1 = self.forward_prelude_slot0(z, tmod_base, conditioning, cache, teacher=False)
        preds = {
            g: self.forward_gear_tail(x1, tmod_base, conditioning, cache, gear=g, teacher=False)
            for g in allowed_gears
        }
        return x1, preds

    def forward(
        self,
        sample: dict,
        gear: int,
        steps: int,
        noise: torch.Tensor,
        anchor_noise: torch.Tensor,
        anchor_tau: torch.Tensor,
        video_mode: Optional[str] = None,
    ):
        """Distillation loss for one `(gear in 0..6, steps N in {2, 5, 10})` setting."""
        if self.activation_budget is not None:
            self.keep_layers = self.activation_budget // steps
            self.checkpoint_blocks = ACTION_GEAR_DEPTHS[gear] > self.keep_layers
        elif self.checkpoint_above:
            self.checkpoint_blocks = ACTION_GEAR_DEPTHS[gear] * steps > self.checkpoint_above
        # Always compute 30-layer teacher trajectory on full30 video cache
        h = self.action_horizon
        context, mask, full_keys, full_values, attention = self.prefill(sample, video_mode="full30", teacher=True)
        teacher_cache = (full_keys, full_values, attention)
        # Video tokens precede actions. Only the teacher sees the remaining action tokens.
        video_tokens = full_keys[0].shape[1]
        full_cache = (full_keys, full_values, None if attention is None else attention[:h, :video_tokens + h])

        # When `enable_fast_video` is active and gear is in {0..3}, train half the updates on 12-layer fast video cache
        # (which is an exact slice of the 1-loop video forward pass).
        if video_mode is None:
            if self.enable_fast_video and gear in FAST_COMPATIBLE_GEARS and bool(int(anchor_tau[0].item() * 1000) % 2):
                video_mode = "fast12"
            else:
                video_mode = "full30"

        if video_mode == "fast12":
            _, _, fast_keys, fast_values, fast_attention = self.prefill(sample, video_mode="fast12")
            student_cache = (fast_keys, fast_values, fast_attention)
        else:
            student_cache = full_cache

        with torch.no_grad():
            teacher_condition = self.conditioning(self.parent.action_expert, context, mask)

        def teacher_fn(z_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            return self.velocity(z_in, t_in, teacher_condition, teacher_cache, teacher=True)

        if self.teacher_graph is not None and attention is None:
            teacher_fn = self.teacher_graph.bind(self, teacher_condition, teacher_cache, noise)

        student_condition = self.conditioning(self.student_action, context, mask)

        # Teacher 10-step reference trajectory from shared initial noise
        states, velocities, endpoint = [], [], noise.detach()
        grid = torch.linspace(1.0, 0.0, 11, device=noise.device, dtype=noise.dtype)
        with torch.no_grad():
            for j in range(10):
                states.append(endpoint)
                velocities.append(teacher_fn(endpoint, grid[j].expand(len(endpoint))))
                endpoint = endpoint + (grid[j + 1] - grid[j]) * velocities[-1]

        n = int(steps)
        z = noise[:, :h]
        pad = sample["action_is_pad"][:, :h]
        local = z.new_zeros(len(z))
        for j in range(n):
            if j <= n - 3:
                z = z.detach()  # backprop through final two macrosteps (same memory bound as LoopedWAM-E)
            tau, next_tau = 1.0 - j / n, 1.0 - (j + 1) / n
            start, stop = round(j * 10 / n), round((j + 1) * 10 / n)
            current_tau = grid[start].expand(len(z))
            if j == 0:
                target = (
                    velocities[0]
                    if stop == 1
                    else ((states[stop] - noise.detach()) / (grid[stop] - grid[start])).detach()
                )
            else:
                # Lift the student's current prefix to the teacher's native 32-token trajectory.
                teacher_z = z if h == ACTION_HORIZON else torch.cat((z.detach(), states[start][:, h:]), dim=1)
                target = teacher_target(teacher_fn, teacher_z, tau, next_tau)
            v = self.velocity(
                z, current_tau, student_condition, student_cache,
                teacher=False, gear=gear, d=1.0 / n, video_mode=video_mode,
            )
            local = local + masked_action_loss(v, target[:, :h], pad) / n
            z = z + (grid[stop] - grid[start]) * v

        end, grip = endpoint_losses(
            z, endpoint, sample["action_scale"], sample["action_offset"],
            prefix=self.end_prefix, gripper=self.gripper_loss,
        )

        # Native full-depth (Gear 6, full30, d=0) flow-matching anchor locks System-2 ceiling
        clean = sample["action"][:, :h]
        anchor_noise = anchor_noise[:, :h]
        noisy = anchor_tau[:, None, None] * anchor_noise + (1.0 - anchor_tau[:, None, None]) * clean
        if self.activation_budget is not None:
            self.checkpoint_blocks = self.activation_budget == 0
        v_anchor = self.velocity(
            noisy, anchor_tau, student_condition, full_cache,
            teacher=False, gear=6, d=0.0, video_mode="full30",
        )
        anchor = masked_action_loss(v_anchor, anchor_noise - clean, pad)
        anchor = anchor * self.parent.train_action_scheduler.training_weight(anchor_tau * 1000.0)

        components = dict(local=local, end=end, grip=grip, anchor=anchor)
        loss = sum(LOSS_WEIGHTS[key] * value for key, value in components.items())
        valid = sample["sample_valid"].to(loss)
        logs = {key: (value.detach() * valid).sum() for key, value in components.items()}
        return (loss * valid).sum(), logs


def load_wam_skip(path, vae_path, *, device: str = "cuda", use_ema: bool = True) -> Tuple[LoopedWAMSkip, dict]:
    """Load a trained LoopedWAMSkip checkpoint (or initialize from a LoopedWAM / LoopedWAM-E checkpoint)."""
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    parent, _ = load_checkpoint(path, vae_path, device=device)
    cfg = payload.get("loopskip_config", payload.get("transport_config", {}))
    policy = LoopedWAMSkip(
        parent,
        action_horizon=cfg.get("action_horizon", ACTION_HORIZON),
        end_prefix=cfg.get("end_prefix", 10),
        gripper_loss=cfg.get("gripper_loss", True),
        enable_fast_video=cfg.get("enable_fast_video", True),
    ).to(device)
    state_source = payload.get("ema_trainable") if (use_ema and "ema_trainable" in payload) else payload
    if "student_action" in state_source:
        policy.load_trainable_state_dict(state_source)
    return policy.eval().requires_grad_(False), payload


def wam_skip_payload(
    policy: LoopedWAMSkip,
    teacher_payload: dict,
    benchmark: str,
    step: int,
    config: dict,
    training_state: dict,
    ema_trainable: Optional[dict] = None,
) -> dict:
    """Self-contained checkpoint compatible with LoopedWAM loader + LoopSkip 7-gear/EMA metadata."""
    config = dict(config, action_horizon=policy.action_horizon, end_prefix=policy.end_prefix)
    trainable = policy.trainable_state_dict()
    export_action = ema_trainable["student_action"] if ema_trainable is not None else trainable["student_action"]
    mot = dict(teacher_payload["mot"])
    for k, v in export_action.items():
        mot["mixtures.action." + k] = v
    payload = {
        k: v for k, v in teacher_payload.items()
        if k not in ("mot", "optimizer", "training_state", "step")
    }
    payload.update(
        format_version=ELASTIC_FORMATS[benchmark],
        loopskip_version="wam-loopskip-7gear-v1",
        mot=mot,
        step=step,
        loopskip_config=config,
        transport_config=config,
        **trainable,
        ema_trainable=ema_trainable,
        action_gear_depths=list(ACTION_GEAR_DEPTHS),
        action_gear_slots={g: list(s) for g, s in ACTION_GEAR_SLOTS.items()},
        video_fast_slots=list(VIDEO_FAST_SLOTS),
        training_state=training_state,
    )
    if ELASTIC_FORMATS[benchmark] != FORMATS[benchmark]:
        payload["base_format_version"] = FORMATS[benchmark]
    return payload
