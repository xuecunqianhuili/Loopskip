"""Stage 2 Offline Oracle Extraction, Target-Depth Calibration & Error-Predicting Router Training for LoopedWAM-Skip.

Usage:
  1. Extract offline 7-gear + fast12-video Oracle caches once:
       python -m loopskip.wam.stage2 --config configs/wam_libero/stage2_wam_router.yaml --operation extract
  2. Train all 4 router families (`joint`, `state`, `skip`, `loop`) + `VideoFastGate` from cached shards:
       python -m loopskip.wam.stage2 --config configs/wam_libero/stage2_wam_router.yaml --operation fit --family joint
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from loopskip.upstream import ensure_loopedwam_path

ensure_loopedwam_path()

from loopedwam.data.latents import LatentCache  # noqa: E402
from loopedwam.data.windows import Windows  # noqa: E402

from .model import ACTION_GEAR_DEPTHS, load_wam_skip  # noqa: E402
from .router import (  # noqa: E402
    ALLOWED_FAMILIES,
    VideoFastGate,
    WAMDepthRouter,
    encode_error_target,
    save_wam_router,
    wam_joint_features,
    wam_state_features,
    wam_video_gate_features,
)


def compute_wam_gear_errors(
    predictions: Dict[int, torch.Tensor],
    reference: torch.Tensor,
    action_is_pad: torch.Tensor,
    *,
    exec_prefix: int = 10,
    prefix_weight: float = 2.0,
    gripper_weight: float = 5.0,
) -> torch.Tensor:
    """Contact- & executed-prefix-weighted RMS velocity discrepancy `[B, 7]` against Gear-6 full30 reference.

    Normalizing by active weighted element count prevents trajectory-tail padding from shrinking errors
    on final placement/insertion frames.
    """
    ref = reference.float()
    b, h, a = ref.shape
    valid_t = (~action_is_pad.bool()).float()  # [B, H]
    step_w = torch.ones((1, h, 1), device=ref.device, dtype=torch.float32)
    step_w[:, :exec_prefix, :] = float(prefix_weight)

    dim_w = torch.ones((1, 1, a), device=ref.device, dtype=torch.float32)
    dim_w[:, :, -1] = float(gripper_weight)  # Last dim is gripper command on LIBERO/Robomimic

    weights = valid_t[:, :, None] * step_w * dim_w  # [B, H, A]
    denom = weights.sum(dim=(1, 2)).clamp_min(1.0)

    cols = []
    for g in range(7):
        diff_sq = (predictions[g].float() - ref).square()
        rms = ((diff_sq * weights).sum(dim=(1, 2)) / denom).sqrt()
        cols.append(rms)
    return torch.stack(cols, dim=1)  # [B, 7]


def choose_oracle_gears(
    errors: torch.Tensor,
    tau: torch.Tensor,
    contact: torch.Tensor,
    allowed_gears: torch.Tensor,
    epsilon: Sequence[float] = (0.08, 0.16),
    contact_weight: float = 25.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(local_indices [B] into allowed_gears, penalized_errors [B, len(allowed_gears)])`."""
    eps0, eps1 = float(epsilon[0]), float(epsilon[1])
    thresh = eps0 + tau.float().reshape(-1, 1) * (eps1 - eps0)
    penalty = 1.0 + float(contact_weight) * contact.float().reshape(-1, 1)
    penalized = errors.index_select(1, allowed_gears) * penalty
    valid = penalized <= thresh
    valid[:, -1] = True
    return valid.long().argmax(dim=1), penalized


def calibrate_epsilon_for_target_depth(
    shards_dir: Path,
    shard_files: Sequence[str],
    allowed_gears: Sequence[int],
    base_epsilon: Sequence[float],
    contact_weight: float,
    target_depth: float,
) -> List[float]:
    """Binary-search scale multiplier on `base_epsilon` so training-set Oracle hits `target_depth`."""
    gears_t = torch.tensor(list(allowed_gears), dtype=torch.long)
    depths_t = torch.tensor([ACTION_GEAR_DEPTHS[g] for g in allowed_gears], dtype=torch.float32)
    if not (depths_t.min().item() <= target_depth <= depths_t.max().item()):
        raise ValueError(f"target_depth={target_depth} outside allowed range [{depths_t.min()}, {depths_t.max()}]")

    ratios = []
    eps0, eps1 = float(base_epsilon[0]), float(base_epsilon[1])
    for fname in shard_files:
        data = torch.load(shards_dir / fname, map_location="cpu", weights_only=True)
        thresh = eps0 + data["tau"].float() * (eps1 - eps0)
        penalty = 1.0 + float(contact_weight) * data["contact"].float()
        ratios.append(data["errors"][:, gears_t] * ((penalty / thresh.clamp_min(1e-6))[:, None]))
    mat = torch.cat(ratios, dim=0)
    mat[:, -1] = 0.0

    low, high = 0.0, float(mat.max().item()) + 1e-5
    best_gap, best_scale = float("inf"), 1.0
    for _ in range(28):
        mid = 0.5 * (low + high)
        chosen_depth = float(depths_t[(mat <= mid).long().argmax(dim=1)].mean().item())
        if abs(chosen_depth - target_depth) < best_gap:
            best_gap, best_scale = abs(chosen_depth - target_depth), mid
        if chosen_depth > target_depth:
            low = mid
        else:
            high = mid
    return [round(eps0 * best_scale, 6), round(eps1 * best_scale, 6)]


def compute_window_contacts(windows: Windows, indices: Sequence[int]) -> torch.Tensor:
    """Compute observation gripper transition `||grip[t] - grip[t-1]||` without peeking into future actions."""
    vals = []
    for idx in indices:
        i = int(idx)
        ep_start = int(windows.ep_start[i])
        prev_i = max(ep_start, i - 1)
        g_now = windows.states[i, -2:]
        g_prev = windows.states[prev_i, -2:]
        vals.append(float(torch.linalg.vector_norm(g_now - g_prev).item()))
    return torch.tensor(vals, dtype=torch.float32)


@torch.inference_mode()
def extract_oracle_shards(cfg: dict, device: torch.device) -> dict:
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy, payload = load_wam_skip(cfg["checkpoint"], cfg["vae"], device=str(device), use_ema=True)
    backbone_id = payload.get("identity", str(Path(cfg["checkpoint"]).resolve()))
    windows = Windows(cfg["data"], cfg.get("text"))
    cache = LatentCache(cfg.get("latents") or Path(cfg["data"]) / "latents", len(windows), windows.latent_shape)

    # Episode-disjoint train / val split (90% / 10% by episode index)
    num_eps = len(windows.episode_starts)
    val_eps = set(range(max(1, num_eps - max(1, num_eps // 10)), num_eps))
    train_indices, val_indices = [], []
    for idx in range(len(windows)):
        (val_indices if int(windows.episode_of[idx]) in val_eps else train_indices).append(idx)

    rng = np.random.default_rng(seed)
    max_train = int(cfg.get("max_train_windows", 0))
    max_val = int(cfg.get("max_val_windows", 0))
    if max_train and len(train_indices) > max_train:
        train_indices = rng.choice(train_indices, size=max_train, replace=False).tolist()
    else:
        rng.shuffle(train_indices)
    if max_val and len(val_indices) > max_val:
        val_indices = rng.choice(val_indices, size=max_val, replace=False).tolist()

    out_dir = Path(cfg["output"])
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 32))
    shard_batches = int(cfg.get("shard_batches", 16))
    step_choices = tuple(cfg.get("steps_list", [2, 5, 10]))

    manifest_files: Dict[str, List[str]] = {"train": [], "valid": []}
    for split, split_indices in (("train", train_indices), ("valid", val_indices)):
        buf: List[dict] = []

        def flush_buf():
            if not buf:
                return
            fname = f"{split}_{len(manifest_files[split]):05d}.pt"
            merged = {k: torch.cat([r[k] for r in buf], dim=0).cpu() for k in buf[0]}
            torch.save(merged, shards_dir / fname)
            manifest_files[split].append(fname)
            buf.clear()

        num_batches = (len(split_indices) + batch_size - 1) // batch_size
        for b_idx in range(num_batches):
            chunk_idx = split_indices[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = windows.batch(chunk_idx)
            contacts = compute_window_contacts(windows, chunk_idx).to(device)
            sample = {
                "action": batch["action"].to(device),
                "proprio": batch["proprio"][:, None].to(device),
                "action_is_pad": batch["action_is_pad"].to(device),
                "context": batch["context"].to(device),
                "context_mask": batch["context_mask"].to(device),
                "first_frame_latents": cache.read(chunk_idx, frames=1).to(device),
            }
            n_steps = step_choices[b_idx % len(step_choices)]
            d_val = 1.0 / n_steps

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ctx, ctx_mask, full_k, full_v, attn = policy.prefill(sample, video_mode="full30")
                full_cache = (full_k, full_v, attn)
                cond = policy.conditioning(policy.student_action, ctx, ctx_mask)

                # Measure 12-layer Fast Video Prefill discrepancy at initial step
                _, _, fast_k, fast_v, _ = policy.prefill(sample, video_mode="fast12")
                fast_cache = (fast_k, fast_v, attn)

                z = torch.randn_like(sample["action"])
                times, deltas = policy.parent.infer_action_scheduler.build_inference_schedule(
                    n_steps, device, z.dtype, shift_override=1.0
                )
                vid_gate_feat = wam_video_gate_features(
                    sample["first_frame_latents"], sample["proprio"][:, 0], contacts
                )
                state_feat = wam_state_features(full_v[0], sample["proprio"][:, 0], contacts)

                for s_i, (t_native, delta) in enumerate(zip(times, deltas)):
                    tau = (t_native / 1000.0).expand(len(z))
                    nat_vec = t_native.expand(len(z))
                    x1, preds = policy.all_gears_at_step(
                        z, tau, cond, full_cache, d=d_val, video_mode="full30", native_timestep=nat_vec
                    )
                    err_7 = compute_wam_gear_errors(
                        preds,
                        preds[6],
                        sample["action_is_pad"],
                        exec_prefix=int(cfg.get("exec_prefix", 10)),
                        prefix_weight=float(cfg.get("prefix_weight", 2.0)),
                        gripper_weight=float(cfg.get("gripper_weight", 5.0)),
                    )
                    # Compare fast12 Gear-3 against full30 Gear-6 for VideoFastGate supervision
                    v_fast3 = policy.velocity(
                        z, tau, cond, fast_cache, teacher=False, gear=3, d=d_val,
                        video_mode="fast12", native_timestep=nat_vec,
                    )
                    fast_video_err = compute_wam_gear_errors(
                        {g: v_fast3 for g in range(7)},
                        preds[6],
                        sample["action_is_pad"],
                        exec_prefix=int(cfg.get("exec_prefix", 10)),
                        prefix_weight=float(cfg.get("prefix_weight", 2.0)),
                        gripper_weight=float(cfg.get("gripper_weight", 5.0)),
                    )[:, 3]

                    d_tensor = tau.new_full(tau.shape, d_val)
                    joint_feat = wam_joint_features(
                        x1, full_v[0], sample["proprio"][:, 0], tau, d_tensor, contacts,
                        exec_prefix=int(cfg.get("exec_prefix", 10)),
                    )
                    buf.append(
                        {
                            "joint": joint_feat.float(),
                            "state": state_feat.float(),
                            "video_gate": vid_gate_feat.float(),
                            "tau": tau.float(),
                            "step_d": d_tensor.float(),
                            "contact": contacts.float(),
                            "errors": err_7.float(),
                            "fast_video_err": fast_video_err.float(),
                        }
                    )
                    z = z + preds[6] * delta

            if (b_idx + 1) % shard_batches == 0:
                flush_buf()
        flush_buf()

    manifest = {
        "backbone_identity": backbone_id,
        "checkpoint": str(Path(cfg["checkpoint"]).resolve()),
        "files": manifest_files,
        "extract_config": cfg,
    }
    (out_dir / "labels_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"status": "extracted", "output": str(out_dir), "shards": {k: len(v) for k, v in manifest_files.items()}}), flush=True)
    return manifest


def fit_router_and_gate(cfg: dict, family: str, device: torch.device) -> Path:
    out_dir = Path(cfg["output"])
    manifest = json.loads((out_dir / "labels_manifest.json").read_text())
    shards_dir = out_dir / "shards"
    files = manifest["files"]

    first = torch.load(shards_dir / files["train"][0], map_location="cpu", weights_only=True)
    feat_key = "state" if family == "state" else "joint"
    router = WAMDepthRouter(first[feat_key].size(-1), family=family, width=int(cfg.get("width", 256))).to(device)
    video_gate = (
        VideoFastGate(first["video_gate"].size(-1), width=int(cfg.get("video_gate_width", 128))).to(device)
        if family == "joint"
        else None
    )

    epsilon = list(cfg.get("epsilon", [0.08, 0.16]))
    contact_weight = float(cfg.get("contact_weight", 25.0))
    if cfg.get("target_depth") is not None:
        epsilon = calibrate_epsilon_for_target_depth(
            shards_dir, files["train"], router.gears.cpu().tolist(), epsilon, contact_weight, float(cfg["target_depth"])
        )

    params = list(router.parameters()) + (list(video_gate.parameters()) if video_gate is not None else [])
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-4)
    batch_size = int(cfg.get("router_batch", 1024))
    epochs = int(cfg.get("epochs", 15))
    tag = str(cfg.get("tag", ""))
    name = f"{family}{tag}"
    log_path = out_dir / f"{name}_train.jsonl"
    best_loss = float("inf")
    save_path = out_dir / f"{name}.pt"

    for ep in range(1, epochs + 1):
        stats = {}
        for split in ("train", "valid"):
            training = split == "train"
            router.train(training)
            if video_gate is not None:
                video_gate.train(training)
            shard_names = list(files[split])
            if training:
                random.shuffle(shard_names)

            tot_reg, tot_ce, tot_vid, correct, count = 0.0, 0.0, 0.0, 0, 0
            hist = torch.zeros(7, dtype=torch.long)
            for fname in shard_names:
                rows = torch.load(shards_dir / fname, map_location="cpu", weights_only=True)
                x = rows[feat_key].to(device)
                tau = rows["tau"].to(device)
                contact = rows["contact"].to(device)
                err = rows["errors"].to(device)
                oracle_idx, penalized = choose_oracle_gears(
                    err, tau, contact, router.gears, epsilon=epsilon, contact_weight=contact_weight
                )
                target_log_err = encode_error_target(penalized)
                order = torch.randperm(len(x), device=device) if training else torch.arange(len(x), device=device)

                for idx in order.split(batch_size):
                    with torch.set_grad_enabled(training):
                        pred_err, logits = router(x[idx])
                        reg_loss = F.smooth_l1_loss(encode_error_target(pred_err), target_log_err[idx])
                        ce_loss = F.cross_entropy(logits, oracle_idx[idx])
                        loss = reg_loss + 0.5 * ce_loss
                        v_loss = torch.zeros((), device=device)
                        if video_gate is not None:
                            vg_in = rows["video_gate"].to(device)[idx]
                            vg_target = encode_error_target(
                                rows["fast_video_err"].to(device)[idx] * (1.0 + contact_weight * contact[idx])
                            )
                            vg_pred = video_gate(vg_in)
                            v_loss = F.smooth_l1_loss(encode_error_target(vg_pred), vg_target)
                            loss = loss + 0.5 * v_loss
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()

                    n = len(idx)
                    tot_reg += float(reg_loss.detach()) * n
                    tot_ce += float(ce_loss.detach()) * n
                    tot_vid += float(v_loss.detach()) * n
                    chosen_g = router.select_gear(
                        x[idx], tau[idx], decision_mode="error_threshold", epsilon=tuple(epsilon)
                    )
                    oracle_g = router.gears[oracle_idx[idx]]
                    correct += int((chosen_g == oracle_g).sum().item())
                    hist += torch.bincount(chosen_g.detach().cpu(), minlength=7)
                    count += n

            depths_vec = torch.tensor(ACTION_GEAR_DEPTHS, dtype=torch.float32)
            stats[split] = {
                "reg_loss": round(tot_reg / max(1, count), 6),
                "ce_loss": round(tot_ce / max(1, count), 6),
                "video_gate_loss": round(tot_vid / max(1, count), 6),
                "agreement_acc": round(correct / max(1, count), 4),
                "mean_selected_depth": round(float((hist.float() * depths_vec).sum() / max(1, count)), 2),
                "gear_histogram": hist.tolist(),
                "samples": count,
            }

        row = {"epoch": ep, "family": family, "epsilon": epsilon, **stats}
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

        val_score = stats["valid"]["reg_loss"] + 0.5 * stats["valid"]["ce_loss"]
        if val_score < best_loss:
            best_loss = val_score
            save_wam_router(
                save_path,
                router,
                manifest["backbone_identity"],
                dict(cfg, calibrated_epsilon=epsilon, family=family),
                row,
                video_gate=video_gate,
            )
    return save_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--operation", choices=("extract", "fit", "both"))
    p.add_argument("--family", choices=("joint", "state", "skip", "loop", "all"))
    p.add_argument("--target-depth", type=float)
    p.add_argument("--tag", type=str)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.operation:
        cfg["operation"] = args.operation
    if args.target_depth is not None:
        cfg["target_depth"] = args.target_depth
    if args.tag is not None:
        cfg["tag"] = args.tag

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    op = cfg.get("operation", "both")
    if op in ("extract", "both"):
        extract_oracle_shards(cfg, device)
    if op in ("fit", "both"):
        fam = args.family or cfg.get("family", "all")
        families = ("joint", "state", "skip", "loop") if fam == "all" else (fam,)
        for f_name in families:
            fit_router_and_gate(cfg, f_name, device)


if __name__ == "__main__":
    main()
