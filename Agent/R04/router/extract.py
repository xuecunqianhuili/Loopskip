"""05 extract_oracle_shards with whole-shard dispatch. See extract.diff."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from common import check, write_json, sha
from loopskip.wam.stage2 import (
    Windows, observation_cache, load_wam_skip, compute_window_contacts,
    compute_wam_gear_errors, wam_video_gate_features, wam_state_features, wam_joint_features,
)

def split_windows(windows, cfg):
    seed = int(cfg["seed"])
    # The upstream index is ordered by suite and task. Hold out entire episodes
    # per instruction so validation covers all 40 tasks instead of only LIBERO-10.
    rng = np.random.default_rng(seed)
    prompts = windows.prompt_id[windows.episode_starts]
    val_eps = set()
    for task in np.unique(prompts):
        group = np.flatnonzero(prompts == task)
        if len(group) >= 2:
            val_eps.update(rng.choice(group, size=max(1, len(group) // 10), replace=False).tolist())
    train_indices, val_indices = [], []
    for idx in range(len(windows)):
        (val_indices if int(windows.episode_of[idx]) in val_eps else train_indices).append(idx)

    max_train = int(cfg.get("max_train_windows", 0))
    max_val = int(cfg.get("max_val_windows", 0))
    if max_train and len(train_indices) > max_train:
        train_indices = rng.choice(train_indices, size=max_train, replace=False).tolist()
    else:
        rng.shuffle(train_indices)
    if max_val and len(val_indices) > max_val:
        val_indices = rng.choice(val_indices, size=max_val, replace=False).tolist()

    return val_eps, train_indices, val_indices


@torch.inference_mode()
def extract_oracle_shards(cfg, device, assigned, binding_sha):
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy, payload = load_wam_skip(cfg["checkpoint"], cfg["vae"], device=str(device), use_ema=True)
    if (cfg.get("action_horizon", 32), cfg.get("exec_prefix", 10)) != (policy.action_horizon, policy.end_prefix):
        raise ValueError("Router and student prediction/execution horizons must match")
    backbone_id = payload.get("identity", str(Path(cfg["checkpoint"]).resolve()))
    windows = Windows(cfg["data"], cfg.get("text"))
    cache = observation_cache(cfg, windows)

    val_eps, train_indices, val_indices = split_windows(windows, cfg)
    # The original model constructor also seeds RNG. Start the stream *after* load.
    state = torch.cuda.get_rng_state()
    trace = hashlib.sha256(state.numpy().tobytes())
    prefixes = {}

    out_dir = Path(cfg["output"])
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 32))
    shard_batches = int(cfg.get("shard_batches", 16))
    step_choices = tuple(cfg.get("steps_list", [2, 5, 10]))

    for split, split_indices in (("train", train_indices), ("valid", val_indices)):
        buf = []
        num_batches = (len(split_indices) + batch_size - 1) // batch_size
        for b_idx in range(num_batches):
            chunk_idx = split_indices[b_idx * batch_size : (b_idx + 1) * batch_size]
            fname = f"{split}_{b_idx // shard_batches:05d}.pt"
            shape = (len(chunk_idx), policy.action_horizon, windows.action_dim)
            if fname not in assigned:
                # Advance exactly the single-GPU random stream without running the model.
                torch.randn_like(torch.empty(shape, dtype=torch.float32, device=device))
                state = torch.cuda.get_rng_state()
                trace.update(state.numpy().tobytes())
                prefixes[fname] = trace.hexdigest()
                continue
            batch = windows.batch(chunk_idx)
            contacts = compute_window_contacts(windows, chunk_idx).to(device)
            sample = {
                "action": batch["action"][:, :policy.action_horizon].to(device),
                "proprio": batch["proprio"][:, None].to(device),
                "action_is_pad": batch["action_is_pad"][:, :policy.action_horizon].to(device),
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

                check(sample["action"].shape == shape and sample["action"].dtype == torch.float32
                      and sample["action"].is_contiguous(), "Unexpected action noise layout")
                check(torch.equal(torch.cuda.get_rng_state(), state), "RNG changed before noise")
                z = torch.randn_like(sample["action"])
                state = torch.cuda.get_rng_state()
                trace.update(state.numpy().tobytes())
                prefixes[fname] = trace.hexdigest()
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
                        {3: v_fast3},
                        preds[6],
                        sample["action_is_pad"],
                        exec_prefix=int(cfg.get("exec_prefix", 10)),
                        prefix_weight=float(cfg.get("prefix_weight", 2.0)),
                        gripper_weight=float(cfg.get("gripper_weight", 5.0)),
                        gears=(3,),
                    )[:, 0]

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

            # Do not hold two batches of 30+12 KV slots during the next prefill.
            del full_k, full_v, full_cache, fast_k, fast_v, fast_cache, cond, ctx, ctx_mask, sample
            check(torch.equal(torch.cuda.get_rng_state(), state), "Unexpected RNG during denoising")
            if (b_idx + 1) % shard_batches == 0 or b_idx + 1 == num_batches:
                merged = {k: torch.cat([r[k] for r in buf], dim=0).cpu() for k in buf[0]}
                check(all(torch.isfinite(v).all() for v in merged.values()), f"Nonfinite {fname}")
                tmp = shards_dir / f".{fname}.{os.getpid()}.tmp"
                target = shards_dir / fname
                torch.save(merged, tmp)
                tmp.replace(target)
                write_json(target.with_suffix(".json"), dict(
                    binding_sha256=binding_sha, sha256=sha(target), rng_prefix=trace.hexdigest(),
                    rows=len(merged["tau"]), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                ))
                buf.clear()
                print(f"Oracle {split} {b_idx+1}/{num_batches} {fname}", flush=True)
    return dict(rng_trace=trace.hexdigest(), prefixes=prefixes,
                validation_episodes=sorted(val_eps), identity=backbone_id, files=sorted(assigned))
