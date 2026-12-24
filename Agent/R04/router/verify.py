"""CPU checks on the immutable 05 protocol and the new artifacts."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from common import HERE, WORK, OLD, check, read, sha, IDENTITY
from extract import split_windows
from loopskip.wam import stage2
from loopskip.wam.model import ACTION_GEAR_DEPTHS, ACTION_GEAR_SLOTS, VIDEO_FAST_SLOTS
from loopskip.wam.router import load_wam_router

TOTAL = {"train": 136000, "valid": 16912}


def protocol():
    check(Path(stage2.__file__).resolve() == WORK / "loopskip/wam/stage2.py", "Wrong Stage 2 module")
    files = [HERE / n for n in ("common.py", "run.sh", "phase3.py", "extract.py", "verify.py", "stage2.05.yaml.ref")]
    check(sha(files[-1]) == sha(OLD / "config/stage2.yaml") ==
          "26eb9ec0657a8ee9f53776855995b34891d83c2ef12e573dea52e17438b37129", "05 Stage 2 configuration")
    for f in ["stage2.py", "model.py", "router.py", "observations.py", "training_log.py"]:
        copy = WORK / "loopskip/wam" / f
        check(sha(copy) == sha(OLD / "source/wam" / f), f"05 code mismatch in {f}")
        files.append(copy)
    cfg = yaml.safe_load((HERE / "stage2.05.yaml.ref").read_text())
    files += [WORK / cfg["data"] / n for n in ["windows.npz", "dataset_stats.json", "prompts.json",
                                               "observations/metadata.json", "observations/valid.uint8"]]
    files += [WORK / "scripts/wam_libero/accelerated_env.sh", WORK / "loopskip/upstream.py"]
    files += sorted((WORK / "third_git/LoopedWAM/src/loopedwam").rglob("*.py"))
    return cfg, dict(python=sys.executable, torch=str(torch.__version__), cuda=torch.version.cuda,
                     numpy=np.__version__, sha256={str(p.relative_to(HERE.parent)): sha(p) for p in files})


def check_ema(path, epoch=10):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    training = saved["training_state"]
    check(saved["step"] == training["update"] == epoch * 2170 and training["epoch"] == epoch, "EMA update")
    check(saved["identity"] == training["identity"] and saved.get("source_identity", saved["identity"]) == IDENTITY,
          "Backbone provenance")
    cfg = saved["loopskip_config"]
    check((cfg["action_horizon"], cfg["end_prefix"]) == (32, 10) and cfg["enable_fast_video"], "EMA config")
    check(saved["action_gear_depths"] == list(ACTION_GEAR_DEPTHS) and
          saved["action_gear_slots"] == {i: list(v) for i, v in ACTION_GEAR_SLOTS.items()} and
          saved["video_fast_slots"] == list(VIDEO_FAST_SLOTS), "EMA gear slots")
    ema = saved["ema_trainable"]
    check(set(ema) == {"student_action", "step_condition", "gear_condition", "coda_gear_condition",
                       "video_mode_condition"}, "EMA keys")
    for m, state in ema.items():
        check(state and state.keys() == saved[m].keys(), m)
        for k, tensor in state.items():
            check(tensor.shape == saved[m][k].shape and tensor.dtype == torch.float32 and
                  torch.isfinite(tensor).all(), f"EMA tensor {m}.{k}")
            if m == "student_action":
                check(torch.equal(tensor, saved["mot"]["mixtures.action." + k]), "EMA action export")
    return saved["identity"]


def schedule(cfg):
    windows = stage2.Windows(cfg["data"])
    check(stage2.observation_cache(cfg, windows).complete(), "Incomplete first-frame cache")
    val_eps, train, valid = split_windows(windows, cfg)
    check(len(train) == len(set(train)) == 24000 and len(valid) == len(set(valid)) == 3000, "Window counts")
    check(set(windows.episode_of[train]).isdisjoint(val_eps) and
          set(windows.episode_of[valid]) <= val_eps, "Episode separation")
    check(len(set(windows.prompt_id[train])) == len(set(windows.prompt_id[valid])) == 40, "Task coverage")
    steps = cfg["steps_list"]
    b, per = cfg["batch_size"], cfg["shard_batches"]
    split_files, plan, index_hashes = {}, {}, {}
    for split, ids in (("train", train), ("valid", valid)):
        split_files[split] = []
        index_hashes[split] = hashlib.sha256(np.array(ids, dtype="<i8").tobytes()).hexdigest()
        for i in range(0, len(ids), b):
            n = steps[(i // b) % len(steps)]
            chunk = ids[i:i+b]
            name = f"{split}_{i//(b*per):05d}.pt"
            if name not in plan:
                plan[name] = []
                split_files[split].append(name)
            contact = stage2.compute_window_contacts(windows, chunk)
            for j in range(n):
                plan[name].append(torch.stack([contact, torch.full_like(contact, 1/n),
                                               torch.full_like(contact, 1-j/n)], dim=1))
    plan = {name: torch.cat(blocks) for name, blocks in plan.items()}
    check({s: sum(len(plan[n]) for n in files) for s, files in split_files.items()} == TOTAL, "Schedule totals")
    return dict(validation_episodes=sorted(val_eps), files=split_files), plan, index_hashes


def check_shard(path, planned):
    content = torch.load(path, weights_only=True, map_location="cpu")
    schema = dict(joint=(2571,), state=(1545,), video_gate=(73,), tau=(), step_d=(), contact=(),
                  errors=(7,), fast_video_err=())
    check(set(content) == set(schema), path)
    for k, shape in schema.items():
        x = content[k]
        check(x.shape == (len(planned), *shape) and x.dtype == torch.float32 and torch.isfinite(x).all(),
              f"{path.name}: {k}")
    check(torch.equal(content["contact"], planned[:, 0]) and torch.equal(content["step_d"], planned[:, 1])
          and torch.allclose(content["tau"], planned[:, 2], atol=1e-6, rtol=0), f"{path.name} step sequence")
    check((content["errors"] >= 0).all() and (content["fast_video_err"] >= 0).all()
          and (content["errors"][:, 6] == 0).all(), f"{path.name} errors")


def check_fit(root, cfg, identity):
    lines = (root / "joint_train.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    check([r["epoch"] for r in rows] == list(range(1, cfg["epochs"] + 1)), "Incomplete router log")
    for row in rows:
        check(row["family"] == "joint" and row["label_mode"] == "target_depth", "Router protocol")
        for s, count in TOTAL.items():
            check(row[s]["samples"] == sum(row[s]["gear_histogram"]) == count, "Fit samples")
            check(all(math.isfinite(row[s][m]) for m in ("reg_loss", "ce_loss", "video_gate_loss")),
                  "Nonfinite training metric")
    best = min(rows, key=lambda r: r["valid"]["reg_loss"] + 0.5 * r["valid"]["ce_loss"])
    joint, gate, ck = load_wam_router(root / "joint.pt", device="cpu", expected_identity=identity)
    check(ck["metrics"] == best and ck["backbone_identity"] == identity, "Selected epoch / EMA")
    check(ck["config"] == dict(cfg, operation="fit", label_mode="target_depth",
                               calibrated_epsilon=best["epsilon"]), "Router config")
    check(ck["spec"] == dict(input_dim=2571, family="joint", width=256)
          and ck["video_gate_spec"] == dict(input_dim=73, width=128), "Router architecture")
    check(gate is not None and joint.gears.tolist() == list(range(7)) and
          all(torch.isfinite(t).all() for m in [joint, gate] for t in m.parameters()), "Weights")
    return dict(joint_sha256=sha(root/"joint.pt"), best_epoch=best["epoch"], calibrated_epsilon=best["epsilon"],
                metrics=best, spec=ck["spec"], video_gate_spec=ck["video_gate_spec"])


def audit():
    """Read-only CPU compatibility check against old products, never run extraction or fitting."""
    cfg, info = protocol()
    old = Path(cfg["output"])
    checkpoint = Path(cfg["checkpoint"])
    identity = check_ema(checkpoint, 2)
    template, plan, index_hashes = schedule(cfg)
    expected = dict(**template, checkpoint=str(checkpoint), backbone_identity=identity,
                    extract_config=dict(cfg, operation="extract"))
    check(read(old / "labels_manifest.json") == expected, "05 labels_manifest mismatch")
    for name, blocks in plan.items():
        check_shard(old / "shards" / name, blocks)
    return {**info, "checkpoint": str(checkpoint), "identity": identity, "type": "05_CPU_read_only",
            "validation_episodes": len(template["validation_episodes"]), "samples": TOTAL,
            "window_index_sha256": index_hashes, "shards": len(plan), **check_fit(old, cfg, identity)}
