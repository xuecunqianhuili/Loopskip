"""Teacher-agreement oracle; this is not a success-rate oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from loopskip.data import TrajectoryDataset
from loopskip.flow.rectified_flow import flow_pair
from loopskip.models.depth_router import router_features
from loopskip.utils.runtime import load_model, to_device, seed_all, atomic_save


def checkpoint_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gear_errors(predictions, mask=None, gripper_weight=1.):
    teacher = predictions[6].float()
    weights = torch.ones_like(teacher) if mask is None else mask.expand_as(teacher).clone()
    last_dimension = (weights.sum(1) > 0).long().sum(-1).sub(1).clamp_min(0)
    dimension_weights = torch.ones(teacher.shape[0], teacher.shape[-1], device=teacher.device)
    dimension_weights.scatter_(1, last_dimension[:, None], gripper_weight)
    weights *= dimension_weights[:, None]
    return torch.stack([((predictions[g].float() - teacher).square() * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(1)
                        for g in range(7)], -1)


def choose_gears(errors, t, epsilon_start=.01, epsilon_end=.01, allowed=tuple(range(7))):
    if epsilon_start < 0 or epsilon_end < 0:
        raise ValueError("Oracle squared-error tolerances must be nonnegative")
    if not torch.isfinite(errors).all():
        raise FloatingPointError("Non-finite oracle errors")
    if not allowed or tuple(sorted(set(allowed))) != tuple(allowed):
        raise ValueError("allowed must be a sorted nonempty set of gear IDs")
    threshold = epsilon_start * (1 - t) + epsilon_end * t
    ids = torch.tensor(allowed, device=errors.device)
    valid = errors[:, ids] <= threshold[:, None]
    index = valid.long().argmax(-1)
    # Pure-skip may have no gear matching the deepest teacher; retain this flag.
    matched = valid.any(-1)
    index = torch.where(matched, index, torch.full_like(index, len(allowed) - 1))
    return ids[index], matched


class OraclePolicy:
    def __init__(self, epsilon_start=.01, epsilon_end=.01, allowed=tuple(range(7)), gripper_weight=1.):
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.allowed, self.gripper_weight = tuple(allowed), gripper_weight

    def __call__(self, model, h, c, t):
        predictions = model.loop_exits(h, c)
        predictions.update({g: model.forward_core_and_coda(h, c, g) for g in range(3)})
        errors = gear_errors(predictions, gripper_weight=self.gripper_weight)
        labels, _ = choose_gears(errors, t, self.epsilon_start, self.epsilon_end, self.allowed)
        g = int(labels.item())
        return predictions[g], g


@torch.inference_mode()
def extract(args):
    torch.set_num_threads(2)
    seed_all(args.seed)
    model, ckpt = load_model(args.checkpoint, args.device)
    dataset = TrajectoryDataset(ckpt["data_spec"], model.cfg, args.split, ckpt["stats"])
    if args.max_batches:
        indices = torch.linspace(0, len(dataset) - 1, min(len(dataset), args.max_batches * args.batch_size)).long().tolist()
        dataset = Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Oracle output exists; choose a fresh output directory")
    shards, total = [], 0
    for i, batch in enumerate(loader):
        if args.max_batches and i >= args.max_batches:
            break
        batch = to_device(batch, args.device)
        # Same noisy action and timestep for every gear and router variant.
        x, _, t = flow_pair(batch["actions"])
        h, c = model.prepare(x, t, batch["obs"])
        predictions = model.loop_exits(h, c)
        predictions.update({g: model.forward_core_and_coda(h, c, g) for g in range(3)})
        errors = gear_errors(predictions, batch["mask"], args.gripper_weight)
        labels, matched = choose_gears(errors, t, args.epsilon_start, args.epsilon_end)
        payload = {"features_2d": h.mean(1).cpu(),
                   "features_1d": router_features(model, batch["obs"], x, t, "1d").cpu(),
                   "proprio": batch["obs"]["proprio"].cpu(), "t": t.cpu(), "errors": errors.cpu(),
                   "labels": labels.cpu(), "matched": matched.cpu(), "trajectory": batch["trajectory"], "frame": batch["frame"].cpu()}
        name = f"shard_{i:06d}.pt"
        atomic_save(payload, out / name)
        shards.append({"path": name, "count": len(t)})
        total += len(t)
    metadata = {"checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": checkpoint_digest(args.checkpoint),
                "split": args.split, "seed": args.seed, "epsilon_start": args.epsilon_start, "epsilon_end": args.epsilon_end,
                "error_metric": "masked_mean_squared_velocity_error", "gripper_weight": args.gripper_weight,
                "model_config": ckpt["config"]["model"], "selection": "evenly_spaced" if args.max_batches else "all",
                "samples": total, "shards": shards}
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"output": str(out), "samples": total, "split": args.split}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epsilon-start", type=float, default=.01)
    p.add_argument("--epsilon-end", type=float, default=.01)
    p.add_argument("--gripper-weight", type=float, default=1.)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    extract(p.parse_args())


if __name__ == "__main__":
    main()

