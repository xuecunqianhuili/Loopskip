"""Lazy multi-task HDF5 chunks, trajectory splits and train-only normalization."""
import hashlib
import json
import os
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
import yaml


def load_manifest(path):
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text())
    for task in spec["tasks"]:
        task["path"] = str((path.parent / os.path.expandvars(task["path"])).resolve())
        if "language_path" in task:
            task["language"] = np.load(path.parent / task["language_path"]).astype(np.float32).tolist()
    return spec


def is_validation(task, demo, seed, fraction):
    key = f"{seed}:{task}:{demo}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) / 2**32 < fraction


def _pad(array, dim):
    if array.shape[-1] > dim:
        raise ValueError(f"Input dimension {array.shape[-1]} exceeds configured {dim}; never truncate silently")
    return np.pad(array, [(0, 0)] * (array.ndim - 1) + [(0, dim - array.shape[-1])])


class TrajectoryDataset(Dataset):
    def __init__(self, spec, cfg, split="train", stats=None):
        self.spec, self.cfg, self.split = spec, cfg, split
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        self.proprio_keys = spec["proprio_keys"]
        self.image_keys = spec.get("image_keys", [])
        if len(self.image_keys) != cfg.num_views:
            raise ValueError("model.num_views must equal manifest image_keys count")
        self.episodes, ends = [], []
        self._handles, self._pid = {}, os.getpid()
        counts = {"train": 0, "val": 0}
        moments = {k: [np.zeros(d), np.zeros(d), np.zeros(d)] for k, d in [("action", cfg.action_dim), ("proprio", cfg.proprio_dim)]}
        for task_id, task in enumerate(spec["tasks"]):
            if task_id >= cfg.num_tasks:
                raise ValueError("More manifest tasks than model.num_tasks")
            if cfg.language_dim and len(task.get("language", [])) != cfg.language_dim:
                raise ValueError(f"{task['name']}: supply cached language embedding of dimension {cfg.language_dim}")
            with h5py.File(task["path"], "r") as f:
                demos = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))
                explicit = task.get("splits")
                if explicit and set(explicit["train"]) & set(explicit["val"]):
                    raise ValueError("Train/validation demos overlap")
                for demo in demos:
                    if explicit:
                        which = "train" if demo in explicit["train"] else "val" if demo in explicit["val"] else None
                    else:
                        which = "val" if is_validation(task["name"], demo, spec.get("split_seed", 0), spec.get("val_fraction", .1)) else "train"
                    if which is None:
                        continue
                    counts[which] += 1
                    group = f["data"][demo]
                    n, ad = group["actions"].shape
                    if n < 1 or ad > cfg.action_dim:
                        raise ValueError(f"Bad actions shape in {task['name']}/{demo}")
                    pd = sum(int(np.prod(group["obs"][key].shape[1:])) for key in self.proprio_keys)
                    if pd > cfg.proprio_dim:
                        raise ValueError(f"{task['name']} needs proprio_dim >= {pd}")
                    if which == "train" and stats is None:
                        # Stream long demos to bound peak host memory.
                        for start in range(0, n, 4096):
                            stop = min(n, start + 4096)
                            arrays = {"action": np.asarray(group["actions"][start:stop], dtype=np.float64),
                                      "proprio": np.concatenate([group["obs"][k][start:stop].reshape(stop - start, -1) for k in self.proprio_keys], -1)}
                            for key, values in arrays.items():
                                if not np.isfinite(values).all():
                                    raise ValueError(f"Non-finite {key} in {task['name']}/{demo}")
                                dim = values.shape[-1]
                                moments[key][0][:dim] += values.sum(0)
                                moments[key][1][:dim] += (values**2).sum(0)
                                moments[key][2][:dim] += values.shape[0]
                    if which == split:
                        self.episodes.append((task_id, demo, n, ad, pd))
                        ends.append(n + (ends[-1] if ends else 0))
        if not ends:
            raise ValueError(f"No {split} trajectories. Supply explicit task.splits or adjust split_seed/val_fraction.")
        self.ends = np.array(ends)
        self.split_counts = counts
        if stats is None:
            if split != "train":
                raise ValueError("Validation must reuse training statistics")
            self.stats = {}
            for key, (total, sq, count) in moments.items():
                count = count.clip(1)
                mean = total / count
                std = np.sqrt(np.maximum(sq / count - mean**2, 1e-6))
                self.stats[key] = {"mean": mean.tolist(), "std": std.tolist()}
        else:
            self.stats = stats

    def __len__(self):
        return int(self.ends[-1])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def _file(self, path):
        if self._pid != os.getpid():
            self._handles = {}
            self._pid = os.getpid()
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def normalize(self, key, values):
        return (values - np.asarray(self.stats[key]["mean"], np.float32)) / np.asarray(self.stats[key]["std"], np.float32)

    def __getitem__(self, index):
        ei = int(np.searchsorted(self.ends, index, side="right"))
        task_id, demo, n, ad, pd = self.episodes[ei]
        start = int(index - (self.ends[ei - 1] if ei else 0))
        task = self.spec["tasks"][task_id]
        group = self._file(task["path"])["data"][demo]
        count = min(self.cfg.horizon, n - start)
        values = np.asarray(group["actions"][start:start + count], np.float32)
        values = np.concatenate([values, np.repeat(values[-1:], self.cfg.horizon - count, axis=0)])
        actions = self.normalize("action", _pad(values, self.cfg.action_dim))
        actions[:, ad:] = 0
        mask = np.zeros_like(actions)
        mask[:count, :ad] = 1
        proprio = np.concatenate([np.asarray(group["obs"][k][start]).reshape(-1) for k in self.proprio_keys]).astype(np.float32)
        proprio = self.normalize("proprio", _pad(proprio, self.cfg.proprio_dim))
        proprio[pd:] = 0
        obs = {"proprio": torch.from_numpy(proprio), "task_id": torch.tensor(task_id, dtype=torch.long)}
        if self.cfg.language_dim:
            obs["language"] = torch.tensor(task["language"], dtype=torch.float32)
        if self.image_keys:
            views = []
            for key in self.image_keys:
                image = torch.from_numpy(np.asarray(group["obs"][key][start]).copy())
                if image.shape[-1] == 3:
                    image = image.permute(2, 0, 1)
                if image.shape[0] != 3:
                    raise ValueError("Expected RGB images in CHW or HWC layout")
                image = image.float() / 255 if image.dtype == torch.uint8 else image.float()
                views.append(F.interpolate(image[None], size=(self.spec.get("image_size", 84),) * 2, mode="bilinear", align_corners=False)[0])
            obs["images"] = torch.stack(views)
        return {"obs": obs, "actions": torch.from_numpy(actions), "mask": torch.from_numpy(mask),
                "trajectory": f"{task_id}/{demo}", "frame": start, "task_id": task_id}


def denormalize_actions(actions, stats):
    mean = actions.new_tensor(stats["action"]["mean"])
    std = actions.new_tensor(stats["action"]["std"])
    return actions * std + mean

