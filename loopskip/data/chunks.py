import bisect
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset

from loopskip.upstream import Normalizer
from . import libero_datamodule, robomimic_datamodule


def split_demos(handle):
    demos = sorted(handle["data"], key=lambda name: int(name.split("_")[-1]))
    if "mask/train" in handle and "mask/valid" in handle:
        train, valid = (list(handle[f"mask/{split}"].asstr()[:]) for split in ("train", "valid"))
    else:
        boundary = max(1, len(demos) // 10)
        train, valid = demos[:-boundary], demos[-boundary:]
    if not train or not valid or set(train).intersection(valid):
        raise ValueError(f"Invalid trajectory split in {handle.filename}")
    return {"train": train, "valid": valid}


def vector(obs, task):
    return np.concatenate([np.asarray(obs[key], dtype=np.float32) for key in task["keys"]], axis=-1)


def statistics(values):
    data = torch.cat(values)
    if not torch.isfinite(data).all():
        raise ValueError("Non-finite data")
    return {"min": data.amin(0), "max": data.amax(0)}


def describe(data):
    if data["benchmark"] == "libero":
        tasks = libero_datamodule.tasks(data["suites"], data["tasks"])
    elif data["benchmark"] == "robomimic":
        tasks = robomimic_datamodule.tasks(data["tasks"], data["rgb"])
    else:
        raise ValueError(data["benchmark"])
    vocab = sorted({word for task in tasks for word in task["language"].split()})
    words = max(len(task["language"].split()) for task in tasks)
    for task in tasks:
        ids = [vocab.index(word) + 1 for word in task["language"].split()]
        task["words"] = ids + [0] * (words - len(ids))
        with h5py.File(Path(data["root"]) / task["file"], "r") as handle:
            task["split"] = split_demos(handle)
            if task["suite"] == "robomimic":
                task["environment"] = json.loads(handle["data"].attrs["env_args"])
            else:
                convention = handle["data"].attrs.get("macros_image_convention", "opengl")
                if convention not in ("opengl", b"opengl"):
                    raise ValueError(f"Expected original OpenGL orientation in {task['file']}")
            states, actions = [], []
            for demo in task["split"]["train"]:
                group = handle["data"][demo]
                states.append(torch.from_numpy(vector(group["obs"], task)))
                actions.append(torch.from_numpy(group["actions"][:].astype("float32")))
                if len(states[-1]) != len(actions[-1]):
                    raise ValueError(f"Misaligned observations in {task['file']}/{demo}")
                for camera in task["cameras"]:
                    task["resolution"] = group["obs"][camera].shape[1]
            task["state"] = statistics(states)
            task["action"] = statistics(actions)
    shape = dict(vocab=len(vocab) + 1, words=words, views=len(tasks[0]["cameras"]),
                 state_dim=max(len(task["state"]["min"]) for task in tasks),
                 action_dim=max(len(task["action"]["min"]) for task in tasks))
    return dict(tasks=tasks, shape=shape, vocab=vocab, image_size=data["image_size"])


def process_images(images, size):
    data = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    if data.shape[-2:] != (size, size):
        data = functional.interpolate(data, (size, size), mode="bilinear", antialias=True)
    return data.contiguous()


def padded(data, width):
    if data.shape[-1] > width:
        raise ValueError("Unexpected input width")
    return functional.pad(data, (0, width - data.shape[-1]))


class Transform:
    def __init__(self, metadata, task_id):
        self.task = metadata["tasks"][task_id]
        self.shape = metadata["shape"]
        self.image_size = metadata["image_size"]
        self.action = Normalizer(self.task["action"], "min/max")
        self.state = Normalizer(self.task["state"], "min/max")
        self.dims = padded(torch.ones_like(self.action.scale), self.shape["action_dim"])
        self.words = torch.tensor(self.task["words"])

    def observation(self, state, grip_delta, images):
        normalized = self.state.forward(torch.as_tensor(state, dtype=torch.float32))
        result = dict(state=padded(normalized, self.shape["state_dim"]), words=self.words,
                      dims=self.dims, contact=torch.as_tensor(grip_delta, dtype=torch.float32))
        if images:
            if self.task["suite"] != "robomimic":
                images = [image[::-1] for image in images]
            result["images"] = process_images(images, self.image_size)
        return result

    def restore(self, actions):
        return self.action.backward(actions[..., :len(self.action.scale)])


class Chunks(Dataset):
    def __init__(self, metadata, root, horizon, split="train"):
        self.root = Path(root)
        self.horizon = horizon
        self.transforms = [Transform(metadata, index) for index in range(len(metadata["tasks"]))]
        self.episodes, self.ends, self.task_lengths = [], [], []
        self.handles = {}
        total = 0
        for task_id, transform in enumerate(self.transforms):
            task = transform.task
            start = total
            with h5py.File(self.root / task["file"], "r") as handle:
                for demo in task["split"][split]:
                    group = handle["data"][demo]
                    action = transform.action.forward(torch.tensor(group["actions"][:], dtype=torch.float32))
                    state = vector(group["obs"], task)
                    grip = group["obs"][task["grip"]][:]
                    delta = np.linalg.norm(np.diff(grip, axis=0, prepend=grip[:1]), axis=-1)
                    self.episodes.append((task_id, demo, action, state, delta))
                    total += len(action)
                    self.ends.append(total)
            self.task_lengths.append(total - start)

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        return dict(self.__dict__, handles={})

    def __getitem__(self, index):
        episode = bisect.bisect_right(self.ends, index)
        task_id, demo, action, state, delta = self.episodes[episode]
        offset = index - (self.ends[episode - 1] if episode else 0)
        transform = self.transforms[task_id]
        task = transform.task
        images = []
        if task["cameras"]:
            key = (os.getpid(), task_id)
            if key not in self.handles:
                self.handles[key] = h5py.File(self.root / task["file"], "r")
            obs = self.handles[key]["data"][demo]["obs"]
            images = [obs[name][offset] for name in task["cameras"]]
        batch = transform.observation(state[offset], delta[offset], images)
        steps = torch.arange(self.horizon) + offset
        chunk = action[steps.clamp_max(len(action) - 1)]
        batch.update(action=padded(chunk, len(transform.dims)),
                     mask=(steps < len(action))[:, None] * transform.dims,
                     task=task_id, episode=episode, offset=offset)
        return batch
