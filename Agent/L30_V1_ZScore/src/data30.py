"""One row per valid demonstration frame. No normalization of noise or velocity."""

import sys
from common import RAW, UP, DATA, ROOT, STATS, SIZE, SEED, SUITES, read, save, digest, bind, canonical
import numpy as np
import torch
from loopedwam.data.latents import LatentCache
from loopedwam.data.text import TextCache
from loopedwam.data.plans import elastic_noise

EPS = 1e-6


def describe(x, names, valid=None, binary=()):
    a = np.asarray(x, np.float64)
    if valid is not None:
        a = a[valid]
    assert a.ndim == 2 and len(a) > 0 and a.shape[-1] == len(names) and np.isfinite(a).all()
    mean, sd = a.mean(0), a.std(0, ddof=0)
    z = np.array([i not in binary for i in range(len(names))])
    return dict(
        fields=names,
        count=len(a),
        mean=mean.tolist(),
        std=sd.tolist(),
        min=a.min(0).tolist(),
        max=a.max(0).tolist(),
        near_zero=(sd < EPS).tolist(),
        floored_indices=np.flatnonzero((sd < EPS) & z).tolist(),
        transform=["zscore" if v else "binary_2g_minus_1" for v in z],
        center=np.where(z, mean, 0.5).tolist(),
        scale=np.where(z, np.maximum(sd, EPS), 0.5).tolist(),
    )


def make_stats():
    sys.path.insert(0, str(UP / "scripts"))
    from prepare_data import prepare_libero

    meta = {}
    fields = None
    for s in SUITES:
        path = RAW / f"{s}_no_noops_lerobot" / "meta/info.json"
        m = read(path)
        assert m["codebase_version"] == "v3.0" and m["splits"] == {"train": f"0:{m['total_episodes']}"}
        current = {k: m["features"][k]["names"]["motors"] for k in ("action", "observation.state")}
        assert fields is None or fields == current
        fields = current
        meta[s] = dict(
            splits=m["splits"], episodes=m["total_episodes"], frames=m["total_frames"], sha256=digest(path)
        )
    a, s, tasks, prompts, lengths, eps, _, other = prepare_libero(RAW)
    f = DATA / "windows.npz"
    source_sha = digest(f)
    assert source_sha == read(ROOT / "Agent/R04/training/inputs.sha256.json")[str(f)]
    arr = np.load(f)
    for k, x in dict(
        actions=a,
        states=s,
        episode_lengths=lengths,
        episode_starts=np.cumsum([0] + lengths[:-1]),
        prompt_id=tasks,
        timestamps=other["timestamps"],
    ).items():
        assert np.array_equal(x, arr[k]), k
    assert prompts == read(DATA / "prompts.json") and len(prompts) == 40
    assert len(eps) == len(lengths) == 1712 and len(a) == len(s) == sum(lengths) == SIZE
    assert set(np.unique(a[:, 6])) == {0.0, 1.0} and (np.abs(a[:, :6]) <= 1).all()
    body = dict(
        protocol="L30-V1",
        dataset="LIBERO-fastwam",
        codebase="v3.0",
        path=str(RAW),
        suites=meta,
        windows_sha256=source_sha,
        split="train",
        sample_unit="valid raw frame, each row once, before padding or horizon expansion",
        sample_count=len(a),
        episodes=len(eps),
        ddof=0,
        epsilon=EPS,
        accumulator="float64",
        gripper_counts={str(int(g)): int((a[:, 6] == g).sum()) for g in (0, 1)},
        gripper_joint_distinct=[int(np.unique(s[:, i]).size) for i in (6, 7)],
        action=describe(a, fields["action"], binary=(6,)),
        state=describe(s, fields["observation.state"]),
        state_key="observation.state",
        gripper_environment="sign(1-2*g)",
        hash_definition="SHA256 of UTF-8 JSON without sha256, sorted keys, compact separators, ensure_ascii=False",
    )
    stats = dict(body, sha256=canonical(body))
    if STATS.exists():
        assert read(STATS) == stats, "Different existing statistics"
    else:
        save(STATS, stats)
    print("Statistics", stats["sha256"], bind(stats)["stats_file_sha256"])


class Norm:
    def __init__(self, field, device="cpu"):
        self.mu = torch.tensor(field["center"], dtype=torch.float32, device=device)
        self.sd = torch.tensor(field["scale"], dtype=torch.float32, device=device)

    def encode(self, x):
        return (x.float() - self.mu) / self.sd

    def decode(self, z):
        return z.float() * self.sd + self.mu


class Frames(torch.utils.data.Dataset):
    """The sampler supplies (epoch, indices) for one local microbatch."""

    def __init__(self):
        arr = np.load(DATA / "windows.npz")
        stats = read(STATS)
        bind(stats)
        assert digest(DATA / "windows.npz") == stats["windows_sha256"]
        self.actions = torch.from_numpy(arr["actions"])
        self.states = torch.from_numpy(arr["states"])
        self.labels = torch.from_numpy(arr["prompt_id"]).long()
        self.ends = torch.from_numpy(np.repeat(np.cumsum(arr["episode_lengths"]), arr["episode_lengths"]))
        self.a, self.s = Norm(stats["action"]), Norm(stats["state"])
        self.cache = LatentCache(DATA / "observations", SIZE, (16, 1, 28, 56))
        assert self.cache.complete() and int(self.ends[-1]) == SIZE
        text = TextCache(DATA / "text")
        self.emb, self.mask = [torch.stack(z) for z in zip(*(text(p) for p in read(DATA / "prompts.json")))]

    def __getstate__(self):
        # Reopen the mmap in each loader process. Pickling it would copy the entire cache.
        return {k: v for k, v in self.__dict__.items() if k not in ("cache", "emb", "mask")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache = LatentCache(DATA / "observations", SIZE, (16, 1, 28, 56))

    def __len__(self):
        return SIZE

    def __getitem__(self, item):
        epoch, indices = item
        idx = torch.as_tensor(indices, dtype=torch.long)
        real = idx.clamp_min(0)
        end = self.ends[real][:, None]
        seq = real[:, None] + torch.arange(32)
        pad = seq >= end
        raw = self.actions[torch.minimum(seq, end - 1)]
        action = torch.cat((raw[:, :, :6].masked_fill(pad[:, :, None], 0.0), raw[:, :, 6:]), -1)
        noise, _, u = elastic_noise(indices, epoch, SEED, 7)
        return dict(
            action=self.a.encode(action),
            proprio=self.s.encode(self.states[real]),
            pad=pad,
            valid=idx >= 0,
            labels=self.labels[real],
            noise=noise,
            t=u * 1000.0,
            latents=self.cache.read_bits(real).view(torch.bfloat16),
        )

    def context(self, device):
        return self.emb.to(device, dtype=torch.float32), self.mask.to(device)


def transfer(batch, text, device):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    return dict(**b, context=text[0][b["labels"]], mask=text[1][b["labels"]])


if __name__ == "__main__":
    make_stats()
