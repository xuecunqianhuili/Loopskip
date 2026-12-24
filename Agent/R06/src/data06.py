"""One row per valid demonstration frame. No normalization of noise or velocity."""

import sys
from common import RAW, UP, DATA, ROOT, STATS, SIZE, SEED, SUITES, read, save, digest, canonical
import numpy as np
import torch
from loopedwam.data.latents import LatentCache
from loopedwam.data.text import TextCache
from loopedwam.data.plans import elastic_noise

from common import C, OFFICIAL_STATS_SHA
from loopedwam.data.normalizer import load_normalizers

def audit_data():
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
    save(C/"inputs.json",dict(meta=meta,fields=fields,size=SIZE,episodes=len(eps),tasks=len(prompts),windows_sha256=source_sha,action_grip=[0,1]))


class Frames(torch.utils.data.Dataset):
    """The sampler supplies (epoch, indices) for one local microbatch."""

    def __init__(self):
        arr = np.load(DATA / "windows.npz")
        assert digest(STATS)==OFFICIAL_STATS_SHA
        stats=read(C/"inputs.json")
        assert digest(DATA / "windows.npz") == stats["windows_sha256"]
        self.actions = torch.from_numpy(arr["actions"])
        self.states = torch.from_numpy(arr["states"])
        self.labels = torch.from_numpy(arr["prompt_id"]).long()
        self.ends = torch.from_numpy(np.repeat(np.cumsum(arr["episode_lengths"]), arr["episode_lengths"]))
        self.a, self.s = (load_normalizers(STATS,"min/max")[k] for k in ("action","state"))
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
        _, noise, u = elastic_noise(indices, epoch, SEED, 7)
        return dict(
            action=self.a.forward(action),
            proprio=self.s.forward(self.states[real]),
            pad=pad,
            valid=idx >= 0,
            labels=self.labels[real],
            noise=noise,
            u=u, t=u * 1000.0,
            latents=self.cache.read_bits(real).view(torch.bfloat16),
        )

    def context(self, device):
        return self.emb.to(device, dtype=torch.float32), self.mask.to(device)


def transfer(batch, text, device):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    return dict(**b, context=text[0][b["labels"]], mask=text[1][b["labels"]])


if __name__ == "__main__":
    audit_data()
