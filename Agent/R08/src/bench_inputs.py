"""Prepare real dual-view frames before CUDA Event timing, under the CPU training environment."""

import sys
from common import DATA, UP, ROOT, OUT, digest, save
import numpy as np
import torch
import json
from torchvision.transforms.functional import resize

sys.path.insert(0, str(UP / "scripts"))
from precompute_latents import decode_at


def main():
    ep = json.loads((DATA / "episodes.json").read_text())[0]
    arr = np.load(DATA / "windows.npz")
    assert arr["episode_lengths"][0] > 4
    images = []
    for key in ("observation.images.image", "observation.images.wrist_image"):
        src = ep["videos"][key]
        target = [src["from_timestamp"] + float(t) for t in arr["timestamps"][:4]]
        ims = decode_at(ROOT / src["path"], target)
        images.append(torch.stack([resize(x, [224, 224], antialias=True) for x in ims]))
    x = torch.cat(images, dim=-1) * 2.0 - 1.0
    assert x.shape == (4, 3, 224, 448) and x.abs().max() <= 1
    f = OUT / "checks/bench_images.pt"
    torch.save(x, f)
    save(
        OUT / "checks/bench_images.json",
        dict(train_indices=list(range(4)), shape=list(x.shape), sha256=digest(f)),
    )


if __name__ == "__main__":
    main()
