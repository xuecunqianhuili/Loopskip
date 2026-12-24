"""Cache the causal Wan VAE observation used by both LIBERO action horizons.

Only the first frame is consumed by LoopSkip. Keep this cache separate from
the nine-frame clips that upstream uses for video generation training.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from loopskip.upstream import ensure_loopedwam_path

UPSTREAM = ensure_loopedwam_path().parent
from loopedwam.data.latents import LatentCache
from loopedwam.data.windows import VIDEO_OFFSETS, Windows
from loopedwam.models.donors import load_wan21_vae


def observation_cache(cfg, windows):
    path = Path(cfg.get("latents") or Path(cfg["data"]) / "latents")
    shape = windows.latent_shape
    if cfg.get("first_frame_only", False):
        shape = (shape[0], 1, *shape[2:])
    return LatentCache(path, len(windows), shape)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/prepared/libero")
    p.add_argument("--vae", default="checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ready-only", action="store_true", help="Process complete videos while others download")
    args = p.parse_args()
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    spec = importlib.util.spec_from_file_location("upstream_video", UPSTREAM / "scripts/precompute_latents.py")
    video = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(video)
    w = Windows(args.data)
    w.timestamps = np.load(Path(args.data) / "windows.npz")["timestamps"]
    episodes = w.episodes()
    shape = (w.latent_shape[0], 1, *w.latent_shape[2:])
    root = Path(args.data) / "observations"
    if rank == 0:
        LatentCache(root, len(w), shape, writable=True)
    if world > 1:
        dist.barrier()
    cache = LatentCache(root, len(w), shape, writable=True)
    jobs = [[] for _ in range(world)]
    if rank == 0:
        load = [0] * world
        for i in np.argsort(-w.episode_lengths):
            start, length = int(w.episode_starts[i]), int(w.episode_lengths[i])
            if np.all(cache.valid[start:start+length] == 1):
                continue
            if args.ready_only and not all(Path(v["path"]).is_file() for v in episodes[i]["videos"].values()):
                continue
            worker = int(np.argmin(load))
            jobs[worker].append(int(i))
            load[worker] += length
        print(json.dumps(dict(remaining_by_rank=load, cached=int(cache.valid.sum()))), flush=True)
    if world > 1:
        dist.broadcast_object_list(jobs, src=0)
    loader = torch.utils.data.DataLoader(video.EpisodeFrames(w, episodes, jobs[rank]), batch_size=None,
                                         num_workers=args.workers, prefetch_factor=1 if args.workers else None)
    vae = load_wan21_vae(args.vae, device=f"cuda:{local}", dtype=torch.bfloat16) if jobs[rank] else None
    started, done = time.monotonic(), 0

    def encode(x):
        clip = (x * 2 - 1).permute(0, 2, 1, 3, 4).contiguous().bfloat16()
        out = vae.model.encode(clip, vae.scale).float()
        vae.model.clear_cache()
        return out

    for n, (i, frames) in enumerate(loader):
        start = int(w.episode_starts[i])
        frames = frames.cuda()
        chunks = []
        for lo in range(0, len(frames), args.batch):
            obs = encode(frames[lo:lo+args.batch, None])
            if n == 0 and lo == 0:
                # Check causality against the exact upstream nine-frame clip, on the same batch.
                ids = (torch.arange(len(obs))[:, None] + torch.tensor(VIDEO_OFFSETS)).clamp_max(len(frames)-1)
                reference = encode(frames[ids])[:, :, :1]
                torch.testing.assert_close(obs, reference, rtol=0, atol=0)
            chunks.append(obs.cpu())
        cache.write(np.arange(start, start+len(frames)), torch.cat(chunks))
        done += len(frames)
        if n % 20 == 0 or n+1 == len(loader):
            print(json.dumps(dict(rank=rank, episodes=n+1, of=len(loader), windows=done,
                                  windows_per_second=round(done/(time.monotonic()-started), 2))), flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        print(json.dumps(dict(valid=int(cache.valid.sum()), windows=len(w))), flush=True)
        if not args.ready_only and not cache.complete():
            raise RuntimeError("Incomplete observation cache")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
