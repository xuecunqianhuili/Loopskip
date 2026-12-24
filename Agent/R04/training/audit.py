"""CPU-only source, sampler, optimizer and post-training checks. No policy scoring."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

T = Path(__file__).resolve().parent
ROOT = T.parents[2]
W = T / "trainwork"
OUT = T / "checkpoints"
OLD = ROOT / "experiments/2026-12-15/05-ten-hour"
RAW = OLD / "checkpoints/resume_4340.pt"
EMA = OLD / "checkpoints/ema_4340.pt"
METRICS = ROOT / "outputs/wam_libero/stage1_skip7/metrics.jsonl"
TARGET = OUT / "latest.pt"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.chdir(W)
sys.path.insert(0, str(W))

import torch
import yaml
from loopskip.wam.train import (Windows, observation_cache, lr_factor, TrainableEMA, make_batch,
                               balanced_gear_step_sequence, WAM_SKIP_SCHEDULES, LoopedWAMSkip, load_checkpoint)
from loopskip.wam import r04_state as r
from loopedwam.data.plans import elastic_batches, elastic_noise
from loopedwam.models.elastic import LOSS_WEIGHTS
from scripts.wam_libero.export_interim import verify_weights

SEQ = balanced_gear_step_sequence(42, 21700)
CFG = yaml.safe_load((T / "original.yaml").read_text())


def save(name, data):
    path = T / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def compare_ema(state, exported):
    assert set(exported["ema_trainable"]) == r.MODULES
    for m, tensors in state["ema_trainable"].items():
        assert tensors.keys() == exported["ema_trainable"][m].keys()
        for k, value in tensors.items():
            assert torch.equal(value, exported["ema_trainable"][m][k])
            assert torch.equal(state[m][k], exported[m][k])
            if m == "student_action":
                assert torch.equal(value, exported["mot"]["mixtures.action." + k])


def verify_config(n):
    assert CFG == yaml.safe_load((OLD / "config/stage1.yaml").read_text())
    cfg = yaml.safe_load((T / f"stage1_{n}.yaml").read_text())
    assert cfg == dict(CFG, output="../checkpoints", microbatch=128 // n, save_epochs=list(range(3, 11)))
    assert Path(cfg["output"]).resolve() == OUT
    assert (cfg["epochs"], cfg["global_batch"], cfg["action_horizon"], cfg["end_prefix"]) == (10,128,32,10)
    assert (cfg["seed"], cfg["ema_decay"], cfg["warmup_fraction"]) == (42, .999, .03)
    assert LOSS_WEIGHTS == dict(local=1., end=.5, grip=.1, anchor=.5)
    win = Windows(cfg["data"])
    latents = observation_cache(cfg, win)
    assert latents.complete() and len(win) == 277713
    return win, latents


def verify_metrics(rows, n):
    assert len(rows) == n
    for i, row in enumerate(rows):
        assert row["update"] == i + 1 and row["epoch"] == 1 + i // 2170 and row["of"] == 21700
        assert row["schedule"] == SEQ[i] and (row["gear"], row["steps"]) == tuple(WAM_SKIP_SCHEDULES[SEQ[i]])
        assert row["lr_cond"] == .001 * lr_factor(i, 21700, 651)
        assert row["lr_action"] == .00003 * lr_factor(i, 21700, 651)
        assert all(math.isfinite(row[k]) for k in ("local", "end", "grip", "anchor", "grad_norm", "seconds"))
        if i >= 4340:
            assert row["world_size"] * row["microbatch"] == 128
            assert all(row[k] for k in ("teacher_graph", "compile_teacher", "compact_kv", "dense_first_frame", "prefetch"))
            assert row["teacher_replays"] > 0


def full_source():
    win, cache = verify_config(8)
    verify_config(4)
    source, exported = load(RAW), load(EMA)
    r.check_state(source)
    assert source["update"] == exported["step"] == 4340
    assert exported["source_identity"] == r.IDENTITY
    compare_ema(source, exported)
    model, _ = load_checkpoint(CFG["teacher"], CFG["vae"], device="cpu")
    policy = LoopedWAMSkip(model, action_horizon=32, end_prefix=10, seed=42)
    identity = verify_weights(policy, source, CFG)
    assert identity == exported["identity"]
    policy.load_trainable_state_dict(source)
    ema = TrainableEMA(policy)
    ema.load_state_dict(source["ema_trainable"])
    opt = torch.optim.AdamW(policy.optimizer_groups(), betas=(.9,.95), eps=1e-8)
    opt.load_state_dict(source["optimizer"])
    assert len(opt.state) == 345
    assert all(p.shape == rec["exp_avg"].shape and rec["step"].item() == 4340 for p, rec in opt.state.items())
    policy.train()
    dropout = [k for k,v in policy.named_modules() if v.training and
               isinstance(v, torch.nn.modules.dropout._DropoutNd) and v.p > 0]
    assert not dropout
    for k,m in ema.modules.items():
        for name,val in m.state_dict().items():
            assert torch.equal(val, source["ema_trainable"][k][name])
    print("CPU strict load of all five modules, EMA and 345 optimizer states passed", flush=True)
    rows = [json.loads(line) for line in METRICS.read_bytes().splitlines()[:4340]]
    verify_metrics(rows, 4340)
    first_ids = next(elastic_batches(len(win), 32, 4, 0, 42, 2))
    sample = make_batch(win, cache, first_ids)
    for i in range(2):
        subset = make_batch(win, cache, first_ids[16*i:16*(i+1)])
        assert all(torch.equal(sample[k][16*i:16*(i+1)], v) for k, v in subset.items())
    paths = [RAW, EMA, OLD / "config/stage1.yaml", Path(CFG["teacher"]), Path(CFG["vae"])]
    paths.extend(sorted(p for p in Path(CFG["data"]).rglob("*") if p.is_file()))
    hashes = {str(p.resolve()): sha(p) for p in paths}
    assert hashes[str(EMA)] == "c6eebce36a8f9e53bcb1008b46a480a07af4cc47a3503ed7ed814e96465e49aa"
    save("inputs.sha256.json", hashes)
    code = dict(torch=torch.__version__, cuda=torch.version.cuda, python=sys.version, executable=sys.executable,
                flash_sdp_build=torch.backends.cuda.is_flash_attention_available(),
                files={str(p.relative_to(T)): sha(p) for p in sorted(T.rglob("*.py")) if p.is_file()})
    save("code.sha256.json", code)
    save("source_validation.json", dict(source_identity=r.IDENTITY, export_identity=identity, update=4340,
        epoch=2, next_micro=0, total=21700, warmup=651, next_gear=SEQ[4340], next_factor=lr_factor(4340,21700,651),
        last_factor=lr_factor(4339,21700,651), optimizer_states=len(opt.state), modules=sorted(r.MODULES),
        epoch2_mean_seconds=statistics.fmean(a["seconds"] for a in rows[2170:]),
        epoch2_peak_mib=max(a["peak_mib"] for a in rows[2170:]), active_dropout=dropout,
        global_rng_serialized=False, stateless_draws=True, windows=len(win), latents_complete=cache.complete(),
        source_sha256=hashes[str(RAW)], ema_sha256=hashes[str(EMA)]))
    print("Source provenance, optimizer, metadata, schedule, LR and latent cache validated", flush=True)


def sampler_check():
    count = noise_count = mode_count = 0
    raw = torch.get_rng_state()
    for ep in range(2,10):
        seen = []
        reference = [elastic_batches(277713,32,4,j,42,ep) for j in range(4)]
        split = [r.slices(277713,8,j,42,ep,0) for j in range(8)]
        resume = [r.slices(277713,8,j,42,ep,1751) for j in range(8)]
        for j, batches in enumerate(zip(*reference, strict=True)):
            shards = [next(itr) for itr in split]
            if j >= 1751:
                assert shards == [next(itr) for itr in resume]
            valid = sum(index >= 0 for ids in batches for index in ids)
            assert valid == (128 if j < 2169 else 81)
            for k, ids in enumerate(batches):
                left, right = shards[k*2:k*2+2]
                assert left[0] + right[0] == ids and left[1] == right[1] == ids[0]
                seen.extend(i for i in ids if i >= 0)
                if j in (0,1,1751,2169):
                    noise = elastic_noise(ids,ep,42,7)
                    bit = bool(int(noise[2][0].item()*1000)%2)
                    for p, (local, leader) in enumerate([left,right]):
                        part, fast = r.draws(local, leader, ep, 42, 7)
                        assert fast == bit
                        assert all(torch.equal(x[p*16:p*16+16], y) for x,y in zip(noise,part))
                        noise_count += 16
                        mode_count += 1
            count += 1
        assert sorted(seen) == list(range(277713))
    assert torch.equal(raw, torch.get_rng_state()) and count == 17360
    save("sampler_check.json",dict(updates_checked=count, windows=8*277713, padded_per_epoch=47,
         rank_groups_checked=4*count, leader_indices_checked=8*count, original_width=32, split_width=16,
         noise_rows_bitwise=noise_count, fast_bits_bitwise=mode_count, checked_draw_steps=[0,1,1751,2169],
         resume_offset_checked=1751, seed=42, global_rng_unchanged=True, accumulation=1, last_count=81))
    print("All 17360 updates and original group leaders match, including resumed suffixes",flush=True)


def prepare(world):
    verify_config(world)
    OUT.mkdir(exist_ok=True)
    if not TARGET.exists():
        if any(OUT.glob("resume_*.pt")) or (OUT/"previous.pt").exists():
            raise RuntimeError("Missing latest.pt with existing R04 progress; use last valid R04 checkpoint")
        expected = json.loads((T / "source_validation.json").read_text())
        assert sha(RAW) == expected["source_sha256"]
        temp = OUT / "r04_seed.pt.tmp"
        shutil.copyfile(RAW, temp)
        assert sha(temp) == expected["source_sha256"]
        temp.replace(TARGET)
    state = load(TARGET)
    r.check_state(state)
    if state["update"] == 4340:
        assert sha(TARGET) == json.loads((T / "source_validation.json").read_text())["source_sha256"]
    metrics = OUT / "metrics.jsonl"
    if not metrics.exists():
        assert state["update"] == 4340
        lines = METRICS.read_bytes().splitlines()[:4340]
        verify_metrics([json.loads(line) for line in lines],4340)
        tmp = OUT / "metrics.tmp"
        tmp.write_bytes(b"\n".join(lines)+b"\n")
        tmp.replace(metrics)
    rows = [json.loads(line) for line in metrics.read_bytes().splitlines()[:state["update"]]]
    verify_metrics(rows,state["update"])
    item = dict(launch_world=world, microbatch=128//world, resume_update=state["update"],
                uid=state["identity"], latest=str(TARGET), config_sha256=sha(T / f"stage1_{world}.yaml"))
    print(json.dumps(item),flush=True)


def finish():
    rows = [json.loads(line) for line in (OUT/"metrics.jsonl").read_bytes().splitlines()]
    verify_metrics(rows,21700)
    assert (OUT/"epoch_10.pt").samefile(OUT/"final.pt") and (OUT/"resume_21700.pt").samefile(TARGET)
    index = []
    for ep in range(2,11):
        path = OUT / f"resume_{ep*2170}.pt"
        ema_path = EMA if ep == 2 else OUT / f"epoch_{ep:02d}.pt"
        state, exported = load(path),load(ema_path)
        r.check_state(state)
        assert state["epoch"] == ep and state["update"] == exported["step"] == ep * 2170
        if ep > 2:
            assert exported["identity"] == r.IDENTITY and exported["training_state"]["epoch"] == ep
        compare_ema(state,exported)
        index.append(dict(epoch=ep,update=ep*2170,ema=str(ema_path),ema_sha256=sha(ema_path),
                          resume=str(path),resume_sha256=sha(path)))
    save("checkpoint_index.json", index)
    stats = []
    for ep in range(1,11):
        group = rows[(ep-1)*2170:ep*2170]
        for budget in ["all", *WAM_SKIP_SCHEDULES]:
            g = [v for v in group if budget == "all" or budget == v["schedule"]]
            agg = {k:statistics.fmean(v[k] for v in g) for k in [*LOSS_WEIGHTS,"grad_norm","seconds"]}
            stats.append(dict(epoch=ep, schedule=budget, updates=len(g), **agg,
                              loss=sum(agg[k]*v for k,v in LOSS_WEIGHTS.items()),
                              grad_max=max(v["grad_norm"] for v in g), peak_mib=max(v["peak_mib"] for v in g),
                              above_clip=sum(v["grad_norm"] > 1 for v in g)))
    with (T/"loss_stats.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(json.dumps(index[-1]), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require a non-optimized Python interpreter")
    args = argparse.ArgumentParser()
    modes = args.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify-source", action="store_true")
    modes.add_argument("--verify-sampler", action="store_true")
    modes.add_argument("--prepare", choices=(4,8),type=int)
    modes.add_argument("--finish", action="store_true")
    op = args.parse_args()
    if op.verify_source:
        full_source()
    elif op.verify_sampler:
        sampler_check()
    elif op.prepare:
        prepare(op.prepare)
    elif op.finish:
        finish()
