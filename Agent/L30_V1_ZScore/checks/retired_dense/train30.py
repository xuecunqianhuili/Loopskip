"""Fresh direct action FM. Same torchrun/DDP, sample order, LR schedule and EMA rule for both models."""

from common import OUT, SIZE, SEED, STEPS, WARM, PER_EPOCH, STATS, SHA, read, save, digest, bind
from devices import require, MAP
from sharded_adam import ShardedAdam
from perf30 import Trace
from data30 import Frames, transfer
from model30 import load_model, INIT, IDENT
from loopedwam.utils import lr_factor, atomic_save
import argparse
import contextlib
from collections import Counter
import csv
import json
import math
import os
import time
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

METRICS = (
    "model",
    "step",
    "loss_total",
    "loss_k1",
    "loss_k2",
    "grad_norm",
    "beta2_mean",
    "beta2_std",
    "norm_B_re",
    "norm_A_re",
    "norm_e2",
    "delta2_batch",
    "lr",
    "effective_batch",
    "peak_alloc_gib",
    "data_wait_fraction",
    "wall_s",
)


def shards(world, cap):
    assert 1 <= world <= 8 and cap > 0
    q, r = divmod(128, world)
    counts = [q + int(i < r) for i in range(world)]
    accum = math.ceil(max(counts) / cap)
    result = []
    for n in counts:
        base, rem = divmod(n, accum)
        result.append([base + int(i < rem) for i in range(accum)])
    assert sum(map(sum, result)) == 128 and min(map(min, result)) > 0
    return result


class Batches:
    def __init__(self, rank, layout, steps):
        self.offset = sum(map(sum, layout[:rank]))
        self.parts = layout[rank]
        self.steps = steps

    def __len__(self):
        return self.steps * len(self.parts)

    def __iter__(self):
        for epoch in range(math.ceil(self.steps / PER_EPOCH)):
            order = torch.randperm(SIZE, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
            order.extend([-1] * ((-len(order)) % 128))
            for update in range(min(PER_EPOCH, self.steps - epoch * PER_EPOCH)):
                start = 128 * update + self.offset
                for n in self.parts:
                    yield epoch, order[start : start + n]
                    start += n


def metrics_line(name, step, stats, grad, net, lr, actual, peak, wait, elapsed):
    one, two, d = stats.cpu().tolist()
    row = dict.fromkeys(METRICS, "")
    row.update(
        model=name,
        step=step,
        loss_k1=one,
        loss_total=one,
        grad_norm=grad,
        lr=lr,
        effective_batch=actual,
        peak_alloc_gib=peak,
        data_wait_fraction=wait / elapsed,
        wall_s=elapsed,
    )
    if net.loop is not None:
        mod = net.loop
        beta = mod.b2.detach().sigmoid()
        row.update(
            loss_total=0.4 * one + 0.6 * two,
            loss_k2=two,
            beta2_mean=beta.mean().item(),
            beta2_std=beta.std(unbiased=False).item(),
            norm_B_re=mod.B_re.weight.detach().norm().item(),
            norm_A_re=mod.A_re.weight.detach().norm().item(),
            norm_e2=mod.e2.detach().norm().item(),
            delta2_batch=d,
        )
    return row


def write_csv(file, row):
    with file.open("a") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRICS)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def train(args):
    cfg = read(OUT / ("checks/perf_config.json" if args.trial else "checks/run_config.json"))
    assert not args.trial or (args.dry and cfg["attempt"].startswith("test_"))
    name = args.model
    dry = args.dry
    assert read(OUT / "checks/gate0.json")["status"] == "PASS"
    assert (
        read(OUT / "checks/model_tests.json")["status"]
        == read(OUT / "checks/data_tests.json")["status"]
        == "PASS"
    )
    if not dry:
        gate = read(OUT / "zscore_check.json")
        assert gate["status"] == "PASS" and gate["config"] == cfg
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    assert world == len(cfg["cards"]) and rank == local
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == [MAP[i]["visible"] for i in cfg["cards"]]
    require(cfg["cards"][rank], local)
    dev = torch.device("cuda", local)
    assert (
        torch.cuda.device_count() == world
        and torch.cuda.is_bf16_supported()
        and torch.backends.cuda.is_flash_attention_available()
    )
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    dist.init_process_group("nccl", device_id=dev)
    logdir = OUT / ("dry/" + cfg["attempt"] if dry else "training") / name
    if rank == 0:
        logdir.mkdir(parents=True, exist_ok=False)
        assert digest(INIT) == cfg["init_sha256"]
        if not dry and name == "M1":
            assert read(OUT / "training/M0/done.json")["step"] == STEPS
            health = read(OUT / "checks/baseline_health.json")
            assert (
                health["status"] == "PASS"
                and health["ema_sha256"] == read(OUT / "training/M0/done.json")["ema_sha256"]
            )
    dist.barrier()
    goal = (15 if args.trial else 100) if dry else STEPS
    net = load_model(name, dev).train()
    net.recompute = cfg["recompute"]
    net.pack = cfg["pack"]
    opt = ShardedAdam(net)
    params = opt.params
    torch.cuda.empty_cache()
    runner = DDP(
        net,
        device_ids=[local],
        broadcast_buffers=False,
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=cfg.get("bucket_mb"),
    )
    trace_runtime = Trace(net, runner) if rank == 0 else None
    dataset = Frames()
    text = dataset.context(dev)
    layout = shards(world, cfg["micro_cap"])
    assert layout == cfg["shards"]
    sampler = Batches(rank, layout, goal)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        sampler=sampler,
        num_workers=cfg["workers"],
        multiprocessing_context="forkserver",
        pin_memory=True,
        prefetch_factor=3,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    # Workers only handle cached latents, prompt IDs and CPU noise. The model never leaves this process.
    iterator = iter(loader)
    meta = dict(architecture=IDENT, seed=SEED, native_sha256=SHA, name=name, config=cfg, **bind(read(STATS)))

    def export(step, final):
        shadow, optimizer_state = opt.state(net, final)
        if rank != 0:
            return
        if final:
            atomic_save(dict(**meta, step=step, kind="EMA", params=shadow), logdir / "ema.pt")
        else:
            atomic_save(
                dict(
                    **meta,
                    step=step,
                    kind="raw+optimizer+ema",
                    params=net.state_dict(),
                    optimizer=optimizer_state,
                    ema=shadow,
                ),
                logdir / "latest.pt",
            )

    torch.cuda.synchronize()
    dist.barrier()
    started = time.monotonic()
    wait = 0.0
    torch.cuda.reset_peak_memory_stats()
    sums = torch.zeros(4, device=dev)
    accum = len(layout[rank])
    use_timing = rank == 0
    timers = []

    def mark(label):
        if do_measure:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            timers.append((label, event))

    if use_timing:
        prefill = net.prefill

        def time_prefill(batch):
            out = prefill(batch)
            mark("visual_and_conditioning")
            return out

        net.prefill = time_prefill
    for step in range(1, goal + 1):
        do_measure = use_timing and 6 <= step <= 20
        if do_measure:
            timers.clear()
            mark("begin")
        actual = min(128, SIZE - 128 * ((step - 1) % PER_EPOCH))
        sums.zero_()
        lr = 3.0e-5 * lr_factor(step - 1, STEPS, WARM)
        for part in range(accum):
            before = time.monotonic()
            batch = next(iterator)
            wait += time.monotonic() - before
            b = transfer(batch, text, dev)
            mark("input")
            sync = runner.no_sync() if part + 1 < accum else contextlib.nullcontext()
            with sync:
                measure_ops = rank == 0 and step == 2 and part == 0
                trace = (
                    torch.autograd.profiler.profile(use_kineto=False, use_cuda=False)
                    if measure_ops
                    else contextlib.nullcontext()
                )
                with trace, torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, components = runner(b)
                    if step == 1 and rank == 0:
                        trace_runtime.finish_micro(b, part)
                    if measure_ops:
                        actual_amp = str(torch.get_autocast_dtype("cuda"))
                if measure_ops:
                    observed = Counter(
                        e.name for e in trace.function_events if "scaled_dot_product" in e.name
                    )
                    save(
                        logdir / "sdpa.json",
                        dict(
                            rank=rank,
                            step=step,
                            micro=part,
                            operators=dict(observed),
                            tf32=torch.backends.cuda.matmul.allow_tf32,
                            fused=opt.optim.defaults["fused"],
                            dtype=actual_amp,
                        ),
                    )
                    del trace
                mark("action_and_loss")
                (loss * world / actual).backward()
                mark("backward_with_ddp" if part + 1 == accum else "backward_no_sync")
            sums[:3].add_(components)
            sums[3].add_(b["valid"].sum())
            del b, batch, loss, components
        if step == 1:
            if rank == 0:
                trace_runtime.record(logdir / "forward_check.json", accum)
            unused = [k for k, p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert not unused, unused
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        dist.all_reduce(sums)
        assert sums[3].item() == actual and torch.isfinite(sums).all().item()
        mark("clip_and_stats")
        opt.update(step, lr)
        runner.zero_grad(set_to_none=False)
        mark("adam_ema_gather_and_zero")
        if do_measure:
            timers[-1][1].synchronize()
            by_name = {}
            for (_, x), (key, y) in zip(timers, timers[1:]):
                by_name[key] = by_name.get(key, 0.0) + x.elapsed_time(y)
            with (logdir / "phase_ms.jsonl").open("a") as fp:
                print(json.dumps(dict(step=step, rank=rank, ms=by_name)), file=fp)
        if step == 5:
            torch.cuda.synchronize()
            timer = time.monotonic()
            wait_warm = wait
        if step == 1 or step % 10 == 0 or step == goal or step % PER_EPOCH == 0:
            if rank == 0:
                elapsed = time.monotonic() - started
                row = metrics_line(
                    name,
                    step,
                    sums[:3] / actual,
                    grad.item(),
                    net,
                    lr,
                    actual,
                    torch.cuda.max_memory_allocated() / 2**30,
                    wait,
                    elapsed,
                )
                write_csv(logdir / "metrics.csv" if dry else OUT / "train_metrics.csv", row)
                save(
                    logdir / "progress.json",
                    dict(
                        **row,
                        unix=time.time(),
                        steps_per_second=step / elapsed,
                        eta_seconds=(goal - step) * elapsed / step,
                    ),
                )
                print(json.dumps(row, allow_nan=False), flush=True)
        if not dry and (step % 250 == 0 or step == goal):
            export(step, False)
            dist.barrier()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    measured = time.monotonic() - timer
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_reserved()
    margin = (free + torch.cuda.memory_reserved() - peak) / 2**30
    local_record = dict(
        physical=cfg["cards"][rank],
        peak_reserved_gib=peak / 2**30,
        peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
        margin_gib=margin,
        wall_s=elapsed,
        steady_s=measured,
        data_wait_fraction=(wait - wait_warm) / measured,
    )
    all_records = [None] * world
    dist.all_gather_object(all_records, local_record)
    if not dry:
        export(goal, True)
    if rank == 0:
        speed = (goal - 5) / max(x["steady_s"] for x in all_records)
        result = dict(
            name=name,
            step=goal,
            config=cfg,
            device_metrics=all_records,
            steady_steps_s=speed,
            peak_reserved_gib=max(x["peak_reserved_gib"] for x in all_records),
            min_free_gib=min(x["margin_gib"] for x in all_records),
            eta_full_seconds=STEPS / speed,
            max_data_wait=max(x["data_wait_fraction"] for x in all_records),
            total_wall_s=elapsed,
            gpu_hours=world * elapsed / 3600,
            unused=unused,
            finite=True,
        )
        if not dry:
            result.update(
                ema_path=str(logdir / "ema.pt"),
                ema_sha256=digest(logdir / "ema.pt"),
                raw_path=str(logdir / "latest.pt"),
                raw_sha256=digest(logdir / "latest.pt"),
            )
        save(logdir / "done.json", result)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["M0", "M1"])
    p.add_argument("--dry", action="store_true")
    p.add_argument("--trial", action="store_true")
    train(p.parse_args())
