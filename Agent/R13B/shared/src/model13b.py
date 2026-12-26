"""R13B. Official E with a single shared rank-32 action adapter and a training-only head.

No sampler, optimizer, update counter, saving of training data or distributed reductions here.
Caller supplies normalized tensors, the two independent noise streams and SC assignments.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SHARED = Path(__file__).resolve().parents[1]
REPO = SHARED.parents[2]
OFFICIAL = REPO / "third_git/LoopedWAM"
sys.path.insert(0, str(OFFICIAL / "src"))

from loopedwam.data.normalizer import MODES, load_normalizers
from loopedwam.data.robocasa_gr1 import GR1_GROUPS
from loopedwam.models import elastic
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.donors import expert_configs
from loopedwam.models.loopedwam import LoopedWAM, ELASTIC_FORMATS, masked_action_loss
from loopedwam.models.wan_video_dit import WanVideoDiT, precompute_freqs_cis, precompute_freqs_cis_3d

H, RANK, ALPHA = 32, 32, 32
# fixture subdirectory, A, E, future view count, latent spatial dimensions, file SHA256s
SPECS = {
    "robotwin": ("robotwin50", 14, 24, 3, (48, 40),
                 "07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e",
                 "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"),
    "robocasa_gr1": ("robocasa_gr1", 29, 12, 1, (32, 32),
                     "1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932",
                     "4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544"),
}
TARGETS = tuple(f"blocks.{j}.self_attn.{name}" for j in range(3, 9) for name in "qkvo")
PHYSICAL = (*range(3), *(tuple(range(3, 9)) * 4), 9, 10, 11)
DENOMS = (8, 5, 4, 2)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files(bench):
    spec = SPECS[bench]
    p = REPO / "Agent/R13A/weights" / spec[0] / "LoopedWAM-E"
    return p / "policy.pt", p / "dataset_stats.json"


def aliases(state):
    pref = "mixtures.action."
    teacher = {k[len(pref):]: v for k, v in state["mot"].items() if k.startswith(pref)}
    student = state["student_action"]
    check(teacher.keys() == student.keys(), "inconsistent E action keys")
    for k, x in student.items():
        y = teacher[k]
        check(x.dtype == y.dtype == torch.float32 and torch.equal(x, y), f"E action alias {k}")
    return len(student)


def original(bench):
    path, stats = files(bench)
    folder, dim, e, _, _, expected, statsha = SPECS[bench]
    check(sha(path) == expected and sha(stats) == statsha, f"unverified E or statistics for {bench}")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    check(payload["format_version"] == ELASTIC_FORMATS[bench], "wrong checkpoint")
    cfg = payload["transport_config"]
    check(cfg["dataset"] == folder and cfg["end_prefix"] == e and cfg["gripper_loss"] is False,
          "wrong protocol")
    check(payload["video_loops"] == payload["action_loops"] == 4, "wrong depth")
    check(payload["student_action"]["head.weight"].shape == (dim, 512), "wrong action dimension")
    aliases(payload)
    return payload


class Native(nn.Module):
    """Keep the exact native operators. No decoder, tokenizer or redundant teacher action allocation."""
    prefill = elastic.LoopedWAME.prefill
    conditioning = staticmethod(elastic.LoopedWAME.conditioning)
    velocity = elastic.LoopedWAME.velocity
    rollout = elastic.LoopedWAME.rollout
    checkpoint_blocks = False

    def __init__(self, bench, state):
        super().__init__()
        self.bench = bench
        d = SPECS[bench][1]
        vcfg, acfg = expert_configs(d)
        with torch.device("meta"):
            video, action = WanVideoDiT(**vcfg), ActionDiT(**acfg)
            self.step_condition = elastic.StepCondition()
        self.parent = LoopedWAM(video, action, nn.Identity(), d)
        for target, key in [(self.parent.mot, "mot"), (self.parent.proprio_encoder, "proprio_encoder"),
                            (self.student_action, "student_action"), (self.step_condition, "step_condition")]:
            target.load_state_dict(state[key], strict=True, assign=True)
        self.parent.video_expert.freqs = precompute_freqs_cis_3d(128)
        self.student_action.freqs = precompute_freqs_cis(128)
        self.requires_grad_(False).eval()
        check(all(not p.is_meta and p.dtype == torch.float32 for p in self.parameters()), "non-FP32 E tensor")
        check(tuple(j for _, j in self.student.virtual_schedule()) == PHYSICAL, "physical mapping")

    @property
    def student(self):
        return self.parent.mot

    @property
    def student_action(self):
        return self.parent.action_expert


class LoRA(nn.Module):
    """R09 policy09.Adapter. Alpha/rank = 1, no dropout, no activation-space gradient scaling."""
    def __init__(self, base):
        super().__init__()
        check(type(base) is nn.Linear and not base.weight.requires_grad, "expected a frozen linear")
        self.base = base
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


def observations(b, bench):
    dim, spatial = SPECS[bench][1], SPECS[bench][4]
    lat = b["first_frame_latents"]
    if lat.ndim == 4:
        lat = lat[:, :, None]
    size = len(lat)
    ctx, mask, p = b["context"], b["context_mask"], b["proprio"]
    check(lat.shape == (size, 16, 1, *spatial), f"latent shape {lat.shape}")
    check(ctx.shape == (size, 128, 4096) and mask.shape == (size, 128), "wrong T5 layout")
    check(p.shape in ((size, dim), (size, 1, dim)), "wrong normalized state")
    return dict(first_frame_latents=lat.float(), context=ctx.float(), context_mask=mask.bool(),
                proprio=p.reshape(size, 1, dim).float())


def prefill(net, b, bench):
    with torch.no_grad():
        c, m, keys, values, attn = net.prefill(observations(b, bench))
        check(len(keys) == len(values) == 30, "wrong visual KV depth")
        condition = net.conditioning(net.student_action, c, m)
    return keys, values, attn, condition[1], condition[2]


def subset(cond, idx):
    keys, values, mask, cm, text = cond
    return ([k.index_select(0, idx) for k in keys], [v.index_select(0, idx) for v in values],
            mask, cm.index_select(0, idx), [(k.index_select(0, idx), v.index_select(0, idx)) for k,v in text])


def mse(x, y, pad):
    if pad.ndim == 2:
        return masked_action_loss(x, y, pad)
    check(pad.shape == x.shape, "bad per-axis padding")
    keep = ~pad
    return ((x.float()-y.float()).square() * keep).sum((1, 2)) / keep.sum((1, 2)).clamp_min(1)


class Experiment(nn.Module):
    def __init__(self, bench):
        super().__init__()
        self.bench = bench
        _, self.dim, self.E, self.V, *_ = SPECS[bench]
        self.net = Native(bench, original(bench))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            for name in TARGETS:
                module, field = self._target(name)
                setattr(module, field, LoRA(getattr(module, field)))
            width = self.net.student_action.hidden_dim
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512),
                                      nn.SiLU(), nn.Linear(512, self.V * 16 * 4 * 4))
        self.register_buffer("denoms", torch.tensor(DENOMS, dtype=torch.long), persistent=False)
        check(self.head[-1].weight.detach().count_nonzero().item() > 0, "dead head")
        self.check_trainable()

    def _target(self, name):
        parent, field = name.rsplit(".", 1)
        return self.net.student_action.get_submodule(parent), field

    def adapters(self):
        return [self.net.student_action.get_submodule(k) for k in TARGETS]

    def lora_params(self):
        return [v for module in self.adapters() for v in (module.A, module.B)]

    def head_params(self):
        return list(self.head.parameters())

    def check_trainable(self):
        factors, head = self.lora_params(), self.head_params()
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        check(len({id(m) for m in self.adapters()}) == 24, "unexpected shared physical matrices")
        check(len(factors) == 48 and sum(p.numel() for p in factors) == 1_572_864, "bad LoRA size")
        check(len(trainable) == len(factors) + len(head) == 54, "wrong leaf count")
        check(trainable == {id(p) for p in factors + head}, "frozen parameter leak")
        check(all(p.dtype == torch.float32 for p in self.parameters()), "FP32 master weights required")

    def train(self, mode=True):
        super().train(mode)
        # The trunk stays in evaluation mode. LoRA gradients do not depend on train/eval.
        self.net.eval()
        return self

    def _tokens(self, z, time, d, cond, stop, recompute):
        keys, vals, att, mask, text = cond
        a = self.net.student_action
        t = a.time_embedding(elastic.sinusoidal_embedding_1d(a.freq_dim, time))
        mod = a.time_projection(t).unflatten(1, (6, a.hidden_dim)) + self.net.step_condition(d)
        x, freqs = a.action_encoder(z), a.get_freqs(H)
        for slot in range(stop):
            args = (self.net.student, PHYSICAL[slot], slot, x, freqs, mod, mask, keys, vals, att, text)
            if recompute and torch.is_grad_enabled() and slot >= 3:
                x = checkpoint(elastic._block, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x = elastic._block(*args)
        return x

    def _velocity(self, z, time, d, cond, recompute=False):
        x = self._tokens(z, time, d, cond, 30, recompute)
        return self.net.student_action.post(x).float()

    def _main(self, b, cond, recompute, trace):
        # R08/model08.py:forward, R09/policy09.py:main_loss. SC placement belongs to the external sampler.
        clean, noise, pad = b["action"], b["noise"], b["action_is_pad"]
        sc, u, choice = b["sc"], b["u"], b["choice"]
        size = len(clean)
        check(clean.shape == noise.shape == (size, H, self.dim) and pad.shape[:2] == (size, H),
              "wrong H32 actions or padding")
        check(clean.dtype == noise.dtype == u.dtype == torch.float32 and sc.dtype == pad.dtype == torch.bool,
              "expected FP32 inputs and boolean masks")
        check(sc.shape == u.shape == choice.shape == (size,) and choice.dtype == torch.long, "wrong time plan")
        denom = self.denoms[choice.masked_fill(~sc, 0)]
        grid = (u * denom).floor() + 1
        d = denom.float().reciprocal().masked_fill(~sc, 0)
        tau = torch.where(sc, grid / denom, u)
        z = torch.lerp(clean, noise, tau[:, None, None])
        v = self._velocity(z, tau*1000, d, cond, recompute)
        teacher = torch.zeros_like(z)
        ids = sc.nonzero(as_tuple=True)[0]
        if ids.numel():
            with torch.no_grad():
                small = cond if len(ids) == size else subset(cond, ids)
                t, half, start = tau[ids], d[ids] / 2, z[ids]
                v1 = self._velocity(start, t*1000, half, small)
                mid = start - half[:, None, None] * v1
                v2 = self._velocity(mid, (t-half)*1000, half, small)
                teacher.index_copy_(0, ids, (v1+v2)*.5)
        weight = self.net.parent.train_action_scheduler.training_weight(tau*1000)
        fm = (mse(v, noise-clean, pad) * weight).masked_fill(sc, 0)
        local = mse(v, teacher, pad).masked_fill(~sc, 0)
        endpoint = mse(z - d[:, None, None]*v, clean, pad).masked_fill(~sc | (grid != 1), 0)
        if trace is not None:
            trace.update(tau=tau, d=d, grid=grid, velocity=v, target=teacher, time_weight=weight)
        return dict(main=.5*fm + local + .5*endpoint, fm=fm, sc_local=local, endpoint=endpoint,
                    pred_action=(z - tau[:, None, None]*v).detach())

    def _aux(self, b, cond, recompute, trace, detach):
        # Independent first Euler evaluation at tau=1. No action labels enter this function's input features.
        eps = b["aux_noise"]
        check(eps.shape == (len(eps), H, self.dim) and eps.dtype == torch.float32, "wrong auxiliary noise")
        t = eps.new_full((len(eps),), 1000.)
        h = self._tokens(eps, t, eps.new_full(t.shape, .2), cond, 27, recompute)
        y = self.head((h.detach() if detach else h)[:, :self.E].mean(1))
        pred = y.float().reshape(len(h), self.V, 16, 4, 4)
        labels, mask = b["delta"].detach(), b["future_mask"]
        check(labels.shape == pred.shape and labels.dtype == torch.float32, "future tensor layout")
        check(mask.shape == (len(h),) and mask.dtype == torch.bool, "invalid future validity mask")
        diff = (pred - labels).masked_fill(~mask.reshape(-1, 1, 1, 1, 1), 0.)
        if trace is not None:
            trace.update(h4=h, pred=pred)
        return diff.square().flatten(1).mean(1)

    def forward(self, batch, recompute=False, *, trace=None, detach=False):
        cond = prefill(self.net, batch, self.bench)
        out = self._main(batch, cond, recompute, trace)
        out["future"] = self._aux(batch, cond, recompute, trace, detach)
        return out


def build(bench, device):
    with torch.random.fork_rng(devices=[]):
        model = Experiment(bench)
    return model.to(device)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"), cache_enabled=False)


def byteview(x):
    return x.detach().contiguous().reshape(-1).view(torch.uint8)


def tensor_sha(x):
    v = byteview(x).cpu()
    return hashlib.sha256(memoryview(v.numpy())).hexdigest()


def exact(x, y, key):
    check(x.shape == y.shape and x.dtype == y.dtype and torch.equal(byteview(x), byteview(y)),
          f"not byte-equal: {key}")


def frozen_hash(model):
    h = hashlib.sha256()
    for k, v in model.named_parameters():
        if v.requires_grad:
            continue
        h.update(str((k, tuple(v.shape), str(v.dtype))).encode())
        h.update(memoryview(byteview(v).cpu().numpy()))
    return h.hexdigest()


@contextmanager
def bare(model):
    """Temporarily remove the modules themselves for a zero-LoRA reference."""
    saved = []
    try:
        for key in TARGETS:
            parent, field = model._target(key)
            module = getattr(parent, field)
            saved.append((parent, field, module))
            setattr(parent, field, module.base)
        yield
    finally:
        for parent, field, module in saved:
            setattr(parent, field, module)


@torch.no_grad()
def deployment(net, batch, n):
    """Native N2/N5 action rollout from cached initial inputs. Does not invoke the head or read labels."""
    check(n in (2, 5), "deployment N")
    dim = net.parent.action_dim
    bench = {14: "robotwin", 29: "robocasa_gr1"}[dim]
    sample = observations(batch, bench)
    device = sample["context"].device
    size = len(sample["context"])
    generator = torch.Generator(device="cpu").manual_seed(42)
    noise = torch.randn((1, H, dim), dtype=torch.float32, generator=generator)
    z = noise.expand(size, -1, -1).contiguous().to(device)
    outputs = {"noise": z.cpu()}
    with amp(device):
        context, mask, keys, values, attention = net.prefill(sample)
        cond = net.conditioning(net.student_action, context, mask)
        times, deltas = net.parent.infer_action_scheduler.build_inference_schedule(
            n, device, z.dtype, shift_override=1.)
        for j in range(n):
            v = net.velocity(z, (times[j] / 1000).expand(size), cond, (keys, values, attention),
                             loops=4, d=1/n, native_timestep=times[j].expand(size))
            z = z + v * deltas[j]
            outputs[f"velocity_{j}"] = v.cpu()
            outputs[f"action_{j}"] = z.cpu()
    act = load_normalizers(files(bench)[1], MODES[bench])["action"].backward(z.float().cpu())
    outputs["physical"] = act
    if bench == "robotwin":
        outputs["qpos"] = act[:, :24].contiguous()
    else:
        lo = 0
        for group, width in GR1_GROUPS:
            outputs["action." + group] = act[:, :12, lo:lo+width].contiguous()
            lo += width
    return outputs


def hashes(outputs):
    check(all(torch.isfinite(x).all().item() for x in outputs.values()), "non-finite trace")
    return {k: tensor_sha(x) for k,x in outputs.items()}


def _crosscheck(x, y):
    check(x.keys() == y.keys(), "different output keys")
    for k in x:
        exact(x[k], y[k], k)
    return hashes(y)


@torch.no_grad()
def g1(model, batch):
    """Equivalence on a batch containing a genuine SC row. No optimizer or EMA mutation."""
    model.check_trainable()
    adapters = model.adapters()
    check(all(not m.B.count_nonzero().item() for m in adapters), "G1 needs zero B")
    check(batch["sc"].any().item(), "G1 needs a nonempty SC subset")
    device = batch["action"].device
    schedule = model.net.student.virtual_schedule()
    bindings = {}
    for name, module in zip(TARGETS, adapters, strict=True):
        j = int(name.split(".")[1])
        slots = [s for s, (_, index) in enumerate(schedule) if index == j]
        check(slots == [j, j+6, j+12, j+18], "physical sharing mismatch")
        bindings[name] = dict(virtual_slots=slots, A=list(module.A.shape), B=list(module.B.shape))
    # Both sides use the official E prefill, conditioning, velocity and scheduler.
    # The reference has the original nn.Linear objects, with no adapter modules installed.
    evidence = {}
    head_calls = []
    hook = model.head.register_forward_hook(lambda *_: head_calls.append(1))
    try:
        for n in (2,5):
            with bare(model):
                ref = deployment(model.net, batch, n)
                # Also verify our loop against the upstream unmodified rollout entry point.
                with amp(device):
                    result = model.net.rollout(observations(batch, model.bench), (4,)*n, ref["noise"].to(device))
                exact(result.cpu(), ref[f"action_{n-1}"], "official rollout")
            for layer in adapters:
                layer.calls = 0
            actual = deployment(model.net, batch, n)
            counts = [layer.calls for layer in adapters]
            check(set(counts) == {4*n}, "wrong per-matrix calls")
            evidence[str(n)] = dict(per_matrix=counts, bytes_equal=True, trace=_crosscheck(ref, actual))
        check(not head_calls, "auxiliary head called by deployment")
    finally:
        hook.remove()

    def trace_main():
        with amp(device):
            tr = {}
            cond = prefill(model.net, batch, model.bench)
            losses = model._main(batch, cond, False, tr)
            return {**tr, **losses}
    with bare(model):
        ref = trace_main()
    actual = trace_main()
    check(not actual["target"].requires_grad, "differentiable SC target")
    main_sha = _crosscheck(ref, actual)
    model.check_trainable()
    return dict(status="PASS", bench=model.bench, batch=len(batch["action"]), seed=42, H=H, E=model.E,
                dtype="BF16 autocast" if device.type == "cuda" else "FP32 CPU", bindings=bindings,
                adapters=len(adapters), factors=len(model.lora_params()), head_calls=len(head_calls),
                deployment=evidence, training=main_sha, sc=int(batch["sc"].sum()),
                base_sha256=SPECS[model.bench][5], stats_sha256=SPECS[model.bench][6])


def grad_info(loss, leaves, *, allow_unused=False):
    grad = torch.autograd.grad(loss, leaves, allow_unused=allow_unused)
    norms = [0. if g is None else g.detach().float().norm().item() for g in grad]
    check(all(math.isfinite(x) for x in norms), "nonfinite gradient")
    return dict(norm=math.sqrt(sum(x*x for x in norms)), per_leaf=norms,
                absent=sum(g is None for g in grad))


@torch.enable_grad()
def g2(model, batch):
    """Unreduced training graph diagnostics. No backward accumulation into .grad."""
    model.check_trainable()
    lora, head = model.lora_params(), model.head_params()
    check(all(p.grad is None for p in model.parameters()), "G2 requires pristine gradients")
    valid = batch["future_mask"].nonzero(as_tuple=True)[0]
    check(len(valid) >= 2, "G2 needs at least two valid, distinct future targets")
    device = valid.device
    orig = frozen_hash(model)
    def record(sample, detach=False):
        trace = {}
        for layer in model.adapters():
            layer.calls = 0
        with torch.enable_grad(), amp(device):
            out = model(sample, recompute=True, trace=trace, detach=detach)
        counts = [layer.calls for layer in model.adapters()]
        # One main, optionally two no-grad half steps, and one auxiliary evaluation.
        check(set(counts) == ({16} if sample["sc"].any() else {8}), "incorrect LoRA call count")
        check(not trace["target"].requires_grad and trace["h4"].requires_grad, "unexpected detach")
        check(trace["h4"].shape == (len(valid_mask), H, model.net.student_action.hidden_dim), "unexpected h4")
        return trace, out, counts

    valid_mask = batch["future_mask"]
    trace, out, calls = record(batch)
    main = grad_info(out["main"].mean(), lora)
    aux = grad_info(out["future"].sum()/len(valid), lora+head)
    grad_lora = math.sqrt(sum(x*x for x in aux["per_leaf"][:48]))
    grad_head = math.sqrt(sum(x*x for x in aux["per_leaf"][48:]))
    check(min(grad_lora, grad_head, main["norm"]) > 0., "missing real gradient")
    h4, pred = trace["h4"].detach(), trace["pred"].detach()
    future = out["future"].detach()
    del trace, out
    detached_trace, detached, _ = record(batch, True)
    exact(detached_trace["pred"], pred, "detach changed output")
    detached_grad = grad_info(detached["future"].sum()/len(valid), lora+head, allow_unused=True)
    check(not any(detached_grad["per_leaf"][:48]) and any(detached_grad["per_leaf"][48:]),
          "incorrect h4 detach")
    del detached_trace, detached
    ids = torch.arange(len(future), device=device)
    ids[valid] = valid.roll(1)
    losses = {}
    for field in ("action", "delta"):
        tr, changed, _ = record({**batch, field: batch[field][ids]})
        exact(tr["h4"], h4, field+" leaked into h4")
        exact(tr["pred"], pred, field+" leaked into prediction")
        loss = changed["future"].sum().item()
        losses[field] = loss
        if field == "delta":
            check(loss != future.sum().item(), "future target permutation left loss unchanged")
        else:
            exact(changed["future"], future, "action changed auxiliary loss")
        del tr, changed
    _, empty, _ = record({**batch, "future_mask": torch.zeros_like(valid_mask)})
    zero_grad = grad_info(empty["future"].sum(), lora+head)
    check(zero_grad["norm"] == 0. and empty["future"].sum().item() == 0., "masked auxiliary gradient")
    check(all(p.grad is None for p in model.parameters()) and frozen_hash(model) == orig, "probe mutated base")
    return dict(status="PASS", bench=model.bench, frozen_sha256=orig, frozen_unchanged=True,
                calls=calls, main_lora=main, aux_lora_norm=grad_lora, aux_head_norm=grad_head,
                aux_detail=aux, detached=detached_grad, empty_zero=True,
                valid_future=len(valid), reference=future.sum().item(), permuted=losses,
                h4=dict(shape=list(h4.shape), sha256=tensor_sha(h4)),
                prediction=dict(shape=list(pred.shape), sha256=tensor_sha(pred)))


def _factors(ema):
    check(len(ema) == 48, "expected A/B for 24 physical matrices")
    for x in ema:
        check(x.device.type == "cpu" and x.dtype == torch.float32 and torch.isfinite(x).all().item(),
              "expected finite FP32 CPU EMA")
    return [(ema[2*i].detach(), ema[2*i+1].detach()) for i in range(24)]


@torch.no_grad()
def merge(bench, ema, output_path):
    """Atomic, no clobber. Preserve source metadata, synchronize both E action aliases."""
    output = Path(output_path)
    check(output.resolve().is_relative_to(SHARED.parent), "export outside R13B")
    if output.exists():
        return verify_merge(bench, ema, output)
    state = original(bench)
    for name, (a, b) in zip(TARGETS, _factors(ema), strict=True):
        key = name + ".weight"
        w = state["student_action"][key]
        check(a.shape == (RANK, w.shape[1]) and b.shape == (w.shape[0], RANK), key)
        with torch.autocast("cpu", enabled=False):
            merged = w + b @ a
        check(not torch.equal(w, merged) and torch.isfinite(merged).all().item(), "unchanged or bad " + key)
        state["student_action"][key] = state["mot"]["mixtures.action." + key] = merged
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, prefix="."+output.name+".", delete=False)
    try:
        with tmp:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        del state
        report = verify_merge(bench, ema, tmp.name)
        os.link(tmp.name, output)
        fd = os.open(output.parent, os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return report


def _same_metadata(x, y, prefix):
    check(type(x) is type(y), "metadata type " + prefix)
    if isinstance(x, dict):
        check(x.keys() == y.keys(), "metadata keys " + prefix)
        for k, v in x.items():
            _same_metadata(v, y[k], prefix + "/" + str(k))
    elif isinstance(x, (tuple,list)):
        check(len(x) == len(y), "metadata length " + prefix)
        for i, v in enumerate(x):
            _same_metadata(v, y[i], prefix + "/" + str(i))
    elif torch.is_tensor(x):
        exact(x, y, prefix)
    else:
        check(x == y, "metadata " + prefix)


@torch.no_grad()
def verify_merge(bench, ema, output_path):
    """Reconstruct the target key set independently. Check the FP32 result and a separate FP64 contraction."""
    src = original(bench)
    dst = torch.load(output_path, map_location="cpu", mmap=True, weights_only=False)
    check(src.keys() == dst.keys(), "unexpected export payload")
    alias_count = aliases(dst)
    _factors(ema)
    expected = {f"blocks.{i}.self_attn.{op}.weight": (i-3)*8 + j*2
                for i in range(3, 9) for j, op in enumerate(("q", "k", "v", "o"))}
    unchanged, changed = 0, {}
    for group, items in src.items():
        if group not in ("student_action", "mot", "proprio_encoder", "step_condition"):
            _same_metadata(items, dst[group], group)
            continue
        check(items.keys() == dst[group].keys(), "mismatched E keys " + group)
        for key, w in items.items():
            x = dst[group][key]
            name = key.removeprefix("mixtures.action.")
            if name not in expected:
                exact(x, w, group + "." + key)
                unchanged += 1
                continue
            j = expected[name]
            a, b = ema[j], ema[j+1]
            check(x.shape == w.shape and a.shape == (32, w.shape[1]) and b.shape == (w.shape[0], 32),
                  "bad EMA shapes " + name)
            with torch.autocast("cpu", enabled=False):
                reference = torch.add(w, torch.mm(b, a))
            exact(x, reference, group + "." + key)
            if group == "student_action":
                check(x.data_ptr() == dst["mot"]["mixtures.action."+name].data_ptr(), "alias not shared")
                delta = x - w
                check(delta.count_nonzero().item() > 0, "no merge " + name)
                independent = torch.einsum("ir,rj->ij", b.double(), a.double())
                err = (x.double()-w.double()-independent).abs().max().item()
                check(math.isfinite(err) and err < 1e-6, f"independent FP64 audit failed {name}: {err}")
                changed[name] = dict(delta_l2=delta.norm().item(), max_fp64_error=err, sha256=tensor_sha(x))
    check(changed.keys() == expected.keys(), "not exactly 24 changed matrices")
    return dict(status="PASS", bench=bench, source_sha256=SPECS[bench][5], stats_sha256=SPECS[bench][6],
                sha256=sha(output_path), aliases=alias_count, unchanged=unchanged, changed=changed,
                ema_sha256=[tensor_sha(v) for v in ema], source_step=src["step"])


@torch.no_grad()
def compare_merge(model, batch, ema, output_path):
    """Report expected BF16 differences between two-linear and merged paths. Return canonical hashes."""
    _factors(ema)
    bench, device = model.bench, batch["context"].device
    checked = verify_merge(bench, ema, output_path)
    state = torch.load(output_path, map_location="cpu", mmap=True, weights_only=False)
    with torch.random.fork_rng(devices=[]):
        merged = Native(bench, state).to(device)
    originals = [p.detach().clone() for p in model.lora_params()]
    evaluations = {}
    try:
        for p, factor in zip(model.lora_params(), ema, strict=True):
            p.copy_(factor)
        for n in (2, 5):
            unmerged = deployment(model.net, batch, n)
            ref = deployment(merged, batch, n)
            delta = {}
            for key, v in ref.items():
                diff = (v.float()-unmerged[key].float()).abs()
                delta[key] = dict(mean_abs=diff.mean().item(), max_abs=diff.max().item(),
                                  l2=diff.norm().item(), different=int(diff.count_nonzero().item()))
            evaluations[str(n)] = dict(merged=hashes(ref), unmerged=hashes(unmerged), difference=delta)
    finally:
        for p, saved in zip(model.lora_params(), originals, strict=True):
            p.copy_(saved)
    return dict(status="PASS", bench=bench, deployment=evaluations, sha256=checked["sha256"],
                dtype="BF16 autocast" if device.type == "cuda" else "FP32 CPU")


@torch.no_grad()
def readback(bench, batch, output_path, comparison):
    """Invoke in a fresh process with the same batch, precision and device as compare_merge."""
    check(sha(output_path) == comparison["sha256"] and bench == comparison["bench"], "different export")
    device = batch["context"].device
    vae = REPO / "checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
    net, _ = elastic.load_elastic(output_path, vae, device=device)
    check(not any(p.requires_grad for p in net.parameters()) and not any(isinstance(m, LoRA) for m in net.modules()),
          "unexpected trainable or adapter on native readback")
    out = {}
    for n in (2, 5):
        out[str(n)] = hashes(deployment(net, batch, n))
        check(out[str(n)] == comparison["deployment"][str(n)]["merged"], f"native readback differs, N={n}")
    return dict(status="PASS", bench=bench, pid=os.getpid(), sha256=comparison["sha256"], traces=out)
