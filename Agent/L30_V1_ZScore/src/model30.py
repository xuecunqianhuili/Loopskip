"""Native Wan 30-layer visual backbone and 30 independent action blocks."""

from common import NATIVE, DIT, SHA, SHA_CFG, SEED, STATS, STEPS, OUT, read, save, digest, validate, bind
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from loopedwam.models.wan_video_dit import (
    WanVideoDiT,
    RMSNorm,
    precompute_freqs_cis_3d,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
    modulate,
    rope_apply,
    flash_attention,
)
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.donors import expert_configs, read_native_wan, fresh_interfaces, resize_action_tensor
from loopedwam.models.scheduler import WanContinuousFlowMatchScheduler
from loopedwam.models.loopedwam import masked_action_loss

FM = WanContinuousFlowMatchScheduler(1000, shift=1.0)
D, DC, RANK = 512, 3072, 128
INIT = NATIVE / "initial.pt"
IDENT = "L30-V1-native8960-direct-action-fm"


def initialize():
    assert digest(DIT) == SHA and digest(NATIVE / "config.json") == SHA_CFG
    assert list(NATIVE.glob("diffusion_pytorch_model*.safetensors")) == [DIT]
    raw = read_native_wan(NATIVE)
    with torch.device("meta"):
        model = L30("M0")
    expected = model.video.state_dict()
    assert set(raw) == set(expected)
    assert all(v.shape == expected[k].shape and v.dtype == torch.float32 for k, v in raw.items())
    ids = sorted({int(k.split(".")[1]) for k in raw if k.startswith("blocks.")})
    assert ids == list(range(30))
    target = model.action.state_dict()
    action = {}
    for k in sorted(ActionDiT.backbone_key_set(target)):
        # Some attention biases have the same shape in both experts. Never alias them.
        w = resize_action_tensor(raw[k], target[k].shape).contiguous()
        action[k] = w.clone() if w.data_ptr() == raw[k].data_ptr() else w
    encoder, head, prop = fresh_interfaces(7, 8, seed=SEED)
    for name, module in (("action_encoder", encoder), ("head", head)):
        action.update({name + "." + k: t for k, t in module.state_dict().items()})
    assert set(action) == set(target)
    params = {
        a + "." + k: w
        for a, state in (("video", raw), ("action", action), ("proprio", prop.state_dict()))
        for k, w in state.items()
    }
    assert len(params) == len({v.data_ptr() for v in params.values()})
    import hashlib

    fingerprints = {
        a: [
            hashlib.sha256(params[f"{a}.blocks.{i}.self_attn.q.weight"].numpy().tobytes()).hexdigest()
            for i in ids
        ]
        for a in ("video", "action")
    }
    assert all(len(set(h)) == 30 for h in fingerprints.values())
    for k, v in params.items():
        assert torch.isfinite(v).all(), k
    model.load_state_dict(params, strict=True, assign=True)
    meta = dict(architecture=IDENT, source=str(DIT), native_sha256=SHA, seed=SEED, **bind(read(STATS)))
    if not INIT.exists():
        tmp = INIT.with_suffix(".building")
        torch.save(dict(**meta, params=params), tmp)
        tmp.rename(INIT)
    else:
        old = torch.load(INIT, weights_only=True, mmap=True, map_location="cpu")
        assert all(old[k] == v for k, v in meta.items())
        assert set(old["params"]) == set(params) and all(
            torch.equal(old["params"][k], v) for k, v in params.items()
        )
    summary = dict(
        architecture=IDENT,
        source=str(DIT),
        sha256=SHA,
        config_sha256=SHA_CFG,
        bytes=DIT.stat().st_size,
        tensors=len(raw),
        blocks=ids,
        per_layer_q_sha256=fingerprints,
        init_sha256=digest(INIT),
        seed=SEED,
    )
    for name in ("M0", "M1"):
        with torch.device("meta"):
            m = L30(name)
        detail = {
            k: dict(trainable=p.requires_grad, n=p.numel(), shape=list(p.shape))
            for k, p in m.named_parameters()
        }
        save(OUT / f"checks/{name}_parameters.json", detail)
        summary[name] = dict(
            total=sum(p.numel() for p in m.parameters()),
            trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
            by_module={k: sum(p.numel() for p in mod.parameters()) for k, mod in m.named_children()},
        )
    assert summary["M1"]["trainable"] - summary["M0"]["trainable"] == 135168
    save(OUT / "checks/initialization.json", summary)
    print({k: v for k, v in summary.items() if k != "per_layer_q_sha256"})


class Reentry(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RMSNorm(D, eps=1e-6)
        self.A_re = nn.Linear(D, RANK, bias=False)
        self.B_re = nn.Linear(RANK, D, bias=False)
        nn.init.normal_(self.A_re.weight, std=0.02)
        nn.init.zeros_(self.B_re.weight)
        self.e2 = nn.Parameter(torch.zeros(DC))
        self.b2 = nn.Parameter(torch.zeros(D))

    def forward(self, anchor, first, c):
        u = anchor + self.B_re(self.A_re(self.norm(first)))
        return u, c + self.e2.view(1, 6, D).to(c.dtype)


def qkv(block, x, c, rot):
    shift, scale, gate, s2, g2, gate2 = (block.modulation.to(c.dtype) + c).chunk(6, 1)
    u = modulate(block.norm1(x), shift, scale)
    a = block.self_attn
    v = a.v(u)
    q = rope_apply(a.norm_q(a.q(u)), rot, block.num_heads).to(v.dtype)
    k = rope_apply(a.norm_k(a.k(u)), rot, block.num_heads).to(v.dtype)
    return q, k, v, gate, s2, g2, gate2


def cross_kv(block, ctx):
    ca = block.cross_attn
    v = ca.v(ctx)
    return ca.norm_k(ca.k(ctx)).to(v.dtype), v


def post(block, x, y, gate, shift, scale, gate2, tk, tv, mask):
    x = x + gate * block.self_attn.o(y)
    ca = block.cross_attn
    q = ca.norm_q(ca.q(block.norm3(x))).to(tv.dtype)
    x = x + ca.o(flash_attention(q, tk, tv, ca.num_heads, ctx_mask=mask))
    return x + gate2 * block.ffn(modulate(block.norm2(x), shift, scale))


def act_block(block, x, c, rot, vk, vv, tk, tv, mask):
    q, k, v, *mod = qkv(block, x, c, rot)
    y = flash_attention(q, torch.cat((vk, k), 1), torch.cat((vv, v), 1), block.num_heads)
    return post(block, x, y, *mod, tk, tv, mask)


class L30(nn.Module):
    def __init__(self, model):
        super().__init__()
        assert model in ("M0", "M1")
        v, a = expert_configs(7, num_layers=30)
        self.video = WanVideoDiT(**dict(v, ffn_dim=8960))
        self.action = ActionDiT(**a)
        self.proprio = nn.Linear(8, 4096)
        # The last video K/V precede the last video output. Freeze only unreachable parameters.
        self.video.head.requires_grad_(False)
        for name, p in self.video.blocks[-1].named_parameters():
            p.requires_grad_(
                name == "modulation" or name.startswith(("self_attn.k.", "self_attn.v.", "self_attn.norm_k."))
            )
        self.loop = Reentry() if model == "M1" else None
        self.name = model
        self.recompute = False
        self.pack = True
        self.trace = None

    def call(self, fn, *args):
        if self.recompute and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def prefill(self, b):
        """Clean first frame only. One visual sweep, with all cache entries on the autograd graph."""
        v = self.video
        ctx = torch.cat((b["context"], self.proprio(b["proprio"])[:, None].float()), 1)
        mask = torch.cat((b["mask"], torch.ones_like(b["mask"][:, :1])), 1)[:, None, None, :]
        lat = b["latents"].float()
        assert lat.shape[1:] == (16, 1, 28, 56)
        patches = v.patch_embedding(lat)
        rot = v.get_freqs(*patches.shape[-3:])
        x = patches.flatten(2).transpose(1, 2).contiguous()
        t0 = lat.new_zeros(len(x))
        # Every clean observation token uses time zero. Project once and broadcast.
        c = v.time_projection(v.time_embedding(sinusoidal_embedding_1d(v.freq_dim, t0))).unflatten(
            1, (6, 1536)
        )
        vc = v.text_embedding(ctx)
        cache = []
        for i, block in enumerate(v.blocks):
            q, k, value, *mod = qkv(block, x, c, rot)
            cache.append((k, value))
            if self.trace is not None:
                self.trace["video"].append((i, k.data_ptr(), value.data_ptr()))
            y = flash_attention(q, k, value, block.num_heads)
            x = self.call(post, block, x, y, *mod, *cross_kv(block, vc), mask)
        ac = self.action.text_embedding(ctx)
        text = tuple(cross_kv(block, ac) for block in self.action.blocks)
        return tuple(cache), text, mask

    def velocity(self, z, t, cond, mode, drop=None):
        """mode 'both' supervises two tails. drop is restricted to a read-only diagnostic."""
        assert mode in (1, 2, "both") and (mode == 1 or self.loop is not None)
        if drop is not None:
            assert mode == 2 and 10 <= drop < 20 and not self.training and not torch.is_grad_enabled()
        a = self.action
        cache, text, mask = cond
        ct = a.time_projection(a.time_embedding(sinusoidal_embedding_1d(a.freq_dim, t))).unflatten(1, (6, D))
        rot = a.get_freqs(z.shape[1])

        def span(x, lo, hi, c, r=1, double=False):
            def dup(arg):
                return torch.cat((arg, arg), 0) if double else arg

            time_cond = dup(c)
            attn_mask = dup(mask)
            for i in range(lo, hi):
                if r == 2 and i == drop:
                    continue
                k, v = cache[i]
                if self.trace is not None:
                    self.trace["action"].append(
                        (i, r, k.data_ptr(), v.data_ptr(), rot.data_ptr(), t.data_ptr(), c.data_ptr())
                    )
                x = self.call(
                    act_block,
                    a.blocks[i],
                    x,
                    time_cond,
                    rot,
                    dup(k),
                    dup(v),
                    dup(text[i][0]),
                    dup(text[i][1]),
                    attn_mask,
                )
            return x

        anchor = span(a.action_encoder(z), 0, 10, ct)
        first = span(anchor, 10, 20, ct)

        def tail(h, double=False):
            return a.head(span(h, 20, 30, ct, double=double)).float()

        if mode == 1:
            return tail(first)
        u, c2 = self.loop(anchor, first, ct)
        other = span(u, 10, 20, c2, r=2)
        second = first + self.loop.b2.sigmoid().to(first.dtype) * (other - first)
        if mode == 2:
            return tail(second)
        if self.pack:
            v1, v2 = tail(torch.cat((first, second), 0), True).chunk(2, 0)
        else:
            v1, v2 = tail(first), tail(second)
        delta = (second.detach().float() - first.detach().float()).flatten(1).norm(dim=-1)
        return v1, v2, delta / (first.detach().float().flatten(1).norm(dim=-1) + 1e-8)

    def forward(self, b):
        z = FM.add_noise(b["action"], b["noise"], b["t"])
        target = FM.training_target(b["action"], b["noise"], b["t"])
        coeff = FM.training_weight(b["t"]) * b["valid"].float()
        cond = self.prefill(b)

        def loss(v):
            return (masked_action_loss(v, target, b["pad"]) * coeff).sum()

        if self.loop is None:
            one = loss(self.velocity(z, b["t"], cond, 1))
            zero = one.new_zeros(())
            return one, torch.stack((one.detach(), zero, zero))
        v1, v2, delta = self.velocity(z, b["t"], cond, "both")
        one, two = loss(v1), loss(v2)
        return 0.4 * one + 0.6 * two, torch.stack((one.detach(), two.detach(), (delta * b["valid"]).sum()))


def load_model(name, device="cpu", path=None):
    raw = torch.load(path or INIT, map_location="cpu", mmap=True, weights_only=True)
    validate(raw)
    assert raw["architecture"] == IDENT and raw["native_sha256"] == SHA and raw["seed"] == SEED
    if path is not None:
        assert raw["name"] == name and raw["step"] == STEPS and raw["kind"] == "EMA"
    with torch.device("meta"):
        net = L30(name)
    if path is None and name == "M1":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            net.loop = Reentry()
        raw["params"].update({"loop." + k: x for k, x in net.loop.state_dict().items()})
    net.load_state_dict(raw["params"], strict=True, assign=True)
    net.video.freqs = precompute_freqs_cis_3d(128)
    net.action.freqs = precompute_freqs_cis(128)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert len({p.data_ptr() for p in net.parameters()}) == len(list(net.parameters()))
    return net.to(device)


if __name__ == "__main__":
    initialize()
