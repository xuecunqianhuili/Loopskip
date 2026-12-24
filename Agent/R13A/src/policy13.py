"""R13A B1, one frame and one official noise draw per call. See policy_audit for Step-0."""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parents[1]
REPO = OUT.parents[1]
OFFICIAL = REPO / "third_git/LoopedWAM"
WAN = REPO / "checkpoints/Wan2.1-T2V-1.3B"
sys.path[:0] = [str(OFFICIAL / "src"), str(OFFICIAL)]
from loopedwam.data.robocasa_gr1 import GR1_GROUPS
from loopedwam.models import elastic
from loopedwam.models.loopedwam import ELASTIC_FORMATS
from loopedwam.policy import Policy

SPECS = {
    "gr1": ("robocasa_gr1", 29, 12,
            "1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932",
            "4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544"),
    "twin": ("robotwin", 14, 24,
             "07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e",
             "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"),
}
PATHS = {"C": (4, 2), "A": (2, 2), "B": (2, 2), "S": (4, 5)}
CALLS = {"C": 60, "A": 36, "B": 30, "S": 150}
DROP = (21, 23, 25)
TEXT = "annotation.human.coarse_action"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def snapshot(tensor):
    """Preserve BF16 and signed-zero bits. SHA over contiguous native bytes only."""
    y = torch.as_tensor(tensor).detach().cpu().contiguous()
    bits = y.reshape(-1).view(torch.uint8).numpy().tobytes()
    numbers = y.float().numpy() if y.dtype == torch.bfloat16 else y.numpy()
    require(np.isfinite(numbers).all(), "non-finite tensor")
    return dict(shape=list(y.shape), dtype=str(y.dtype).removeprefix("torch."),
                min=numbers.min().item(), max=numbers.max().item(),
                sha256=hashlib.sha256(bits).hexdigest()), bits


def info(tensor):
    return snapshot(tensor)[0]


def io_summary(bench, obs, text, cmd):
    if bench == "gr1":
        raw = {k: info(obs[k]) for k in ["video.ego_view", *("state." + g for g, _ in GR1_GROUPS)]}
        sent = {k: info(v) for k, v in cmd.items()}
    else:
        raw = {name: info(obs["observation"][name]["rgb"])
               for name in ("head_camera", "left_camera", "right_camera")}
        raw["joint_action.vector"] = info(obs["joint_action"]["vector"])
        sent = {"qpos": info(cmd)}
    return dict(raw=raw, instruction=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(), command=sent)


def stage(module, device):
    # Keep the original mmap tensors. A CUDA copy lives only through this module's forward.
    cpu = module.state_dict()

    def enter(layer, _inputs):
        layer.to(device)

    def leave(layer, _inputs, _out):
        layer.load_state_dict(cpu, strict=True, assign=True)
        if device.type == "cuda" and isinstance(layer, torch.nn.Embedding):
            # Avoid keeping the 2 GiB vocabulary allocation while executing the policy.
            torch.cuda.empty_cache()

    module.register_forward_pre_hook(enter)
    module.register_forward_hook(leave, always_call=True)


def load_streaming_t5(text, device, *, resident=False):
    """Native Wan T5 arithmetic. Select resident or single-layer placement before the first request."""
    from loopedwam.models.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
    with torch.device("meta"):
        encoder = WanTextEncoder()
    state = torch.load(WAN / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu",
                       mmap=True, weights_only=True)
    require(all(t.dtype == torch.bfloat16 for t in state.values()), "expected native BF16 T5")
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder.eval().requires_grad_(False)
    if resident:
        encoder.to(device=device, dtype=torch.bfloat16)
    elif device.type == "cuda":
        for module in (encoder.token_embedding, *encoder.blocks, encoder.norm):
            stage(module, device)
    text.tokenizer = HuggingfaceTokenizer(name=str(WAN / "google/umt5-xxl"), seq_len=128, clean="whitespace")
    text.encoder = encoder


def slots(k, deleted=()):
    # Keep original virtual indices. Matches R11 paths11.py:_plan.
    keep = (*range(3), *range(3 + (4 - k) * 6, 30))
    return tuple(i for i in keep if i not in deleted)


class StaticRoute:
    """Request-scoped view. Original inference, prefill and schedule use this velocity function."""
    infer_action = elastic.LoopedWAME.infer_action
    rollout = elastic.LoopedWAME.rollout

    def __init__(self, net, path, audit):
        self.net = net
        self.k, self.n = PATHS[path]
        self.slots = slots(self.k, DROP if path == "B" else ())
        self.reads = []
        self.noise = None
        self.audit = audit
        self.prefills = 0

    def __getattr__(self, key):
        return getattr(self.net, key)

    def prefill(self, sample):
        self.prefills += 1
        return self.net.prefill(sample)

    def velocity(self, z, tau, conditioning, cache, *, loops, d, native_timestep):
        require((loops, d) == (self.k, 1 / self.n), "incorrect native schedule")
        if self.audit and not self.reads:
            self.noise = info(z)
        net = self.net
        mot, expert = net.student, net.student_action
        _, mask, text_kv = conditioning
        t = expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim, native_timestep))
        tmod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
        tmod = tmod + net.step_condition(tau.new_full(tau.shape, d))
        x = expert.action_encoder(z)
        freqs = expert.get_freqs(z.shape[1])
        schedule = mot.virtual_schedule()
        for slot in self.slots:
            physical = schedule[slot][1]
            x = elastic._block(mot, physical, slot, x, freqs, tmod, mask, *cache, text_kv)
            self.reads.append((slot, physical))
        return expert.post(x)


def prepare(bench, obs, text, device):
    if bench == "gr1":
        raw = np.asarray(obs["video.ego_view"])
        require(raw.ndim in (4, 5) and len(raw) == 1, "expected B1 ego video")
        frame = np.array(raw.reshape(-1, *raw.shape[-3:])[-1], dtype=np.uint8, copy=True)
        require(frame.shape == (256, 256, 3), "wrong GR1 ego view")
        image = (torch.from_numpy(frame).permute(2, 0, 1).float() / 255 * 2 - 1).bfloat16()
        state = np.concatenate([np.asarray(obs["state." + group], np.float32).reshape(-1, dim)[-1]
                                for group, dim in GR1_GROUPS])
        phrase = obs[TEXT]
        require(text == (phrase if isinstance(phrase, str) else str(phrase[0])), "GR1 text mismatch")
    else:
        def resize(camera, size):
            rgb = np.asarray(obs["observation"][camera]["rgb"]).astype(np.uint8)
            return np.asarray(Image.fromarray(rgb, "RGB").resize(size, Image.BILINEAR), np.uint8)
        wrists = np.concatenate([resize(s + "_camera", (160, 128)) for s in ("left", "right")], 1)
        packed = np.concatenate((resize("head_camera", (320, 256)), wrists), 0)
        image = torch.from_numpy(packed).permute(2, 0, 1).to(device, torch.bfloat16) * (2.0 / 255.0) - 1.0
        state = np.asarray(obs["joint_action"]["vector"], np.float32)
    require(state.shape == (SPECS[bench][1],) and np.isfinite(state).all(), "invalid proprioception")
    return image, state


def package(bench, chunk):
    require(chunk.shape == (32, SPECS[bench][1]) and chunk.dtype == np.float32
            and np.isfinite(chunk).all(), "invalid physical action chunk")
    if bench == "twin":
        return np.ascontiguousarray(chunk[:24])
    result, start = {}, 0
    for group, size in GR1_GROUPS:
        result["action." + group] = np.ascontiguousarray(chunk[None, :12, start:start + size])
        start += size
    return result


class StaticPolicy:
    def __init__(self, bench, checkpoint, stats, device="cuda:0"):
        benchmark, dim, _, cksha, statsha = SPECS[bench]
        require(file_sha(stats) == statsha, "statistics checksum mismatch")
        require(file_sha(checkpoint) == cksha, "checkpoint checksum mismatch")
        header = torch.load(checkpoint, weights_only=False, mmap=True, map_location="cpu")
        require(header["format_version"] == ELASTIC_FORMATS[benchmark] and "student_action" in header,
                "wrong E format")
        del header
        self.bench = bench
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        self.base = Policy(checkpoint, stats, WAN / "Wan2.1_VAE.pth", WAN, benchmark=benchmark,
                           seed=42, device=device, action_loops=4, steps=2)
        model = self.base.model
        require(self.base.elastic and model.parent.action_dim == model.parent.proprio_dim == dim,
                "wrong policy dimensions")
        require(len(model.student.virtual_schedule()) == 30 and elastic.ACTION_HORIZON == 32,
                "wrong depth/horizon")
        require(all(t.scale.shape == t.offset.shape == (dim,) for t in self.base.normalizer.values()),
                "wrong statistics dimensions")
        mode = os.getenv("R13_NATIVE_T5", "0")
        require(mode in ("0", "1"), "R13_NATIVE_T5 must be 0 (layer-wise) or 1 (resident)")
        self.t5 = "resident" if mode == "1" else "layer-wise"
        load_streaming_t5(self.base.text, self.device, resident=(mode == "1"))

    def _configure(self, path, route=None):
        policy = copy.copy(self.base)
        policy.action_loops, policy.steps = PATHS[path]
        if route is not None:
            policy.model = route
        return policy

    def predict(self, path, obs, text, *, timed=False):
        image, state = prepare(self.bench, obs, text, self.device)
        route = StaticRoute(self.base.model, path, not timed)
        chunk = self._configure(path, route)(image, state, text)
        command = package(self.bench, chunk)
        require(route.prefills == 1 and len(route.reads) == CALLS[path], "unexpected invocation counts")
        if timed:
            return command, {}
        _, _, prefix, cksha, statsha = SPECS[self.bench]
        meta = io_summary(self.bench, obs, text, command)
        meta.update(path=path, K=route.k, N=route.n, d=1 / route.n, Kv=4, H=32, E=prefix,
                    slot=0, B=1, t5=self.t5, prefills=route.prefills, action_blocks=len(route.reads),
                    reads=[list(pair) for pair in route.reads], seed=42, noise=route.noise,
                    image=info(image), state=info(state), chunk=info(chunk),
                    checkpoint_sha256=cksha, stats_sha256=statsha)
        return command, meta

    def step0(self, obs, text):
        from policy_audit import step0
        return step0(self, obs, text)
