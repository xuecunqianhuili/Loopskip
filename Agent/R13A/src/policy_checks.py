"""Structural CPU checks only. Uses no E policy, no environment, cannot unlock Step-0 or full."""
import json
import warnings

import numpy as np
import torch

from policy13 import (OUT, SPECS, StaticPolicy, Policy, stage, prepare, package, GR1_GROUPS,
                      TEXT, WAN, load_streaming_t5, require, info, file_sha, PATHS, slots, DROP)
from policy_audit import Trace, ExplicitOracle, native_call, EXPECTED
from loopedwam.models.loopedwam import LoopedWAM
from loopedwam.models.elastic import LoopedWAME
from loopedwam.models.donors import expert_configs, WanVideoDiT, ActionDiT
from loopedwam.data.text import PromptEncoder, DEFAULT_PROMPT
from loopedwam.data.normalizer import MODES, load_normalizers


class FixtureBackbone(LoopedWAM):
    def encode_image(self, image):
        summary = torch.nn.functional.adaptive_avg_pool2d(image.float(), (4, 4))
        return summary.repeat(1, 6, 1, 1)[:, :16].unsqueeze(2).contiguous()


def test(bench):
    name, dim, prefix, _, expected = SPECS[bench]
    stats = OUT / "weights" / ("robocasa_gr1" if bench == "gr1" else "robotwin50") / "LoopedWAM-E/dataset_stats.json"
    require(file_sha(stats) == expected, "stats sha")
    text = "test instruction"
    sample = torch.arange(256 * 256 * 3).byte().numpy().reshape(256, 256, 3)
    if bench == "gr1":
        obs = {TEXT: [text], "video.ego_view": np.stack((sample[::-1], sample))[None, ...]}
        obs.update({"state." + name: np.linspace(-1., 1., d*2).reshape(1, 2, d) for name, d in GR1_GROUPS})
    else:
        obs = dict(observation={k + "_camera": {"rgb": np.roll(sample, i, axis=0)}
                                for i, k in enumerate(("left", "right", "head"))},
                   joint_action={"vector": np.linspace(-1., 1., 14)})
    torch.manual_seed(34)
    video, action = expert_configs(dim)
    for cfg in (video, action):
        cfg.update(hidden_dim=32, ffn_dim=48, num_heads=2, attn_head_dim=24, freq_dim=32)
    backbone = FixtureBackbone(WanVideoDiT(**video), ActionDiT(**action), torch.nn.Identity(), dim)
    model = LoopedWAME(backbone).eval().requires_grad_(False)
    policy = object.__new__(Policy)
    policy.model, policy.elastic, policy.seed, policy.action_dim = model, True, 42, dim
    policy.normalizer = load_normalizers(stats, MODES[name])
    policy.text = PromptEncoder(WAN, "cpu")
    policy.text.memo[DEFAULT_PROMPT.format(task=text)] = (torch.randn(128, 4096).bfloat16(), torch.ones(128).bool())
    adapter = object.__new__(StaticPolicy)
    adapter.base, adapter.device, adapter.bench, adapter.t5 = policy, torch.device("cpu"), bench, "fixture"

    def baseline(inner):
        if bench == "gr1":
            return native_call(bench, inner, obs, text)
        # The native Twin image operation explicitly uses CUDA; the CPU test starts at its policy input.
        image, state = prepare(bench, obs, text, torch.device("cpu"))
        return package(bench, inner(image, state, text))

    result = dict(mode=MODES[name], dim=dim, E=prefix, stats_sha256=expected, paths={})
    for kind, norm in policy.normalizer.items():
        result[kind] = dict(scale=info(norm.scale), offset=info(norm.offset))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA is not available.*")
        for path in PATHS:
            r, q = Trace(model), Trace(model)
            reference = adapter._configure(path, ExplicitOracle(model, True) if path == "B" else None)
            r.run(path, lambda: baseline(reference))
            command, meta = [None], {}
            def prediction():
                command[0], data = adapter.predict(path, obs, text)
                meta.update(data)
                return command[0]
            q.run(path, prediction)
            digest = r.compare(q, path)
            require(r.records["noise"] == meta["noise"], "noise mismatch")
            require(tuple(s for s, _ in EXPECTED[path]) == slots(PATHS[path][0], DROP if path == "B" else ()),
                    "route mismatch")
            if path == "A":
                oracle = Trace(model)
                oracle.run(path, lambda: baseline(adapter._configure(path, ExplicitOracle(model, False))))
                result["empty_equals_A"] = r.compare(oracle, path)
            timed = Trace(model)
            timed.run(path, lambda: adapter.predict(path, obs, text, timed=True)[0])
            q.compare(timed, "timed")
            result["paths"][path] = dict(trace_sha256=digest, calls=len(r.reads), noise=meta["noise"],
                                         slots=meta["reads"][:len(EXPECTED[path])])
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    payload = dict(test="CPU reduced-width non-policy fixtures. No simulator. NOT a gate.",
                   torch=torch.__version__, numpy=np.__version__, gr1=test("gr1"), twin=test("twin"))
    text = PromptEncoder(WAN, "cpu")
    load_streaming_t5(text, torch.device("cpu"))
    payload["frozen_T5"] = dict(count=sum(p.numel() for p in text.encoder.parameters()),
                                tokenizer_vocab=text.tokenizer.vocab_size,
                                layers=len(text.encoder.blocks))
    # CPU hook lifecycle and exactness, independent of the real encoder's memory placement.
    from loopedwam.models.wan_video_text_encoder import WanTextEncoder
    tiny = WanTextEncoder(vocab=128, dim=24, dim_attn=24, dim_ffn=48, num_heads=2, num_layers=2)
    tiny.eval().requires_grad_(False).bfloat16()
    ids = torch.arange(32).reshape(1, -1)
    baseline = info(tiny(ids))
    for layer in (tiny.token_embedding, *tiny.blocks, tiny.norm):
        stage(layer, torch.device("cpu"))
    require(info(tiny(ids)) == info(tiny(ids)) == baseline, "T5 hooks altered a tensor")
    payload["cpu_t5_hook_test"] = baseline
    print(json.dumps(payload, sort_keys=True, indent=2))
