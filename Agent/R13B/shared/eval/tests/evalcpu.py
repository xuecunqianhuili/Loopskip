import os, sys, copy

sys.path.insert(0, os.environ["OUT"] + "/shared/eval")
from protocol import *
import service as svc
import run
import metrics
import torch
from torch import nn
import numpy as np
from loopedwam.models.donors import expert_configs
from loopedwam.models.wan_video_dit import WanVideoDiT
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.loopedwam import LoopedWAM
from loopedwam.models.elastic import LoopedWAME
from loopedwam.data.text import PromptEncoder
from loopedwam.data.normalizer import load_normalizers, MODES
from experiments.robotwin.loopedwam_policy import deploy_policy as twin

torch.manual_seed(42)
assert not torch.cuda.is_available()
torch.set_num_threads(1)
torch.cuda.synchronize = lambda: None
v, a = expert_configs(DIM)
for cfg in (v, a):
    cfg.update(hidden_dim=32, ffn_dim=48, num_heads=2, attn_head_dim=24, freq_dim=32)
parent = LoopedWAM(WanVideoDiT(**v), ActionDiT(**a), nn.Identity(), DIM)
fixed = torch.randn(1, 16, 1, 4, 4)
parent.encode_image = lambda image: fixed
p = svc.Endpoint.__new__(svc.Endpoint)
p.bench = B
p.model_receipt = receipt("E", False)
p.device = torch.device("cpu")
p.t5 = "cpu-test-only"
base = p.base = svc.policy.Policy.__new__(svc.policy.Policy)
base.model = LoopedWAME(parent).eval().requires_grad_(False)
base.normalizer = load_normalizers(STATS, MODES[BENCH])
base.action_dim = DIM
base.action_loops = 4
base.elastic = True
base.steps = 2
base.seed = 42
base.text = PromptEncoder("", device="cpu")
text = "test"
base.text.memo[svc.DEFAULT_PROMPT.format(task=text)] = (
    torch.randn(128, 4096),
    torch.ones(128, dtype=torch.bool),
)
if TWIN:
    obs = {
        "observation": {
            k + "_camera": {"rgb": np.zeros((240, 320, 3), np.uint8)} for k in ("head", "left", "right")
        },
        "joint_action": {"vector": np.zeros(14, np.float32)},
    }
    twin.packed_image = lambda x: svc.policy.prepare(B, x, text, p.device)[0]
else:
    obs = {"video.ego_view": np.zeros((1, 1, 256, 256, 3), np.uint8), svc.policy.TEXT: [text]}
    for k, d in svc.policy.GR1_GROUPS:
        obs["state." + k] = np.zeros((1, 1, d), np.float32)
a = p.step0(obs, text)
cmd, parts = svc.replay(p, obs, text)
assert svc.policy.io_summary(B, obs, text, cmd) == a["paths"]["C"]["io"]
print("PASS CPU reduced policy synthetic C step0/replay", B, len(parts), a["paths"]["C"]["trace_sha256"])


def records():
    old = next((A / "checks" / B).glob("407*" if TWIN else "e88*"))
    frozen = next((A / "plans" / B).glob("407*" if TWIN else "e88*"))
    loc = old / "C"
    for c in SAMPLES:
        for rep in (1, 2):
            sample = L.load(L.rowfile(old, "C", c, 0, rep))
            t = sample["trial"]
            metrics.check_record(sample, t, old.name, "cold", rep)
            if rep == 1:
                first = sample
            else:
                metrics.compare_cold(first, sample, "record")
        sample["plans"][0]["io"]["reads"][0][0] = 1
        try:
            metrics.compare_cold(first, sample, "altered")
        except metrics.Drift:
            pass
        else:
            raise ValueError("missed drift")
    print("PASS C compatibility with native R13A engineering record schema and catches edited slot")


records()
a = {
    str(i): dict(task="x", mode="clean", success=i < 5, seconds=3, planning=1, plans=1, steps=1)
    for i in range(8)
}
b = copy.deepcopy(a)
for k in ("1", "2", "3", "6"):
    b[k]["success"] = not b[k]["success"]
delta = metrics.summarize(a, b)["clean"]["paired"]
assert delta["W"] == 3 and delta["L"] == 1 and delta["exact_mcnemar_two_sided_p"] == 0.625
for x, y in [(a, b), (b, a)]:
    test = copy.deepcopy(x)
    del test["3"]
    for u, v in [(test, y), (y, test)]:
        try:
            metrics.summarize(u, v)
        except ValueError:
            pass
        else:
            raise ValueError("missing key")
print("PASS synthetic exact pairing, extra/missing")
