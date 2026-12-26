"""Unscored CPU check on full E+VAE, a real demonstration and its frozen native text cache.
Exercise the exact code used for the graph body, eagerly. No NVIDIA runtime or simulation.
"""
import sys, os
from pathlib import Path
from unittest.mock import patch
import contextlib

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import service, fastpath, domain_data, text13
from protocol import *
import numpy as np
import torch
from experiments.robotwin.loopedwam_policy import deploy_policy as twin

require(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_available(), "CPU only")
torch.set_num_threads(1)
ds = domain_data.Dataset()
for e in range(100):
    pid = int(ds.prompt_id[ds.starts[e]]) if TWIN else ds.read(e,0)["prompt_id"]
    offset = int(text13.offsets()[pid])
    if offset >= 0 and text13.textfile(offset // 128).with_suffix(".ok").is_file():
        break
else:
    raise ValueError("no cached demonstration")
ctx, mask = text13.features(np.array([pid]))
prompt = ds.prompts[pid]
text = prompt.removeprefix(service.DEFAULT_PROMPT.format(task=""))
require(service.DEFAULT_PROMPT.format(task=text) == prompt, "wrong text template")
if TWIN:
    views = [domain_data.rgb(domain_data.video_path(e, k), [0], ds.lengths[e])[0] for k in domain_data.CAMS]
    obs = {"observation": {k+"_camera": {"rgb": img} for k, img in zip(["head","left","right"],views)},
           "joint_action": {"vector": ds.states[ds.starts[e]].copy()}}
    # The official Twin adapter hardcodes CUDA. On CPU compare at the input of Policy.__call__.
    twin.packed_image = lambda x: service.policy.prepare(B, x, text, torch.device("cpu"))[0]
else:
    row = ds.read(e, 0)
    obs = {"video.ego_view": row["image"][None, None], service.policy.TEXT: [text]}
    i = 0
    for name, n in service.policy.GR1_GROUPS:
        obs["state." + name] = row["state"][None,None,i:i+n].astype(np.float64)
        i += n

model = receipt("E")
print(stamp(), BENCH, "CPU verification, base", model, "demo", e, flush=True)
ep = service.Endpoint.__new__(service.Endpoint)
ep.model_receipt = model
service.policy.StaticPolicy.__init__(ep, B, Path(model["weights"]), STATS, device="cpu")
ep.base.text.memo[prompt] = (ctx[0], mask[0])
print(stamp(), "loaded official E and frozen VAE", flush=True)

class CpuBody:
    """Here the host launch calls the original math exactly once in CPU FP32."""
    def __init__(self):
        self.graphs = {}
        self.stream = self
        self.capturing = False
    def wait_stream(self, s):
        pass
    def active(self):
        return contextlib.nullcontext()
    def capture(self, key, fn, width, *, stream):
        self.graphs[key] = fn
    def launch(self, key):
        self.capturing = True
        self.graphs[key]()
        self.capturing = False
    def release(self, key):
        del self.graphs[key]

with patch.object(fastpath, "HostRank", CpuBody), patch.object(torch.cuda, "current_stream", CpuBody):
    fast = fastpath.Accelerated(ep, audit=True)
    proof = fast.step0(obs, text)
    evidence = proof["paths"]["C"]
    assert proof["acceleration"]["equal_tensors"] == 156
    verdict = dict(bench=BENCH, demo=e, frame=0, checkpoint=model, status="PASS",
                   mode="CPU FP32, graph body eager, frozen prompt, unscored",
                   graph_tested=False, native_gpu_gate=False, simulated=False, full_allowed=False,
                   compared=proof["acceleration"]["equal_tensors"], prompt_sha256=service.sha_text(prompt),
                   trace=evidence["trace_sha256"], command=evidence["io"]["command"],
                   input=service.worker.describe(B, obs), backend=sig(backend()), time=stamp())
    print(canonical(verdict))
    write(OUT/"shared/accel/checks"/("offline-"+BENCH+"-"+str(time.time_ns())+".json"), verdict)
    fast.close()
