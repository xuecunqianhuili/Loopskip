"""Load only the pinned harness B1 server, its sharder and the UltraFast CUDA graph driver."""
from common13 import OUT, require, sha
import importlib.util
import sys
import subprocess

ACCEL = OUT / "shared/accel"
UF = ACCEL / "vendor/ultrafast"
REV = "582229304b28c576f6187780c3dbcff95a3f6b34"
RUNTIME = UF / "RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py"
SHA256 = "ccfc243570762d65acb62b7042dfcb9e9232c87c91c36289dbe96b27e3413030"
require(sha(RUNTIME) == SHA256, "unexpected UltraFast driver")
require(subprocess.check_output(["git", "-C", str(UF), "rev-parse", "HEAD"], text=True).strip() == REV,
        "unexpected UltraFast revision")
sys.path.insert(0, str(ACCEL / "harness"))
try:
    import native_harness as harness
finally:
    del sys.path[0]
require(harness.provenance()["commit"] == "a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8", "harness pin")
spec = importlib.util.spec_from_file_location("r13_ultrafast_graphs", RUNTIME)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def backend():
    return dict(harness=harness.provenance(),
                ultrafast=dict(rev=REV, driver=str(RUNTIME.relative_to(UF)), sha256=SHA256,
                               api="Rank.capture/launch/release", width=None, mode="single-GPU host launch"),
                batch=1, graph="LoopedWAM-E prefill + N2 rollout", dynamic_batch=False)
