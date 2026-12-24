"""Compare the two tail implementations without training or modifying tensors."""

import os
import statistics
import torch
from common import OUT, save, read
from data30 import Frames, transfer
from devices import require
from model30 import load_model


@torch.inference_mode()
def compare():
    require(int(os.environ["L30_GPU"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = read(OUT / "checks/run_config.json")
    n = max(map(max, cfg["shards"]))
    model = load_model("M1", "cuda").eval()
    ds = Frames()
    b = transfer(ds[0, list(range(n))], ds.context("cuda"), "cuda")
    context = model.prefill(b)

    def call(pack):
        model.pack = pack
        return model.velocity(b["noise"], b["t"], context, "both")

    first = call(False)
    second = call(True)
    err = max(float((x - y).abs().max()) for x, y in zip(first, second))
    del context, first, second
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        context = model.prefill(b)
        for _ in range(5):
            call(True)
            call(False)
        samples = {True: [], False: []}
        for j in range(20):
            for flag in (bool(j % 2), not j % 2):
                before, after = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                before.record()
                call(flag)
                after.record()
                after.synchronize()
                samples[flag].append(before.elapsed_time(after))
    packed, serial = [statistics.median(samples[flag]) for flag in (True, False)]
    save(
        OUT / "checks/tail_speed.json",
        dict(
            sample_size=n,
            fp32_max_error=err,
            packed_ms=packed,
            serial_ms=serial,
            pack=packed < serial and err < 1e-5 and read(OUT / "checks/model_tests.json")["packed_eligible"],
        ),
    )


if __name__ == "__main__":
    compare()
