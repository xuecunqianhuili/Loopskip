"""No simulator, network listener, checkpoint or CUDA context. Test the shared harness boundary."""

from common import OUT, HARNESS, R05, save, digest
from evaluate import verify_harness
from inference import initial_noise
from adapter.harness import WAMServer
from adapter.eval_libero import SUITES, MAX_STEPS, SETTLING_STEPS, NOOP
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import hashlib
import sys
import torch
import vla_eval


def run():
    version = verify_harness()
    sources = {
        "rendering.py": "bfba3a30ab05fdc0e805b879d1310ba9dd91eea1f86bbb5abdd6d115623b26a1",
        "harness.py": "5cc3510e7330c6d2c3377015ebad6524d7adc0e8d411ed3985044783b6985deb",
        "eval_libero.py": "a640490ea1e5761565fddd73ed2d011a66c59a3028dc765848537c0ee2adccc3",
    }
    for name, expected in sources.items():
        assert digest(R05 / "work/loopskip/wam" / name) == expected
    save(OUT / "checks/adapter_source.json", sources)
    assert Path(vla_eval.__file__).resolve().is_relative_to(HARNESS / "src")
    assert not [
        k
        for k, v in list(sys.modules.items())
        if k.split(".")[0].lower() in ("easywam", "loopskip")
        or "/home/jmguo/code/EasyWAM" in str(getattr(v, "__file__", ""))
    ]
    assert tuple(MAX_STEPS[s] for s in SUITES) == (400, 400, 400, 700)
    assert SETTLING_STEPS == 30 and list(NOOP) == [0.0] * 6 + [-1.0]
    z = initial_noise(4, "cpu")
    noise_sha = hashlib.sha256(z[:1].numpy().tobytes()).hexdigest()
    assert noise_sha == "dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5"
    assert torch.equal(z, initial_noise(1, "cpu").expand(4, -1, -1))

    class Interface:
        exec_prefix = 10
        action_horizon = 32

        def predict_many(self, inputs):
            result = []
            for img, state, name, delta in inputs:
                assert img.shape == (3, 224, 448) and state.shape == (8,)
                a = np.zeros((32, 7), np.float32)
                a[:, 6] = state[0]
                result.append((a, dict(inference_batch=len(inputs))))
            return result

    server = WAMServer(Interface(), False, batch_size=4, wait_ms=15)
    assert server.chunk_size == 10 and server.query_graphs is None and server.max_batch_size == 4
    sessions = [SimpleNamespace(session_id=str(i)) for i in range(4)]
    for i, ctx in enumerate(sessions):
        server.sessions[ctx.session_id] = ("libero_10", 0, i)
        server.traces[server.sessions[ctx.session_id]] = []

    def sample(i, step):
        return dict(
            physical_step=step,
            images={n: np.zeros((256, 256, 3), np.uint8) for n in ("agentview", "wrist")},
            task_description="interface test",
            states=np.full(8, i % 2, np.float32),
            contact_delta=0.0,
        )

    out = server.predict_batch([sample(i, 0) for i in range(4)], sessions)
    assert [x["actions"][0, 6] for x in out] == [1.0, -1.0, 1.0, -1.0]
    server.predict_batch([sample(3, 10), sample(0, 10)], [sessions[3], sessions[0]])
    assert list(map(len, server.traces.values())) == [2, 1, 1, 2]
    assert not torch.cuda.is_initialized()
    save(
        OUT / "checks/dependencies.json",
        dict(
            interpreter=sys.executable,
            version=version,
            harness=vla_eval.__file__,
            adapter=sys.modules["adapter.harness"].__file__,
            easywam_modules=[],
            cuda_initialized=False,
            scope="interface only, four synthetic sessions, no policy, no episodes",
            noise_sha256=noise_sha,
        ),
    )


if __name__ == "__main__":
    run()
