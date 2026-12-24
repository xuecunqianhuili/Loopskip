"""Inherited Unix socket only. Each message contains one B1 plan or one episode boundary."""

import importlib, sys, time, traceback, os
from multiprocessing.connection import Connection
import numpy as np


class Captured(BaseException):
    pass


def main():
    import ctypes, signal

    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() == 1:
        raise SystemExit("worker missing")
    _, fd, b, task, cond, count, start, kind = sys.argv
    link = Connection(int(fd))
    if b == "twin" and kind == "step0":
        # Reuse only the verified native probe, never a previous policy response or a cold rollout.
        from pathlib import Path
        import hashlib, json

        store = Path(os.environ["OUT"]) / "checks/twin_initial" / task / cond
        captures = list(store.glob("*/input.json"))
        if len(captures) == 1:
            f = captures[0]
            raw = f.read_bytes()
            if hashlib.sha256(raw).hexdigest() != f.parent.name:
                raise ValueError("damaged probe")
            meta = json.loads(raw)
            if meta["uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]:
                if (meta["task"], meta["condition"], meta["trial"]) != (task, cond, 0):
                    raise ValueError("invalid trial")
                with np.load(f.with_suffix(".npz"), allow_pickle=False) as a:
                    obs = {
                        "observation": {k: {"rgb": a[k]} for k in ("head_camera", "left_camera", "right_camera")},
                        "joint_action": {"vector": a["state"]},
                    }

                def validate(d, ref):
                    if isinstance(d, dict):
                        for k, v in d.items():
                            validate(v, ref[k])
                    elif (
                        str(d.dtype) != ref["dtype"]
                        or list(d.shape) != ref["shape"]
                        or hashlib.sha256(d.tobytes()).hexdigest() != ref["sha256"]
                    ):
                        raise ValueError("probe bytes")

                validate(obs, meta["obs"])
                print("verified native Step-0 observation", f, flush=True)
                link.send(("plan", 0, [], obs, meta["instruction"], meta["info"]))
                if link.recv() is not None:
                    raise ValueError("probe cannot receive actions")
                link.send(("done",))
                return
    sim = importlib.import_module(b + "_sim")
    commands = []

    def drain():
        ret = list(commands)
        commands.clear()
        return ret

    def audit(i, command):
        commands.append((int(i), np.asarray(command).copy()))

    def plan(i, obs, text, info):
        link.send(("plan", int(i), drain(), obs, str(text), info))
        result = link.recv()
        if result is None:
            raise Captured()
        return result

    def commit(i, success, steps, termination):
        link.send(("commit", int(i), drain(), bool(success), int(steps), str(termination)))
        if link.recv() != "ack":
            raise ValueError("missing durable commit")

    try:
        kw = {} if b == "gr1" else {"condition": cond}
        sim.run(task, int(count), plan, commit, start=int(start), audit=audit, **kw)
    except Captured:
        pass
    link.send(("done",))
    link.close()


if __name__ == "__main__":
    main()
