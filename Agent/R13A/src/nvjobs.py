"""Attribute VRAM to this worker's process group, including EGL graphics-only PIDs."""

import ctypes as c, os

lib = c.CDLL("libnvidia-ml.so.1")


class Proc(c.Structure):
    _fields_ = [("pid", c.c_uint), ("used", c.c_uint64), ("gpu", c.c_uint), ("compute", c.c_uint)]


def own_usage(uuid, pgid):
    assert lib.nvmlInit_v2() == 0
    handle = c.c_void_p()
    assert lib.nvmlDeviceGetHandleByUUID(uuid.encode(), c.byref(handle)) == 0
    result = {}
    try:
        for kernel in [lib.nvmlDeviceGetComputeRunningProcesses_v3, lib.nvmlDeviceGetGraphicsRunningProcesses_v3]:
            size = c.c_uint(256)
            arr = (Proc * 256)()
            assert kernel(handle, c.byref(size), arr) == 0
            for x in arr[: size.value]:
                try:
                    if pgid is None or os.getpgid(x.pid) == pgid:
                        result[x.pid] = max(result.get(x.pid, 0), x.used >> 20)
                except ProcessLookupError:
                    pass
    finally:
        lib.nvmlShutdown()
    return result


if __name__ == "__main__":
    import time, json, sys
    from pathlib import Path
    from resources import OUT, now

    b, supervisor = sys.argv[1:]
    with (OUT / "logs" / f"{b}_nvml.jsonl").open("a") as f:
        while Path("/proc", supervisor).exists():
            kids = Path(f"/proc/{supervisor}/task/{supervisor}/children")
            try:
                for pid in kids.read_text().split():
                    arg = Path("/proc", pid, "cmdline").read_bytes().split(b"\0")
                    if b"worker.py" not in b" ".join(arg):
                        continue
                    job = json.loads(arg[-2])
                    if job["bench"] != b:
                        continue
                    mib = own_usage(job["device"]["uuid"], int(pid))
                    print(
                        json.dumps(
                            dict(beijing=now(), pid=pid, job=job, process_mib=mib, total=sum(mib.values()))
                        ),
                        file=f,
                        flush=True,
                    )
            except (OSError, IndexError, ValueError):
                pass
            time.sleep(1)
