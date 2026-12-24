"""Read-only occupancy inspection. Share all authorized UUIDs with allocator limits."""

import ctypes as c
import datetime
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from common import OUT, R05, read, save

IDS = tuple(range(8))
MAP = {i: read(R05 / "raw/devices.json")[str(i)] for i in IDS}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def check_proc(i):
    assert i in IDS
    conf = MAP[i]
    path = Path("/proc/driver/nvidia/gpus") / conf["pci"] / "information"
    content = dict(
        (k.strip(), v.strip())
        for k, v in (s.split(":", 1) for s in path.read_text().splitlines() if ":" in s)
    )
    assert int(content["Device Minor"]) == i and content["GPU UUID"] == conf["visible"]
    assert content["Bus Location"] == conf["pci"] and content.get("GPU Excluded", "No") == "No"


def occupancy(i):
    assert i in IDS
    result = dict(id=i, **MAP[i], idle=False)
    try:
        check_proc(i)
        uid = MAP[i]["visible"]

        def query(what):
            return subprocess.check_output(
                ["nvidia-smi", "-i", uid, "--query-" + what, "--format=csv,noheader,nounits"],
                encoding="utf8",
                timeout=6,
                stderr=subprocess.STDOUT,
            ).strip()

        try:
            u, pci, used, total, util, free = query(
                "gpu=uuid,pci.bus_id,memory.used,memory.total,utilization.gpu,memory.free"
            ).split(", ")
            apps = query("compute-apps=pid,used_gpu_memory")
            pids = [int(x.split(",")[0]) for x in apps.splitlines() if x]
            backend = "nvidia-smi/uuid"
        except Exception:
            import pynvml as nv

            nv.nvmlInit()
            try:
                h = nv.nvmlDeviceGetHandleByUUID(uid.encode())

                def fmt(x):
                    return x.decode() if isinstance(x, bytes) else x

                u = fmt(nv.nvmlDeviceGetUUID(h))
                pci = fmt(nv.nvmlDeviceGetPciInfo(h).busId)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                free = mem.free // 2**20
                used, total, util = (
                    mem.used // 2**20,
                    mem.total // 2**20,
                    nv.nvmlDeviceGetUtilizationRates(h).gpu,
                )
                pids = [x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h)]
                backend = "NVML/uuid"
            finally:
                nv.nvmlShutdown()
        assert u == uid and pci.lower()[-12:] == MAP[i]["pci"]
        result.update(
            used_mib=int(used), total_mib=int(total), util_percent=int(util), pids=pids, backend=backend
        )
        result["available_mib"] = int(free)
        result["idle"] = not pids and int(used) < 1024 and int(util) < 5
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def snapshot():
    devices = [occupancy(i) for i in IDS]
    data = dict(utc=now(), devices=devices, idle=[x["id"] for x in devices if x["idle"]])
    threshold = 32 * 1024
    measurements = OUT / "latency_benchmark.json"
    if measurements.is_file() and (OUT / "training/M1/done.json").is_file():
        timing = read(measurements)
        assert timing["weight_sha256"]["M1"] == read(OUT / "training/M1/done.json")["ema_sha256"]
        peak = max(m["peak_reserved_gib"] for b in ("batch1", "batch4") for m in timing[b].values())
        # Allow 5 GiB for the device cap, four EGL environments and extra headroom.
        threshold = max(20 * 1024, int(peak * 1024 + 1) + 10 * 1024)
        data["measured_peak_gib"] = peak
    data["required_free_mib"] = threshold
    data["eligible"] = [g["id"] for g in devices if g.get("available_mib", 0) >= threshold]
    with (OUT / "logs/occupancy.jsonl").open("a") as f:
        print(json.dumps(data), file=f)
    save(OUT / "checks/devices.json", data)
    return data


def egl_id(i):
    assert i in IDS
    lib = c.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = c.c_void_p

    def fn(name, *types):
        return c.CFUNCTYPE(c.c_uint, *types)(lib.eglGetProcAddress(name.encode()))

    devices = (c.c_void_p * 32)()
    n = c.c_int()
    assert fn("eglQueryDevicesEXT", c.c_int, c.c_void_p, c.c_void_p)(32, devices, c.byref(n))
    raw = (c.c_ubyte * 16)()
    sz = c.c_int()
    ordinal = MAP[i]["egl"]
    assert ordinal in IDS and ordinal < n.value
    assert (
        fn("eglQueryDeviceBinaryEXT", c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p)(
            devices[ordinal], 0x335C, 16, raw, c.byref(sz)
        )
        and sz.value == 16
    )
    return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))


def env_for(ids):
    assert ids and len(set(ids)) == len(ids) and set(ids) <= set(IDS)
    for i in ids:
        check_proc(i)
    e = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(MAP[i]["visible"] for i in ids))
    if len(ids) == 1:
        e.update(L30_GPU=str(ids[0]), MUJOCO_EGL_DEVICE_ID=str(MAP[ids[0]]["egl"]))
    return e


def require(i, local=0):
    check_proc(i)
    allowed = {r["visible"] for r in MAP.values()}
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert (
        allowed.issuperset(visible)
        and len(set(visible)) == len(visible)
        and visible[local] == MAP[i]["visible"]
    )
    lib = c.CDLL("libcuda.so.1")
    assert lib.cuInit(0) == 0
    dev = c.c_int()
    assert lib.cuDeviceGet(c.byref(dev), local) == 0
    buf = c.create_string_buffer(32)
    assert lib.cuDeviceGetPCIBusId(buf, len(buf), dev) == 0 and buf.value.decode().lower() == MAP[i]["pci"]
    import torch

    torch.cuda.set_device(local)
    free, total = torch.cuda.mem_get_info(local)
    assert free > 6 * 2**30
    # Bound this process and preserve headroom for CUDA/NCCL and co-resident users.
    cap = free - 5 * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / total, local)
    assert "GPU-" + str(torch.cuda.get_device_properties(local).uuid) == MAP[i]["visible"]


def rendering():
    i = int(os.environ["L30_GPU"])
    assert i in IDS and os.environ["CUDA_VISIBLE_DEVICES"] == MAP[i]["visible"]
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == str(MAP[i]["egl"])
    assert egl_id(i) == MAP[i]["visible"]
    ordinal = os.environ.pop("MUJOCO_EGL_DEVICE_ID")
    try:
        import robosuite.utils.binding_utils  # noqa: F401
    finally:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = ordinal


def gl_uuid():
    lib = c.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = c.c_void_p
    fn = c.CFUNCTYPE(None, c.c_int, c.c_void_p)(lib.eglGetProcAddress(b"glGetUnsignedBytevEXT"))
    data = (c.c_ubyte * 16)()
    fn(0x9597, data)
    return "GPU-" + str(uuid.UUID(bytes=bytes(data)))


def verify_idle_gpu():
    i = int(os.environ["L30_GPU"])
    before = occupancy(i)
    assert before.get("available_mib", 0) > 4096 and egl_id(i) == MAP[i]["visible"]
    require(i)
    import torch

    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    x = torch.ones((128, 128), dtype=torch.bfloat16, device="cuda")
    assert (x @ x).eq(128).all().item()
    torch.cuda.synchronize()
    rendering()
    from robosuite.renderers.context.egl_context import EGLGLContext

    gl = EGLGLContext(256, 256)
    try:
        gl.make_current()
        uid = gl_uuid()
        assert uid == before["visible"]
    finally:
        gl.free()
    save(
        OUT / f"checks/health_{i}.json",
        dict(
            before,
            checked=now(),
            gl_uuid=uid,
            cuda_uuid=uid,
            bf16=True,
            torch=str(torch.__version__),
            name=torch.cuda.get_device_name(),
            memory=torch.cuda.mem_get_info(),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["probe"]:
        verify_idle_gpu()
    elif sys.argv[1:] == ["map"]:
        mapping = {i: egl_id(i) for i in IDS}
        assert all(mapping[i] == MAP[i]["visible"] for i in IDS)
        save(OUT / "checks/egl.json", mapping)
        print(mapping)
    elif sys.argv[1:] == ["status"]:
        print(json.dumps(snapshot()))
    else:
        raise SystemExit("Select status, map or probe")
