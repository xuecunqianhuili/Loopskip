import ctypes as c, uuid, subprocess, json, os, time, datetime, fcntl, shutil
from pathlib import Path
from fetch import OUT, EXPECTED, SIZES, REV


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")


def query(q):
    return [
        line.split(", ")
        for line in subprocess.check_output(
            ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"], text=True, timeout=10
        ).splitlines()
    ]


def gpus():
    values = [
        dict(id=int(i), uuid=u, pci=p.lower()[-12:], free_MiB=int(m), util=int(v), protected=[], jobs=[])
        for i, u, p, m, v in query("gpu=index,uuid,pci.bus_id,memory.free,utilization.gpu")
    ]
    lookup = {v["uuid"]: v for v in values}
    for u, pid, mem in query("compute-apps=gpu_uuid,pid,used_memory"):
        v = lookup[u]
        try:
            d = Path("/proc") / pid
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
            cwd = os.readlink(d / "cwd")
            if any("/Agent/" + tag in cwd + " " + cmd for tag in ["R10", "R11"]) and any(
                k in cmd.lower() for k in ["timing", "latency", "b1", "bench", "speed"]
            ):
                v["protected"].append(pid)
        except OSError:
            pass
        v["jobs"].append([pid, mem])
    return values


def egl():
    lib = c.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = c.c_void_p

    def proc(name, *args):
        return c.CFUNCTYPE(c.c_uint, *args)(lib.eglGetProcAddress(name.encode()))

    I, P = c.c_int, c.c_void_p
    devs = (P * 32)()
    n = I()
    assert proc("eglQueryDevicesEXT", I, P, P)(32, devs, c.byref(n))
    out = {}
    for i in range(n.value):
        x = (c.c_ubyte * 16)()
        sz = I()
        if proc("eglQueryDeviceBinaryEXT", P, I, I, P, P)(devs[i], 0x335C, 16, x, c.byref(sz)) and sz.value == 16:
            out["GPU-" + str(uuid.UUID(bytes=bytes(x)))] = i
    return out


def vulkan():
    vk = c.CDLL("libvulkan.so.1")
    U, P = c.c_uint, c.c_void_p

    class App(c.Structure):
        _fields_ = list(zip("a b c d e f g".split(), [U, P, P, U, P, U, U]))

    class Create(c.Structure):
        _fields_ = list(zip("a b c d e f g h".split(), [U, P, U, P, U, P, U, P]))

    class Props(c.Structure):
        _fields_ = [("s", U), ("next", P), ("data", c.c_ubyte * 4096)]

    a = App(0, None, None, 0, None, 0, (1 << 22) + (1 << 12))
    ci = Create(1, None, 0, c.addressof(a))
    inst = P()
    n = U(32)
    devs = (P * 32)()
    assert vk.vkCreateInstance(c.byref(ci), None, c.byref(inst)) == 0
    assert vk.vkEnumeratePhysicalDevices(inst, c.byref(n), devs) == 0
    out = {}
    for i in range(n.value):
        ids = Props(1000071004, None)
        props = Props(1000059001, c.addressof(ids))
        vk.vkGetPhysicalDeviceProperties2(P(devs[i]), c.byref(props))
        out["GPU-" + str(uuid.UUID(bytes=bytes(ids.data[:16])))] = i
    vk.vkDestroyInstance(inst, None)
    return out


def devices():
    e = egl()
    try:
        v = vulkan()
    except Exception as exc:
        print("Vulkan unavailable", repr(exc))
        v = {}
    return [
        dict(id=g["id"], uuid=g["uuid"], pci=g["pci"], egl=e.get(g["uuid"]), vk=v.get(g["uuid"])) for g in gpus()
    ]


def atomic(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}")
    with t.open("w") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)
    fd = os.open(p.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def status(**fields):
    with (OUT / "tmp/status.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = OUT / "STATUS.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        for k in ["gpu_free_MiB", "disk_free", "updated_bjt"]:
            old.pop(k, None)
        try:
            gpu = gpus()
        except Exception as exc:
            gpu = repr(exc)
        dl = {}
        for name, n in SIZES.items():
            k = name + "/LoopedWAM-E/policy.pt"
            d = OUT / "cache" / REV / EXPECTED[k]
            try:
                size = sum(
                    x.stat().st_size
                    for x in (OUT / "weights" / k).parent.glob("policy.pt*")
                    if ".bad" not in x.name
                ) + sum(x.stat().st_size for x in d.glob("*") if x.name != "assembled")
                dl[name] = dict(bytes=size, total=n, verified=(OUT / "weights" / k).is_file())
            except FileNotFoundError:
                pass
        assets = OUT / "cache/gr1/assets"
        dl["gr1_assets"] = dict(
            bytes=sum(f.stat().st_size for f in assets.glob("*.part") if f.exists()),
            total=3989976494,
            verified=(OUT / "checks/gr1_runtime.json").exists(),
        )
        old.update(beijing=now(), gpu=gpu, disk_free_GiB=shutil.disk_usage(OUT).free >> 30, downloads=dl)
        old.update(fields)
        atomic(p, old)
        with (OUT / "logs/status.jsonl").open("a") as f:
            print(json.dumps(old, ensure_ascii=False), file=f)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["heartbeat"]:
        while True:
            status()
            time.sleep(1100)
    else:
        dev = devices()
        print(json.dumps(dev, indent=1))
        atomic(OUT / "checks/devices.json", dev)
        status()
