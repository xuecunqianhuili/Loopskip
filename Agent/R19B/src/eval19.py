"""Single leased F shard or CPU-only inspection. There is no E execution entry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

BROOT = Path(__file__).resolve().parents[1]
OLD = BROOT.parent / "R13B"
A19 = BROOT.parent / "R19A"
A13 = BROOT.parent / "R13A"
REPO = BROOT.parents[1]
sys.path.insert(0, str(OLD / "shared/src"))
sys.path.insert(0, str(BROOT / "eval"))
from common13 import read, write, maybe, locked, stamp, sha, canonical, require
from base19 import owner, held, proc

DOMAINS = ("robotwin", "robocasa_gr1")
MODELS = ("F10850", "F3")


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def signed(path):
    doc = read(path)
    require(digest(doc["data"]) == doc["sha256"], f"invalid historical digest {path}")
    return doc["data"]


def sid_of(root):
    sid = maybe(root / "run/eval_F.json", {}).get("sig")
    if sid is not None:
        require(len(sid) == 64 and set(sid) <= set("0123456789abcdef"), "bad eval pointer")
    return sid


def controllers(domain):
    """Observe locks, controller PIDs and orphaned services without taking any R13 lock."""
    old = OLD / domain
    locks = held()
    names = [old / "run/super.lock", old / "run/eval.lock"]
    if domain == "robotwin":
        names += [old / "recovery/run" / f"{name}.lock" for name in ("controller", "eval")]
    pids = {pid for f in names if (pid := owner(f, locks))}
    for pid in Path("/proc").glob("[0-9]*"):
        try:
            if pid.stat().st_uid != os.getuid():
                continue
            cmd = (pid / "cmdline").read_bytes().split(b"\0")
            if not cmd or not any(Path(os.fsdecode(s)).name in {
                "super13.py", "service.py", "run.py", "bridge.py", "reproduce_commands.sh",
            } for s in cmd[:5]):
                continue
            full = proc(pid.name)
            if str(old) not in full or "official_e_fp32/" in full or " baseline " in full:
                continue
            if "reproduce_commands.sh" in full and not any(k in full.split() for k in ("controller", "eval", "resume")):
                continue
            pids.add(int(pid.name))
        except (OSError, ValueError):
            continue
    return sorted(pid for pid in pids if Path(f"/proc/{pid}").is_dir()) or sorted(pids)


def coverage(root, sid, size, cells):
    if sid is None:
        return 0
    files = {f.name for f in (root / "results" / sid / "C").glob("*.json")}
    counts = [0] * cells
    for name in sorted(files):
        c, i = map(int, Path(name).stem.split("-"))
        require(0 <= c < cells and counts[c] == i < size and name == f"{c:03}-{i:03}.json",
                f"non-contiguous or extra result {name}")
        counts[c] += 1
    return sum(counts)


class Evaluation:
    def __init__(self, domain, model):
        self.domain, self.model = domain, model
        self.twin = domain == "robotwin"
        self.short = model == "F10850"
        self.n, self.cells = (100, 100) if self.twin else (50, 24)
        self.total = self.n * self.cells
        self.old = OLD / domain / ("recovery" if self.twin else "")
        self.base = BROOT / domain / "eval"
        self.d = self.base / model
        self.handoff = A19 / "handoff" / (domain + ".protocol.json")
        self.lockfile = self.base / "protocol_lock.json"
        self.old_sid = sid_of(self.old)
        self.sid = sid_of(self.d)
        self.archive = self.base / "F10850/archive_validation.json"
        self.legacy = maybe(self.archive, {})
        self.pids = controllers(domain)
        self.min_free = 22528 if self.twin else 15607

    def twin_agreement(self):
        """A may change versions independently. Never switch F's original scene source."""
        doc = maybe(self.handoff, {})
        if not doc:
            return dict(status="UNPUBLISHED")
        path = self.old / "plans/eval" / self.old_sid
        p = signed(path / "manifest.json")["protocol"]
        checks = dict(
            recovery=doc.get("compatibility", {}).get("recovery_signature") == self.old_sid,
            hash=doc.get("compatibility", {}).get("protocol_sha256") == digest(p),
            layout=doc.get("layout", {}).get("sha256") == sha(path / "layout.json"),
            manifest=doc.get("source_manifest", {}).get("sha256") == sha(path / "manifest.json"),
            instructions=doc.get("instruction_rng") == p["instruction_rng"],
            scenes=Path(doc.get("scene_source", ".")).resolve() == (path / "full").resolve(),
            policy=all(doc.get(k) == p[k] for k in ("H", "N", "B", "E", "Kv")),
            limits=doc.get("step_limits") == p["native"]["limits"],
        )
        return dict(status=doc.get("status"), version=doc.get("version"), sha256=sha(self.handoff),
                    agrees=all(checks.values()), checks=checks)

    def inspect(self):
        hist = maybe(self.old / "run/eval.json", {})
        status = maybe(self.old / "STATUS.json", {})
        old_count = coverage(self.old, self.old_sid, self.n, self.cells)
        current = coverage(self.d, self.sid, self.n, self.cells)
        report = self.d / "results" / str(self.sid) / "report.json"
        archive_ok = (self.legacy.get("status") == "PASS" and self.legacy.get("sig") == self.old_sid
                      and self.legacy.get("n") == old_count == self.total)
        p = dict(domain=self.domain, model=self.model, expected=self.total, committed=current,
                 controller_pids=self.pids, min_free_mib=self.min_free, exclusive=False,
                 required_gpu=None, preferred_gpu=None, sig=self.sid, root=str(self.d),
                 phase="PREFLIGHT", time=stamp(), allowed_gpus=[i for i in range(8) if self.twin or i != 2])
        if self.short:
            p.update(history=dict(sig=self.old_sid, root=str(self.old), committed=old_count,
                                  stage=hist.get("stage"), phase=hist.get("phase"), verified=status.get("verified"),
                                  successes=self.legacy.get("successes"), checked=archive_ok,
                                  episodes_per_hour=hist.get("episodes_per_hour"), eta_s=hist.get("eta_s")))
        if self.twin:
            p["A_comparison"] = self.twin_agreement()
        def result(state, reason, **more):
            return {**p, "state": state, "reason": reason, **more}

        if self.short and self.pids:
            return result("FOLLOW", "R13 controller or service active", committed=old_count, sig=self.old_sid,
                          root=str(self.old), phase=hist.get("phase", hist.get("stage")))
        if not self.short and not (BROOT / self.domain / "checks/merge.json").is_file():
            return result("NEED_WEIGHT", "3 epoch EMA not yet exported")
        if self.short and self.twin and self.sid:
            receipt = signed(self.d / "plans/eval" / self.sid / "adapter.json")
            adoption = maybe(self.d / "run/adopt.json", {})
            if self.old_sid != receipt.get("inherited_sig") or old_count != adoption.get("count", 0):
                return result("BLOCKED", "R13 recovery advanced independently after B import, reconcile signed prefixes")
        if self.short and self.twin and not self.sid:
            if hist.get("stage") == "UNSTABLE" or (self.old / "checks/eval" / self.old_sid / "drift.json").exists():
                return result("BLOCKED", "unresolved R13 recovery drift")
            if old_count == self.total and archive_ok:
                return result("COMPLETE", "R13 recovery signatures verified", committed=old_count,
                              sig=self.old_sid, root=str(self.old), phase="ACCEPTED")
            if old_count == self.total and (self.old / "results" / self.old_sid / "report.json").is_file():
                return result("VERIFY", "CPU verification of completed R13 recovery", committed=old_count,
                              sig=self.old_sid, root=str(self.old), phase="VERIFY")
            p["committed"] = old_count
            if old_count:
                historical_gates = self.old / "checks/eval" / self.old_sid
                for gate in historical_gates.glob("GPU-*/gate.json"):
                    device = signed(gate)["device"]
                    if "renderer" in device and device["id"] in p["allowed_gpus"]:
                        p["allowed_gpus"].remove(device["id"])
        if not self.twin:
            a = maybe(self.handoff, {})
            lock = maybe(self.lockfile, {})
            if a.get("status") != "READY":
                return result("NEED_PROTOCOL", "GR1 requires a READY handoff from A")
            p["allowed_gpus"] = sorted(d["id"] for d in a["approved_devices"] if d["id"] != 2)
            p["protocol_version"] = a.get("version", a.get("protocol_version"))
            p["handoff_sha256"] = sha(self.handoff)
            drift = maybe(self.base / "renderer_drift.json", {})
            if drift.get("handoff_sha256") == p["handoff_sha256"]:
                return result("BLOCKED", "local GR1 cold replay mismatch")
            if lock and (lock.get("status") != "READY" or lock.get("handoff_sha256") != p["handoff_sha256"]):
                return result("BLOCKED", "GR1 handoff changed after protocol lock")
            if not lock:
                if not self.short:
                    return result("NEED_F10850", "first verify A protocol with F10850")
                p["phase"] = "GR1_COLD_REPLAY"
                p["min_free_mib"] = 8192
            elif self.short and lock["reuse_F10850"] and archive_ok:
                return result("COMPLETE", "R13 GR1 validated under locked protocol", committed=old_count,
                              sig=self.old_sid, root=str(self.old), phase="ACCEPTED")
        if not self.short:
            short = Evaluation(self.domain, "F10850").inspect()
            if short["state"] != "COMPLETE":
                return result("NEED_F10850", "waiting for signed same-protocol F10850 scene bank")
            p.update(short_root=short["root"], short_sig=short["sig"])
        if self.sid:
            folder = self.d / "checks/eval" / self.sid
            if (folder / "drift.json").exists() or list(folder.glob("GPU-*/differences/*.json")) or list(
                    (self.d / "results" / self.sid).glob("differences/*.json")):
                return result("BLOCKED", "signed input or cold replay difference")
            primary = signed(folder / "primary.json") if (folder / "primary.json").exists() else None
            if primary:
                p["preferred_gpu"] = primary["id"] if "renderer" not in primary else None
                for entry in folder.glob("GPU-*/gate.json"):
                    device = signed(entry)["device"]
                    if "renderer" in device and device["id"] in p["allowed_gpus"]:
                        p["allowed_gpus"].remove(device["id"])
                main = folder / primary["uuid"]
                p["qualified"] = sorted(f.parent.name for f in folder.glob("GPU-*/gate.json"))
                if not (main / "gate.json").exists():
                    p["required_gpu"] = primary["id"]
                    p["exclusive"] = not all((main / "step0" / f"{c}.json").is_file()
                                             for c in [0, 3 if self.twin else 1])
                    p["phase"] = "GATES"
                else:
                    p["phase"] = "SCORED"
            else:
                p["exclusive"] = True
            if current == self.total and report.exists():
                doc = read(report)
                require(doc["sig"] == self.sid and doc["n"] == current and doc["status"] == "COMPLETE",
                        "invalid report pointer")
                return result("COMPLETE", "verified all signed records", phase="ACCEPTED")
        elif p["phase"] != "GR1_COLD_REPLAY":
            p["exclusive"] = not (self.short and self.twin and old_count > 0)
        return result("READY", "eligible for one leased shard")

    def prepare(self):
        d = self.d
        for name in ("tmp", "home", "cache", "run", "plans", "logs", "checks"):
            (d / name).mkdir(parents=True, exist_ok=True)
        env = dict(REPO=REPO, OUT=d, D=d, A=A13, OFF=REPO / "third_git/LoopedWAM",
                   BENCH=self.domain, HOME=d/"home", TMPDIR=d/"tmp", TMP=d/"tmp", TEMP=d/"tmp",
                   XDG_CACHE_HOME=d/"cache", XDG_CONFIG_HOME=d/"home/.config", XDG_RUNTIME_DIR=d/"run",
                   XDG_STATE_HOME=d/"home/.local/state", XDG_DATA_HOME=d/"home/.local/share")
        for var, dirname in dict(TORCH_HOME="torch", TORCH_EXTENSIONS_DIR="ext", CUDA_CACHE_PATH="cuda",
                    TRITON_CACHE_DIR="triton", NUMBA_CACHE_DIR="numba", HF_HOME="hf", MPLCONFIGDIR="mpl",
                    TORCHINDUCTOR_CACHE_DIR="inductor", __GL_SHADER_DISK_CACHE_PATH="gl").items():
            env[var] = d / "cache" / dirname
        os.environ.update({k: str(v) for k, v in env.items()})
        os.environ.update(PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", PYTHONNOUSERSITE="1",
                          OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", R13_NATIVE_T5="0",
                          TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        # common13 was imported by the CPU inspection code before BENCH was set.
        import common13, importlib
        importlib.reload(common13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "run", "verify"])
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--gpu", type=int, choices=range(8))
    a = parser.parse_args()
    os.umask(0o077)
    x = Evaluation(a.domain, a.model)
    status = x.inspect()
    if a.command == "inspect":
        print(canonical(status))
        return 0
    x.prepare()
    import dispatch
    if a.command == "verify":
        print(canonical(dispatch.verify(x)))
        return 0
    require(a.gpu is not None, "run needs the supervisor's leased physical GPU")
    if status["state"] != "READY":
        print(canonical(status))
        return {"COMPLETE": 0, "BLOCKED": 65}.get(status["state"], 75)
    with locked(x.d / "run/shard.lock", False) as lock:
        return dispatch.run(x, a.gpu, lock.fileno())


if __name__ == "__main__":
    sys.modules["eval19"] = sys.modules[__name__]
    try:
        sys.exit(main())
    except BlockingIOError as e:
        print(e, file=sys.stderr)
        sys.exit(75)
    except Exception:
        traceback.print_exc()
        sys.exit(65)
