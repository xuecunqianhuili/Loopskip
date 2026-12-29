"""CPU-only verification. R13 and v1 are always read-only."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parents[1] / "gr1_render"
VERSION = "30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658"
PREFIX = "21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a"
STOP = "9f02459fda1a866e06ab6a113e36654f043c9c8ba21c075bc05fbae6ce9e6889"
ASSETS = "c239e23b467d221b606f8a3b6d1dc0a2368681ff05d781500cd2ee420b3ef028"


def need(value, label):
    if not value:
        raise ValueError(label)


def read(path):
    return json.loads(Path(path).read_bytes())


def ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def import_legacy(name, path, sha):
    need(ref(path)["sha256"] == sha, str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pinned(doc):
    if isinstance(doc, dict):
        if {"path", "sha256"} <= doc.keys():
            need(ref(doc["path"])["sha256"] == doc["sha256"], doc["path"])
            yield doc["path"]
        for child in doc.values():
            yield from pinned(child)
    elif isinstance(doc, list):
        for child in doc:
            yield from pinned(child)


PROBE = """
import os, runpy, sys
from pathlib import Path
root = Path.cwd()
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert root == Path(os.environ["OUT"]) == Path(os.environ["D"])
assert Path(sys.prefix).resolve() == Path(os.environ["A"]) / "env/gr1"
for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "WARP_CACHE_PATH"):
    assert Path(os.environ[key]).resolve().is_relative_to(root), key
assert os.environ["MUJOCO_GL"] == os.environ["PYOPENGL_PLATFORM"] == "egl"
entry = runpy.run_path(str(root / "src/bridge.py"), run_name="probe_no_main")
assert entry["gr1_sim"].OUT == root and len(entry["gr1_sim"].TASKS) == 24
assert entry["gr1_sim"]._client is entry["prepare_mjcf"]
assert not {"torch", "mujoco", "OpenGL"}.intersection(sys.modules)
"""


def test_launcher(sim):
    cfg = sim.protocol()
    need(ref(ROOT / "protocol.json")["sha256"] == VERSION
         and read(ROOT / "protocol.json") == cfg, "protocol copy")
    approved = cfg["approved_devices"]
    hardware = read(sim.A / "checks/devices.json")
    need({d["id"] for d in approved} == {0, 1, 3, 4, 5, 6, 7}
         and all(d in hardware for d in approved), "device pin")
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as parent:
        for dev in hardware:
            runtime = Path(parent) / str(dev["id"])
            if dev["id"] == 2:
                try:
                    sim.prepare(runtime, dev)
                except ValueError as exc:
                    need("no GR1 renderer admission" in str(exc), exc)
                    continue
                raise RuntimeError("device 2 admitted")
            env = sim.prepare(runtime, dev)
            expected = dict(CUDA_VISIBLE_DEVICES=dev["uuid"], MUJOCO_EGL_DEVICE_ID=str(dev["egl"]),
                            R13_GPU=str(dev["id"]), R13_VK=str(dev["vk"]), R13_FULL_SCENES=cfg["scene_bank"])
            need(all(env[k] == v for k, v in expected.items())
                 and read(runtime / "checks/devices.json") == [dev], "device routing")
            need((runtime / "src/bridge.py").resolve() == sim.R13 / "eval/sim_entry.py"
                 and (runtime / "eval/precision.py").resolve() == sim.R13 / "eval/precision.py"
                 and (runtime / "eval/replay_reset.py").resolve() == sim.R13 / "eval/replay_reset.py",
                 "simulator link")
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.pop("PYTHONOPTIMIZE", None)
            cmd = 'source "$OUT/src/gr1_env.sh" && exec "$OUT/env/gr1/bin/python" -B -c "$1"'
            subprocess.run(["bash", "-c", cmd, "gr1-probe", PROBE], cwd=runtime, env=env,
                           check=True, timeout=60)
    print("PASS CPU simulator import for all 7 private runtimes, excluded GPU 2", flush=True)
    return cfg


def prepare():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode
         and Path(os.environ["TMPDIR"]).resolve() == ROOT / "tmp", "run verify.sh")
    sim = import_legacy("sim_gr1", LEGACY / "v1/simulator.py",
                        "1d30085db4f22c64698ac61c090e863c37dcf4f448f49de75b4f75507d5c9040")
    cfg = test_launcher(sim)
    audit = import_legacy("audit_gr1", LEGACY / "audit.py",
                          "c9a1477abe938e958d3e3572ec64d718faa57cd73f86afe3c0c0dd8ff569b182")
    return sim, cfg, audit

def verify_scene_bank(sim, cfg, audit, byid, rows, proof):
    idx = read(cfg["initial_states"]["path"])
    need(len(idx) == len(byid) == len(sim.registry()) == 1200, "task count")
    for reset, key in zip(idx, sorted(byid)):
        t = byid[key]
        need(reset["id"] == key and sim.digest(reset["nonimage"]) == sim.registry()[key]
             and sim.registry()[key] == reset["reset_sha256"]
             and all(t[k] == reset[k] for k in ("trial", "task", "condition", "cell")), key)
    bank = {}
    for path in sorted(Path(cfg["scene_bank"]).glob("*.json")):
        scene = sim.load(path)
        bank[path.stem] = sim.check_scene(path.stem, scene)
    scored = {r["id"] for r in rows}
    need(len(bank) == 272 and scored <= bank.keys()
         and all(bank[r["id"]] == r["scene_digest"] for r in rows)
         and sorted(bank.keys()-scored) == proof["bound_without_score"]
         and sim.digest(bank) == proof["scene_bank_digest"], "signed frame bank")
    return dict(reset_count=len(idx), bound_count=len(bank), bank_sha256=sim.digest(bank),
                bound_without_score=proof["bound_without_score"])


def verify_drift(sim, cfg, incident):
    evidence = read(cfg["renderer_evidence"]["path"])
    diag = sim.load(Path(evidence["old_e_diagnostic"]["path"]))["diagnostic"]
    need(diag["initial_id"] == incident["initial_id"] == evidence["initial_id"]
         and (diag["raw_unique"], diag["policy_unique"], diag["n_including_initial"]) == (65, 6, 97)
         and evidence["raw_sha256"] == incident["raw"] and evidence["policy_sha256"] == incident["rgb"],
         "microwave incident")
    for key, h in diag["source_sha256"].items():
        need(ref(sim.R13.parent / key)["sha256"] == h, key)
    marker = "OUT GL_RGBA32F (GL_RGBA32F) 64 12 bad_raw 0 [] bad_rgb 0 [] series "
    need(len(evidence["multiview"]) == 2 and all(
        marker + evidence["multiview_sha256"] in Path(f["path"]).read_text()
        for f in evidence["multiview"]), "multi-view equality")
    need((evidence["sessions_per_device"], evidence["cold_redraws_per_session"],
          evidence["unequal_frames"], len(evidence["gates"])) == (2, 96, 0, 7), "cold evidence")
    return evidence


def verify_prefix(audit, cfg, byid, rows, before):
    proof = read(audit.SUSPENSION)
    info = read(LEGACY / "verified.json")
    need(ref(audit.PARTIAL)["sha256"] == PREFIX and ref(audit.SUSPENSION)["sha256"] == STOP
         and info["sig"] == audit.SID == cfg["reference_signature"]
         and info["protocol"]["sha256"] == VERSION
         and info["verified"] == len(rows) == 264 and info["complete"] is False
         and info["expected"] == 1200 and info["prefix_gaps"] == []
         and info["graph_replays"] == sum(r["graph_replays"] for r in rows) == 15840, "prefix identity")
    audit.verify_frozen(rows, byid, before)
    # Import only the CPU ledger functions used by the live v2 runner.
    sys.path.insert(0, str(ROOT.parent / "src"))
    import episodes19 as jobs
    import recovery19 as source
    plan = jobs.layout(jobs.G)
    need(len(plan) == len(byid) and all(byid[jobs.key(r)] == r for r in plan), "v2 layout")
    imported = [source.check_original(r) for r in plan if jobs.key(r) in source.frozen()]
    need(imported == rows, "v2 recovered rows differ from R13B")
    coverage_path = LEGACY.parent / "results/robocasa_gr1/coverage_live.json"
    coverage = read(coverage_path)
    need(coverage["available"] == {"F60": 264, "U36": 0, "P42": 0, "BS2-42": 0}
         and coverage["missing"]["F60"] == info["missing"] and not coverage["conflicts"],
         "v1 coverage changed")
    return proof, dict(verified=ref(LEGACY / "verified.json"), suspension=ref(audit.SUSPENSION),
                       coverage=ref(coverage_path), source=ref(audit.PARTIAL), graph_replays=info["graph_replays"],
                       prefix_counts=info["prefix_counts"], prefix_gaps=info["prefix_gaps"],
                       imported=len(imported), v2_recovery=ref(source.__file__), remaining=len(info["missing"]), total=info["expected"])


def main():
    sim, cfg, audit = prepare()
    owner = audit.check_stopped()
    assets_file = ROOT / "verified_assets.json"
    need(assets_file.exists() and ref(assets_file)["sha256"] == ASSETS, "first run ./verify.sh --assets")
    assets = read(assets_file)
    manifest, byid, cards, noise, incident = audit.preflight(True)
    rows = audit.check_rows(byid, cards, noise)
    proof, prefix = verify_prefix(audit, cfg, byid, rows, owner)
    scene = verify_scene_bank(sim, cfg, audit, byid, rows, proof)
    evidence = verify_drift(sim, cfg, incident)
    pins = sorted(set(pinned([cfg, evidence, read(LEGACY / "verified.json")])))
    print("PASS protocol pins, repaired cold gates and 272 bound first frames", flush=True)
    origin = audit.p.inspect13.validated("gr1")
    audit.p.inspect13.check_wan()
    peaks = read(audit.BEFORE)["gpu_mib_high_water"]
    need(peaks == dict(full=7829, cold=7071, step0=5520), "historical high water")
    admission = 4096 + max(8350, math.ceil(1.2 * (max(peaks.values()) + 80)))
    need(owner == audit.check_stopped(), "owner status changed")
    result = dict(status="PASS_CPU_ONLY", checked_at=datetime.now(timezone.utc).isoformat(),
                  protocol=ref(ROOT / "protocol.json"), reference_signature=sim.SID,
                  manifest=cfg["reference_manifest"], launcher=ref(LEGACY / "v1/simulator.py"),
                  audit=ref(LEGACY / "audit.py"), verifier=ref(ROOT / "verify.py"), runner=ref(ROOT / "verify.sh"),
                  approved=sorted(cfg["approved_devices"], key=lambda d: d["id"]),
                  cpu_bridge_imports=len(cards), new_gpu_replays=0, new_episodes=0,
                  origin=origin, model=manifest["model"], noise_sha256=noise, pinned_files=pins,
                  assets=dict(receipt=ref(assets_file), archives=len(assets),
                              files=sum(a["extracted_files"] for a in assets.values()),
                              bytes=sum(a["extracted_bytes"] for a in assets.values())),
                  old_gate_evidence=cfg["renderer_evidence"], frozen_E_F60=prefix,
                  scene=scene, owner_closed_at=owner["stopped_at"],
                  historical_R13B_memory=dict(source=ref(audit.BEFORE), peak_mib=peaks,
                                              one_service_free_mib=admission, v2_measured=False))
    with tempfile.NamedTemporaryFile("w", dir=ROOT / "tmp", delete=False) as file:
        json.dump(result, file, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, ROOT / "verification.json")
    print("PASS official E, Wan, 1200 reset identities, owner suspension and frozen E-F60")


if __name__ == "__main__":
    main()
