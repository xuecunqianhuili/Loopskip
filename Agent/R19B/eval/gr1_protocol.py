"""Read A's immutable handoff. Run its original simulator and cold probe only in B."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import os
import time
from eval19 import A19, REPO, digest, require, signed, read, sha, write, stamp


@lru_cache
def validate(path):
    doc = read(path)
    require(doc["status"] == "READY" and doc["domain"] == "robocasa_gr1" and
            doc["version"] == doc["protocol_version"] == "robocasa_gr1-r13b-egl-msaa4-rgba32f-v1" and
            doc["renderer"] == "MuJoCo 3.2.6 EGL 4xMSAA RGBA32F color, native resolve to uint8" and
            doc["precision"]["transient_msaa"] == "GL_RGBA32F", "GR1 version or renderer mismatch")
    require((doc["H"], doc["E"], doc["N"], doc["B"], doc["Kv"], doc["tasks"], doc["env_seed"],
             doc["noise_seed"], doc["max_steps"], doc["episodes_per_task"], doc["action_dim"],
             doc["denominator"]) == (32, 12, 2, 1, 4, 24, 0, 42, 720, 50, 29, 1200), "GR1 native contract")
    require(doc["noise"]["sha256"] == "599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba",
            "GR1 noise changed")
    def pins(node):
        if isinstance(node, dict):
            if "path" in node and "sha256" in node:
                file = Path(node["path"])
                require(file.resolve().is_relative_to(REPO) and sha(file) == node["sha256"], f"GR1 hash mismatch {file}")
            for part in node.values():
                pins(part)
        elif isinstance(node, list):
            for part in node:
                pins(part)
    pins(doc)
    asset = read(doc["asset_verification"]["path"])
    require(len(asset) == 6 and asset.keys() == doc["assets"].keys(), "asset count")
    for name, value in asset.items():
        require(value["archive_sha256"] == doc["assets"][name]["sha256"] and
                value["extracted_files"] > 0 and len(value["extracted_digest"]) == 64, "asset proof " + name)
    expected = signed(doc["reset_manifest"]["path"])
    index = read(doc["initial_states"]["path"])
    layout = signed(doc["layout"]["path"])
    require(len(layout) == len(index) == len(expected["reset"]) == 1200 and digest(layout) == expected["layout"]
            and digest(expected["reset"]) == "2b97c1b181010479b30eaa5a882d608478fdd865336d13cd7f0fd8d241e3fd04",
            "GR1 reset registry")
    for row, scene in zip(layout, index):
        key = f'{row["cell"]:03}-{row["trial"]:03}'
        require(key == scene["id"] and all(scene[k] == row[k] for k in ("task", "trial", "condition", "cell"))
                and digest(scene["nonimage"]) == expected["reset"][key] == scene["reset_sha256"], "reset " + key)
    manifest = signed(doc["reference_manifest"]["path"])
    require(digest(manifest) == doc["reference_signature"] and
            digest(manifest["protocol"]) == doc["protocol_digest_r13"], "GR1 protocol pin")
    launch = Path(doc["environment"]["launch"]["path"])
    require(launch == A19 / "gr1_render/v1/simulator.py", "GR1 source location")
    spec = importlib.util.spec_from_file_location("r19a_gr1_simulator", launch)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    require(api.protocol() == doc and api.registry() == expected["reset"], "GR1 handoff consistency")
    return doc, api


def cold(x, device):
    """Fresh private process twice on every admitted UUID. Keep signed render evidence."""
    cfg, api = validate(x.handoff)
    require(device in cfg["approved_devices"] and device["id"] != 2, "unqualified GR1 device")
    version_hash = sha(x.handoff)
    root = x.base / "cold" / version_hash / device["uuid"]
    file = root / "accepted.json"
    if not file.exists():
        attempt = root / str(time.time_ns())
        proofs = []
        for rep in [1, 2]:
            runtime = attempt / str(rep)
            attempt.mkdir(parents=True, exist_ok=True)
            with (attempt / "replay.log").open("a") as stream:
                saved = [os.dup(fd) for fd in (1, 2)]
                try:
                    for fd in (1, 2):
                        os.dup2(stream.fileno(), fd)
                    proof = api.replay(runtime, device)
                finally:
                    for fd, prior in enumerate(saved, 1):
                        os.dup2(prior, fd)
                        os.close(prior)
            require(proof["redraws"] == 96 and proof["trial"] == "003-001" and proof["scored"] is False,
                    "GR1 failed independent cold replay")
            proofs.append(runtime / "checks/replay.json")
        require(signed(proofs[0]) == signed(proofs[1]), "GR1 cross-process render mismatch")
        write(file, dict(status="PASS", device=device, time=stamp(), handoff_sha256=version_hash,
                         replays=[dict(path=str(f), sha256=sha(f)) for f in proofs]), immutable=True)
    data = read(file)
    require(data["status"] == "PASS" and data["device"] == device and data["handoff_sha256"] == version_hash and
            len(set(r["path"] for r in data["replays"])) == 2, "cold evidence identity")
    for entry in data["replays"]:
        proof = signed(entry["path"])
        require(sha(entry["path"]) == entry["sha256"] and proof["redraws"] == 96 and proof["scored"] is False
                and proof["scene"] == signed(read(cfg["renderer_evidence"]["path"])["cold_reset"]["path"]),
                "GR1 replay bytes")
        api.check_scene(proof["trial"], proof["scene"])
    require(sha(x.handoff) == version_hash and read(x.handoff) == cfg, "GR1 protocol changed during gate")
    if not x.lockfile.exists():
        # The published v1 explicitly excludes the old RGBA8 measurement.
        require(x.old_sid in cfg["incompatible_signatures"] and cfg["r13_compatible"] is False,
                "unexpected GR1 eligibility change")
        write(x.lockfile, dict(status="READY", time=stamp(), version=cfg["version"],
            handoff_sha256=version_hash, handoff=str(x.handoff), cold_proof=str(file), cold_sha256=sha(file),
            reuse_F10850=False, historical_sig=x.old_sid, F10850_root=str(x.base / "F10850"),
            reference=cfg["reference_signature"]), immutable=True)
    lock = read(x.lockfile)
    require(lock["status"] == "READY" and lock["handoff_sha256"] == version_hash and
            sha(lock["cold_proof"]) == lock["cold_sha256"], "invalid GR1 protocol lock")
    return data


def scenes(x, sid):
    """Check even late-arriving scenes against the corrected immutable bank."""
    cfg, api = validate(x.handoff)
    bank = Path(cfg["scene_bank"])
    count = known = 0
    for path in (x.d / "plans/eval" / sid / "full").glob("*.json"):
        scene = signed(path)
        api.check_scene(path.stem, scene)
        present = bank / path.name
        if present.exists():
            require(signed(present) == scene, "changed GR1 frame " + path.name)
            known += 1
        count += 1
    return dict(bound=count, compared=known, waiting=count-known)
