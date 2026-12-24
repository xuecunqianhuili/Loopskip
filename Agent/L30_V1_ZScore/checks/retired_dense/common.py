import hashlib
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
UP = ROOT / "third_git/LoopedWAM"
sys.path.insert(0, str(UP / "src"))
R05 = ROOT / "Agent/R05"
RAW = ROOT / "data/libero/lerobot_v30"
DATA = ROOT / "data/prepared/libero"
AUX = ROOT / "checkpoints/Wan2.1-T2V-1.3B"
VAE = AUX / "Wan2.1_VAE.pth"
NATIVE = OUT / "weights"
DIT = NATIVE / "diffusion_pytorch_model.safetensors"
SHA = "96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f"
SHA_CFG = "ab37994c43740513f94b3ba6233a784035a67b43c8cde83c8f31aa90468c67ce"
HARNESS = Path("/home/shared/RoboSIM/vla-evaluation-harness")
COMMIT = "a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CASES = dict(
    E0a=("M0", 1, 5),
    E0b_N7=("M0", 1, 7),
    E0b_N6=("M0", 1, 6),
    E1a=("M1", 1, 5),
    E1b=("M1", 2, 5),
    E1c=("M1", 2, 4),
)
SEED, PER_EPOCH, STEPS, WARM, SIZE = 42, 2170, 21700, 651, 277713
STATS = OUT / "stats_zscore.json"
if not __debug__:
    raise RuntimeError("Assertions must remain enabled")


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(p)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def bind(stats):
    body = {k: v for k, v in stats.items() if k != "sha256"}
    if stats.get("sha256") != canonical(body):
        raise ValueError("Invalid statistics SHA256")
    return dict(stats=stats, stats_sha256=stats["sha256"], stats_file_sha256=digest(STATS))


def validate(payload):
    reference = bind(read(STATS))
    if any(payload.get(k) != v for k, v in reference.items()):
        raise ValueError("Checkpoint/statistics SHA256 or value mismatch")
    return reference["stats"]
