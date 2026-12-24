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
HARNESS = Path("/home/shared/RoboSIM/vla-evaluation-harness")
COMMIT = "a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
OFFICIAL = "LoopedWAM-E"
OFFICIAL_ROOT = ROOT / "checkpoints/LoopedWAM/libero/LoopedWAM-E"
OFFICIAL_MODEL = OFFICIAL_ROOT / "policy.pt"
OFFICIAL_STATS = OFFICIAL_ROOT / "dataset_stats.json"
OFFICIAL_SHA = "1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8"
OFFICIAL_STATS_SHA = "d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4"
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


C=OUT/'checks'
LOG=OUT/'logs'
STORE=OUT/'weights'
PREVIOUS=ROOT/'Agent/L30_V1_ZScore'
B0N2=ROOT/'results/libero/baselines/loopedwam_e_ka4_n2'
STATS=OFFICIAL_STATS
SEED,PER_EPOCH,STEPS,WARM,SIZE=42,2170,65100,3255,277713
R08=ROOT/'Agent/R08'
BASE=R08/'weights/H8_ep30_ema.pt'
BASE_SHA='797f0e87fbd7ee99c988de8484c957b1c3ff4d7384d5416e0ce164ebf4142bce'
STEPS,WARM=6510,200
