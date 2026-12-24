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
SEED,PER_EPOCH,STEPS,WARM,SIZE=42,2170,13020,651,277713
CASES={
 'Step0':('P0',1,5), 'P1_N5':('ep6',1,5),'P1_N2':('ep6',1,2),'P1_N6':('ep6',1,6),
 'P1_ep3_N5':('ep3',1,5),'P1_ep3_N2':('ep3',1,2),'P1_ep3_N6':('ep3',1,6),
 'P2_N5':('P2',2,5),'P2_N2':('P2',2,2)}
TIMING_CASES={'B0_N2':(OFFICIAL,4,2),'B0_N5':(OFFICIAL,4,5),**CASES,'P2_N4':('P2',2,4)}
def action_blocks(case):
    _,k,n=TIMING_CASES[case]
    return (36 if k==2 else 30)*n
def base():
    return read(C/'base.json')['choice']
def meta():
    assert digest(STATS)==OFFICIAL_STATS_SHA
    return dict(source=OFFICIAL_SHA,normalization='min/max',stats=read(STATS),stats_sha256=OFFICIAL_STATS_SHA,variant='R06-untie-P1-P2')
def validate(x):
    assert all(x.get(k)==v for k,v in meta().items())
def atom_tensor(p,x):
    import torch
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.pending')
    torch.save(x,tmp)
    tmp.replace(p)

# Distinguish the original ep6 evaluation plans from the locked selected P1.
if (C/"base.json").exists():
    for _n in (2,5,6):
        TIMING_CASES[f"P1_N{_n}"]=(base(),1,_n)
