import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "third_git"
paths = [SOURCES / "Looped-DiT", SOURCES / "LoopedWAM/src"]
if not all(path.is_dir() for path in paths):
    raise RuntimeError("Run bash init_workspace.sh core in LooSkip first")
sys.path[:0] = list(map(str, paths))
try:
    from looped_dit.diffusion import deep_supervision_weights
    from looped_dit.model import exclusive_self_attention
    from loopedwam.data.normalizer import Normalizer
finally:
    del sys.path[:len(paths)]


__all__ = ["ROOT", "Normalizer", "deep_supervision_weights", "exclusive_self_attention"]
