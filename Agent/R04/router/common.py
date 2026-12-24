"""File integrity helpers shared by the R04 Stage 2 processes."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work"
OLD = HERE.parents[2] / "experiments/2026-12-15/05-ten-hour"
IDENTITY = "b1e2b44825b941028bacb659a07b904e"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    tmp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())
