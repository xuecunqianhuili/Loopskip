"""Wait for contiguous, complete coverage. A SHA256 mismatch never produces a loadable path."""

from common import DIT, SHA, digest
from pathlib import Path
import os
import time

SIZE = 5676070424
CHUNK = 128 << 20
serial = Path(str(DIT) + ".part")
pieces = DIT.parent / "ranges"


def assemble():
    while not DIT.exists():
        time.sleep(5)
        if not serial.is_file():
            continue
        boundary = SIZE
        for pos in reversed(range(0, SIZE, CHUNK)):
            p = pieces / str(pos)
            if p.is_file() and p.stat().st_size == boundary - pos:
                boundary = pos
            else:
                break
        if serial.stat().st_size < boundary:
            continue
        target = DIT.parent / "combined.tmp"
        print(time.time(), "complete coverage, serial prefix", boundary, flush=True)
        with target.open("wb") as out, serial.open("rb") as src:
            for pos in range(0, boundary, CHUNK):
                out.write(src.read(min(CHUNK, boundary - pos)))
            for pos in range(boundary, SIZE, CHUNK):
                out.write((pieces / str(pos)).read_bytes())
        assert target.stat().st_size == SIZE and digest(target) == SHA
        if not DIT.exists():
            os.link(target, DIT)
        target.unlink()
    assert digest(DIT) == SHA
    print(time.time(), "verified", DIT, SHA, flush=True)


if __name__ == "__main__":
    assemble()
