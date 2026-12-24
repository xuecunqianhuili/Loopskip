"""Optional ranged acquisition from the same pinned Wan-AI repository."""

import concurrent.futures as cf
from pathlib import Path
import os, subprocess, time
from common import DIT, SHA, digest

size = 5676070424
base = "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/37ec512624d61f7aa208f7ea8140a131f93afc9a/"
serial = Path(str(DIT) + ".part")
tmp = DIT.parent / "ranges"
tmp.mkdir(exist_ok=True)
if DIT.exists():
    assert digest(DIT) == SHA
    raise SystemExit
chunk = 128 << 20


def get(offset):
    p = tmp / str(offset)
    end = min(size, offset + chunk)
    if serial.exists() and serial.stat().st_size >= end:
        return
    if p.exists() and p.stat().st_size == end - offset:
        return
    for attempt in range(32):
        if DIT.exists():
            return
        got = p.stat().st_size if p.exists() else 0
        if got == end - offset:
            break
        assert 0 <= got < end - offset
        piece = p.with_suffix(".partial")
        left, right = offset + got, min(end, offset + got + (16 << 20))
        rc = subprocess.run(
            [
                "curl",
                "--http1.1",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--max-time",
                "180",
                "--range",
                f"{left}-{right - 1}",
                base + DIT.name,
                "-o",
                str(piece),
            ]
        )
        if not rc.returncode and piece.stat().st_size == right - left:
            with p.open("ab") as stream:
                stream.write(piece.read_bytes())
            piece.unlink()
        else:
            time.sleep(3)
    assert p.stat().st_size == end - offset
    print(time.time(), offset, end, flush=True)


with cf.ThreadPoolExecutor(2) as pool:
    list(pool.map(get, reversed(range(0, size, chunk))))
if not DIT.exists():
    assembled = tmp / "assemble.tmp"
    with assembled.open("wb") as f, serial.open("rb") as s:
        for off in range(0, size, chunk):
            p = tmp / str(off)
            if p.is_file() and p.stat().st_size == min(size - off, chunk):
                f.write(p.read_bytes())
            else:
                s.seek(off)
                f.write(s.read(chunk))
    assert digest(assembled) == SHA
    if not DIT.exists():
        os.link(assembled, DIT)
    assembled.unlink()
assert digest(DIT) == SHA
print("Verified", SHA, flush=True)
for off in range(0, size, chunk):
    (tmp / str(off)).unlink(missing_ok=True)
