"""Content-verified, restartable retrieval of the four benchmark files."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, subprocess, hashlib, shutil, time, re, fcntl, sys

OUT = Path(__file__).resolve().parents[1]
REV = "79fd79721b80dead1a38fca88183164d81d02d54"
ROOT = OUT / "weights"
EXPECTED = {k: h for h, k in (l.split() for l in (OUT / "review/expected.sha256").read_text().splitlines())}
SIZES = {"robocasa_gr1": 2340640237, "robotwin50": 2340331885}


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for piece in iter(lambda: f.read(8 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def curl(k, p, *args):
    return subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "15",
            "--max-time",
            "180",
            "--speed-limit",
            "1024",
            "--speed-time",
            "30",
            "--retry",
            "3",
            *args,
            "-o",
            str(p),
            "https://huggingface.co/anhdao69/LoopedWAM/resolve/" + REV + "/" + k,
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def fetch(k, h, workers):
    p = ROOT / k
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        if sha(p) != h:
            raise ValueError(f"invalid existing file {p}")
        print("verified", k)
        return
    tmp = p.with_suffix(p.suffix + ".partial")
    if k.endswith("json"):
        curl(k, tmp)
    else:
        d = OUT / "cache" / REV / h
        d.mkdir(exist_ok=True, parents=True)
        n = SIZES[k.split("/")[0]]
        prefix = tmp.stat().st_size if tmp.exists() else 0
        if prefix == n and sha(tmp) != h:
            tmp.rename(tmp.with_name(tmp.name + ".bad." + str(time.time_ns())))
            d.rename(d.with_name(h + ".bad." + str(time.time_ns())))
            raise ValueError("bad partial quarantined, rerun")

        def part(a):
            b = min(n, a + (16 << 20)) - 1
            t = d / f"{a}-{b}"
            if t.exists() and t.stat().st_size == b - a + 1:
                return t
            u = t.with_suffix(".tmp")
            for j in range(5):
                start = a + (u.stat().st_size if u.exists() else 0)
                if start > b:
                    u.unlink()
                    start = a
                x = d / f"{a}.dl"
                try:
                    header = curl(k + f"?r={start}", x, "-D", "-", "--range", f"{start}-{b}").decode("latin1")
                    if (
                        f"content-range: bytes {start}-{b}/{n}" not in header.lower()
                        or x.stat().st_size != b - start + 1
                    ):
                        raise ValueError("bad range")
                    with x.open("rb") as fi, u.open("ab") as fo:
                        shutil.copyfileobj(fi, fo)
                    x.unlink()
                    os.replace(u, t)
                    print(time.ctime(), k, a, b, flush=True)
                    return t
                except Exception as e:
                    print(type(e).__name__, a, j, flush=True)
                    time.sleep(2**j)
            raise RuntimeError((k, a))

        with ThreadPoolExecutor(workers) as pool:
            chunks = list(pool.map(part, range(prefix, n, 16 << 20)))
        joined = d / "assembled"
        with joined.open("wb") as fo:
            for f in ([tmp] if prefix else []) + chunks:
                with f.open("rb") as fi:
                    shutil.copyfileobj(fi, fo, 4 << 20)
        os.replace(joined, tmp)
    if sha(tmp) != h:
        raise ValueError("wrong SHA " + k)
    os.replace(tmp, p)
    if k.endswith(".pt"):
        shutil.rmtree(d)
    print("verified", k, flush=True)


def main(bench):
    lock = (OUT / "tmp" / ("fetch-" + bench + ".lock")).open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX)
    off = {k: h for h, k in (l.split() for l in (ROOT / "SHA256SUMS").read_text().splitlines())}
    for k, h in EXPECTED.items():
        if k.startswith(bench + "/"):
            if off[k] != h:
                raise ValueError("wrong upstream manifest")
            fetch(k, h, int(os.getenv("JOBS", "12")))


if __name__ == "__main__":
    main(sys.argv[1])
