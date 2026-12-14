import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def fetch(row):
    target = Path("simulator/datasets/libero_hdf5") / row["path"]
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        if target.stat().st_size != row["size"]:
            raise ValueError(target)
        return
    part = target.with_suffix(".part")
    for attempt in range(4):
        try:
            digest = hashlib.sha256()
            start = part.stat().st_size if part.exists() else 0
            if start >= row["size"]:
                start = 0
            with requests.get(f"https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/{row['path']}",
                              headers={"Range": f"bytes={start}-"}, stream=True, timeout=120) as response:
                response.raise_for_status()
                resume = start and response.status_code == 206
                if resume:
                    with part.open("rb") as previous:
                        for chunk in iter(lambda: previous.read(1024 * 1024), b""):
                            digest.update(chunk)
                with part.open("ab" if resume else "wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        digest.update(chunk)
                        output.write(chunk)
            if digest.hexdigest() != row["lfs"]["oid"]:
                raise ValueError(f"Checksum error {part}")
            part.replace(target)
            print(target, flush=True)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tasks = []
    for suite in ("libero_spatial", "libero_10"):
        response = requests.get(f"https://huggingface.co/api/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/{suite}", timeout=30)
        response.raise_for_status()
        tasks.append([row for row in response.json() if row["path"].endswith(".hdf5")])
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, (row for pair in zip(*tasks, strict=True) for row in pair)))
