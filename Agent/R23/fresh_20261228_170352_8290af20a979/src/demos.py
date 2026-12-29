"""Read only selected original RoboTwin2.0 HDF5 and instruction members over HTTPS.

The split uses a per-cell deterministic permutation. Calibration occupies one
position in every five trajectories. The pilot uses positions 0 and 1 of each
click_bell cell. No task, setting or trajectory identity enters obs.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import cv2
import h5py
import numpy as np
import requests
import yaml

WORK = Path(os.environ["WORK"]).resolve()
RUN = os.environ["RUN_ID"]
RAW = WORK / "raw"
RT = WORK / "deps/RoboTwin"
REV = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
HF = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/" + REV
META = json.loads((WORK / "plans/sim_hf.json").read_text())
if META["sha"] != REV or not str(META["id"]).lower().endswith("tianxingchen/robotwin2.0"):
    raise RuntimeError("Unexpected dataset metadata")
FILES = {s["rfilename"]:s for s in META["siblings"]}
TASKS = tuple(yaml.safe_load((RT / "task_config/_eval_step_limit.yml").read_text()))
N = {"clean":50, "randomized":500}
CAMS = ("head","left","right")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _inside(p):
    p = Path(p).resolve()
    if not p.is_relative_to(WORK):
        raise ValueError(p)
    return p


def _write(p, data):
    p = _inside(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if p.read_bytes() != data:
            raise RuntimeError(f"Existing file differs: {p}")
        return
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)


def _json_line(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n").encode()


def _prefix(task, setting):
    if task not in TASKS or setting not in N:
        raise ValueError((task,setting))
    return f"aloha-agilex_{setting}_{N[setting]}"


class _ZipRange:
    """Bounded seekable range reader. Revalidate the response for every seek."""
    def __init__(self, task, setting):
        self.prefix = _prefix(task, setting)
        self.archive = FILES[f"dataset/{task}/{self.prefix}.zip"]
        self.url = HF + "/" + self.archive["rfilename"]
        self.size = self.archive["size"]
        self.pos = 0
        self.session = requests.Session()
        self.target = RAW / task / setting
        self.target.mkdir(parents=True, exist_ok=True)
        self.low, self.block = 0, b""
        self.tail_start = max(0, self.size - (128 if setting == "clean" else 384)*1024)
        self.tail = self._get(self.tail_start, self.size)
        _write(self.target / "directory.bin", self.tail)
        self.zip = zipfile.ZipFile(self)
        if self.zip.start_dir < self.tail_start:
            raise RuntimeError("Unexpectedly long central directory")

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = (0,self.pos,self.size)[whence] + n
        if not 0 <= self.pos <= self.size:
            raise OSError("Invalid ZIP seek")
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        start = self.pos
        end = min(self.size, self.pos + n) if n >= 0 else self.size
        if start >= self.tail_start:
            low, data = self.tail_start, self.tail
        else:
            if start < self.low or end > self.low + len(self.block):
                self._fetch(start, end)
            low, data = self.low, self.block
        self.pos = end
        return data[start-low:end-low]

    def _get(self, start, end):
        if end - start > 256*1024*1024 or end <= start:
            raise ValueError((start,end))
        expected = f"bytes {start}-{end-1}/{self.size}"
        for attempt in range(5):
            t = time.time()
            try:
                with self.session.get(self.url, stream=True, timeout=(15,90),
                        headers={"Range":f"bytes={start}-{end-1}", "Accept-Encoding":"identity"}) as r:
                    if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                        raise OSError(f"range rejected: status {r.status_code} got {r.headers.get('Content-Range')}, wanted {expected}")
                    for response in [*r.history, r]:
                        linked = response.headers.get("x-linked-etag", "").strip('"')
                        if linked and linked != self.archive["lfs"]["sha256"]:
                            raise ValueError(f"Wrong HF object {linked}")
                    data = r.content
                    if len(data) != end-start:
                        raise OSError("Truncated response")
                    with (self.target / "range_log.jsonl").open("ab") as log:
                        log.write(_json_line(dict(run_id=RUN,url=self.url,ts=t,elapsed=time.time()-t,
                            status=r.status_code,content_range=expected,sha256=_sha(data),attempt=attempt)))
                    return data
            except (requests.RequestException, OSError) as err:
                print(self.archive["rfilename"], expected, type(err).__name__, attempt, flush=True)
                if attempt == 4:
                    raise RuntimeError(f"{self.url} {expected} failed {type(err).__name__}") from None
                time.sleep(2**attempt)

    def _fetch(self, start, end):
        end = min(self.size, max(start+8192, end))
        self.low, self.block = start, self._get(start, end)

    def extract(self, member, path):
        z = self.zip.getinfo(f"{self.prefix}/{member}")
        if path.exists():
            data = path.read_bytes()
        else:
            if z.header_offset < self.tail_start and not (
                self.low <= z.header_offset and z.header_offset + z.compress_size + 512 <= self.low + len(self.block)):
                self._fetch(z.header_offset, z.header_offset + z.compress_size + 1024)
            data = self.zip.read(z)
        if len(data) != z.file_size or binascii.crc32(data) != z.CRC:
            raise ValueError(f"ZIP directory CRC mismatch: {member}")
        _write(path, data)
        return dict(member=z.filename, header_offset=z.header_offset, compressed=z.compress_size,
                    size=z.file_size, crc32=f"{z.CRC:08x}", sha256=_sha(data))

    def close(self):
        self.zip.close()
        self.session.close()


def _order(task, setting):
    return sorted(range(N[setting]), key=lambda i:_sha(f"{RUN}/{task}/{setting}/{i}".encode()))


def _joints(f):
    ja = f["joint_action"]
    q = ja["vector"][:]
    parts = [ja[k][:].reshape(len(q), -1) for k in ("left_arm","left_gripper","right_arm","right_gripper")]
    if [v.shape[1] for v in parts] != [6,1,6,1] or not np.array_equal(q,np.column_stack(parts)):
        raise RuntimeError("Raw vector inconsistent with left6, left gripper, right6, right gripper")
    if len(q)<2 or not np.isfinite(q).all() or np.any(q[:, [6,13]] < -1e-4) or np.any(q[:, [6,13]]>1.0001):
        raise ValueError("Bad qpos")
    for camera in CAMS:
        if len(f[f"observation/{camera}_camera/rgb"]) != len(q):
            raise ValueError("Camera and state lengths differ")
    return np.asarray(q,dtype=np.float32)


def _rgb(f, cam, t):
    # RoboTwin's pkl2hdf5.py passes raw RGB straight to OpenCV imencode.
    # imdecode is its paired inverse. A second BGR conversion swaps R and B.
    raw = f[f"observation/{cam}_camera/rgb"][t]
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.dtype != np.uint8 or img.shape != (240,320,3):
        raise ValueError((cam,t,None if img is None else img.shape))
    return img


def fetch_cell(task,setting,per_cell):
    """Select the first per_cell ranks for an explicitly designated cell."""
    prefix = _prefix(task, setting)
    if not 1 <= per_cell <= N[setting]:
        raise ValueError(per_cell)
    files = _ZipRange(task, setting)
    try:
        result = []
        for rank, ep in enumerate(_order(task,setting)[:per_cell]):
            path = files.target / f"episode{ep}.hdf5"
            text = files.target / f"episode{ep}.json"
            h5 = files.extract(f"data/episode{ep}.hdf5",path)
            prompts = files.extract(f"instructions/episode{ep}.json",text)
            with h5py.File(path,"r") as f:
                q = _joints(f)
                pixels = {cam:_sha(_rgb(f,cam,0).tobytes()) for cam in CAMS}
            choices = json.loads(text.read_text())["seen"]
            if not choices or not all(isinstance(s,str) and s.strip() for s in choices):
                raise ValueError("Missing original training instruction")
            trajectory = f"{task}/{setting}/episode{ep}"
            idx = int(_sha(f"{RUN}/{trajectory}/seen".encode()),16) % len(choices)
            row = dict(run_id=RUN,task=task,setting=setting,trajectory=trajectory,episode=ep,
                       rank=rank,split="cal" if rank%5==1 else "train",
                       frames=len(q),transitions=len(q)-1,path=str(path),instruction_path=str(text),
                       instruction_index=idx,instruction_type="seen",instruction=choices[idx],
                       vector_fp32_sha256=_sha(q.tobytes()),rgb0_sha256=pixels,
                       hdf5=h5,prompts=prompts,source=files.url,revision=REV,
                       archive_nbytes=files.size,archive_lfs_sha256=files.archive["lfs"]["sha256"],
                       zip_tail_sha256=_sha(files.tail))
            _write(path.with_suffix(".source.json"),_json_line(row))
            print("RAW",trajectory,row["split"],row["frames"],h5["crc32"],flush=True)
            result.append(row)
        return result
    finally:
        files.close()


def fetch(tasks, per_cell, manifest, settings=("clean","randomized"), workers=1):
    from concurrent.futures import ThreadPoolExecutor
    cells = [(task,setting) for task in tasks for setting in settings]
    if len(cells)!=len(set(cells)) or not cells or not 1<=workers<=8:
        raise ValueError(cells)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = pool.map(lambda pair: fetch_cell(*pair,per_cell),cells)
        rows = [row for group in groups for row in group]
    _write(manifest,b"".join(_json_line(row) for row in rows))
    return rows


def rows(manifest):
    if isinstance(manifest, (str,Path)):
        entries = [json.loads(s) for s in _inside(manifest).read_text().splitlines() if s]
    else:
        entries = list(manifest)
    seen = set()
    for row in entries:
        task,setting,ep = row["task"],row["setting"],row["episode"]
        prefix = _prefix(task,setting)
        traj = f"{task}/{setting}/episode{ep}"
        if (row["run_id"] != RUN or row["revision"] != REV or row["trajectory"] != traj
            or traj in seen or row["source"] != f"{HF}/dataset/{task}/{prefix}.zip"
            or row["instruction_type"] != "seen" or _order(task,setting)[row["rank"]] != ep
            or row["split"] != ("cal" if row["rank"]%5==1 else "train")):
            raise ValueError(f"Invalid run, duplicate trajectory or split: {traj}")
        seen.add(traj)
    return entries


def iter_samples(manifest, split=None, stride=24):
    """Yield a current observation and 32 future raw commands from one trajectory.

    On every row rank % 5 == 1 is cal, the remainder is train. Default stride
    corresponds to E=24. Valid marks true commands; consume valid[:24] for loss.
    """
    if split not in {None,"train","cal"} or stride < 1:
        raise ValueError((split,stride))
    for row in rows(manifest):
        if split is not None and row["split"] != split:
            continue
        path, text = _inside(row["path"]),_inside(row["instruction_path"])
        if (_sha(path.read_bytes()) != row["hdf5"]["sha256"] or
            _sha(text.read_bytes()) != row["prompts"]["sha256"] or
            json.loads(text.read_text())["seen"][row["instruction_index"]] != row["instruction"]):
            raise RuntimeError(f"Demo signature changed: {row['trajectory']}")
        with h5py.File(path,"r") as f:
            raw = _joints(f)
            if _sha(raw.tobytes()) != row["vector_fp32_sha256"]:
                raise RuntimeError("Raw state digest changed")
            for t in range(0,len(raw)-1,stride):
                obs = {name:_rgb(f,name,t) for name in CAMS}
                obs.update(state=raw[t].copy(), instruction=row["instruction"])
                indices = t + 1 + np.arange(32)
                valid = indices < len(raw)
                action = raw[np.minimum(indices,len(raw)-1)]
                if (not np.array_equal(action[valid],raw[t+1:t+33]) or
                    not np.all(action[~valid] == raw[-1]) or not valid[0]):
                    raise RuntimeError("Timing or action padding error")
                yield dict(obs=obs,action=action,valid=valid,trajectory=row["trajectory"],
                           task=row["task"],setting=row["setting"],split=row["split"],t=t)


def audit(manifest, dest):
    """Audit small real trajectories without running a policy or fitting a router."""
    import torch
    from loopedwam.data.normalizer import MODES, load_normalizers
    stats = WORK / "weights/robotwin50/LoopedWAM-E/dataset_stats.json"
    norms = load_normalizers(stats,MODES["robotwin"])
    reports = []
    samples = rows(manifest)
    for row in samples:
        windows, padded, nontrivial, clipped, max_err = 0,0,0,0,0.
        boundary = []
        with h5py.File(row["path"],"r") as f:
            q = _joints(f)
            for sample in iter_samples([row],stride=1):
                t, act, valid = sample["t"], sample["action"],sample["valid"]
                assert np.array_equal(sample["obs"]["state"],q[t])
                assert np.array_equal(act[0],q[t+1])
                assert valid.sum() == min(len(q)-1-t,32)
                if t % 24 == 0 or t == len(q)-2:
                    boundary.append(dict(t=t,valid=int(valid.sum()),qpos=q[t].tolist(),
                        action0=act[0].tolist(),images={c:_sha(sample["obs"][c].tobytes()) for c in CAMS}))
                nontrivial += int(not np.array_equal(act[0],q[t]))
                windows += 1
                padded += int((~valid).sum())
            for key, vec in (("state",q[:-1]),("action",q[1:])):
                raw = torch.tensor(vec)
                norm = norms[key]
                scaled = norm.forward(raw)
                mask = scaled.abs()<5.0
                clipped += int((~mask).sum())
                err = (norm.backward(scaled) - raw).abs()
                max_err = max(max_err,err[mask].max().item())
            assert max_err < 1e-5 and nontrivial and padded
            reports.append(dict(trajectory=row["trajectory"],split=row["split"],
                hdf5_sha256=row["hdf5"]["sha256"],hdf5_crc32=row["hdf5"]["crc32"],
                instruction=row["instruction"],windows=windows,nonidentical_next=nontrivial,
                padded=padded,unclipped_normalization_roundtrip_max=max_err,clipped=clipped,
                continuous_gripper_entries=int(((q[:,[6,13]]>0)&(q[:,[6,13]]<1)).sum()),
                boundaries=boundary))
    summary = dict(run_id=RUN,revision=REV,mode=MODES["robotwin"],
        manifest_sha256=_sha(b"".join(_json_line(r) for r in samples)),
        stats_sha256=_sha(stats.read_bytes()), split="per-task and setting SHA256 permutation, ranks 1 mod 5 cal",
        image="native RGB via OpenCV imdecode inverse of raw OpenCV imencode, no second BGR swap",
        ordering="left 6, continuous left gripper, right 6, continuous right gripper",
        action="state=vector[t], action[i]=vector[min(t+i+1,T-1)], valid[i]=(t+i+1<T)",
        source_files=[str(p.resolve()) for p in (
            RT/"envs/_base_task.py",RT/"envs/utils/pkl2hdf5.py",RT/"policy/pi0/scripts/process_data.py",
            RT/"policy/DP/process_data.py",WORK/"deps/LoopedWAM/src/loopedwam/data/windows.py",
            WORK/"deps/LoopedWAM/src/loopedwam/data/normalizer.py")],
        trajectories=reports)
    _write(dest,_json_line(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--tasks",nargs="+",default=["click_bell"])
    parser.add_argument("--per-cell",type=int,default=2)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--read-only",action="store_true")
    args = parser.parse_args()
    if args.work.resolve() != WORK or args.run_id != RUN:
        parser.error("Wrong work/run_id")
    tasks = TASKS if args.tasks == ["all"] else args.tasks
    if not args.read_only:
        fetch(tasks,args.per_cell,args.manifest,workers=args.workers)
    if args.audit:
        report = audit(args.manifest,args.audit)
        print("AUDIT",len(report["trajectories"]),sum(r["windows"] for r in report["trajectories"]))
