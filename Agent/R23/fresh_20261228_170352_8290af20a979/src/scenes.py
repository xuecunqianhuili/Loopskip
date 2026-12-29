"""Deterministic R23 scene streams, signed resumable shards and sealed manifest.

Each entire (task, setting) cell belongs to one shard. A candidate is reserved
before SAPIEN setup and advanced only on explicit acceptance / expert rejection.
An exception or uncommitted process exit consumes an attempt but never a seed.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import uuid

import numpy as np

WORK=Path(os.environ["WORK"]).resolve()
RUN=os.environ["RUN_ID"]
PROTOCOL=WORK/"plans/protocol.json"
RT=WORK/"deps/RoboTwin"
SCHEMA=1


def raw(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(Path(p).read_bytes())


def read(p):
    return json.loads(Path(p).read_text())


def write(p,data,replace=False):
    if WORK not in p.resolve().parents:
        raise ValueError("Refusing to write outside WORK")
    if not replace and p.exists():
        if p.read_bytes()!=data:
            raise RuntimeError(f"Sealed artifact differs: {p}")
        return
    tmp=p.with_name(f".{p.name}.{uuid.uuid4().hex}.part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(p,data,replace=False):
    write(p,raw({"payload":data,"sha256":sha(raw(data))}),replace=replace)


def unseal(p):
    record=read(p)
    d=record["payload"]
    if record["sha256"]!=sha(raw(d)) or d["run_id"]!=RUN:
        raise RuntimeError(f"Invalid signed data in {p}")
    return d


def locked(p):
    f=p.open("a")
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def selected(values,official):
    keys=[key for part in values for key in part.split(",")]
    if keys==["all"]:
        return list(official)
    if len(set(keys))!=len(keys) or set(keys)-set(official):
        raise ValueError(f"Unexpected or duplicate selection: {keys}")
    return [k for k in official if k in keys]


def plan_from_args(a):
    if (a.work.resolve()!=WORK or Path(__file__).resolve()!=WORK/"src/scenes.py" or
        a.run_id!=RUN or RUN!="R23_"+WORK.name.removeprefix("fresh_")):
        raise ValueError("Explicit WORK and run_id must match this workspace")
    protocol=read(PROTOCOL)
    if protocol["run_id"]!=RUN or protocol["WORK"]!=str(WORK):
        raise ValueError("Protocol identity mismatch")
    flow=protocol["streams"]
    tasks=selected(a.tasks,flow["task_order"])
    settings=selected(a.settings,flow["setting_order"])
    cells=[]
    for i,task in enumerate(flow["task_order"]):
        for j,setting in enumerate(flow["setting_order"]):
            if task in tasks and setting in settings:
                order=2*i+j
                cells.append(dict(task=task,setting=setting,order=order,
                    first=flow[a.split]+order*10000,step_limit=protocol["simulation"]["tasks"][task]))
    if not 1<=a.num_shards<=len(cells) or not 1<=a.per_cell<=10000:
        raise ValueError("Invalid number of shards, selected cells or requested initial states")
    if a.split=="dev" and (len(cells)!=100 or a.per_cell!=2):
        raise ValueError("Dev200 requires the full 50 tasks, both settings and exactly two accepted scenes per cell")
    if a.merge and a.shard_id is not None:
        raise ValueError("--merge consumes all shards, omit --shard-id")
    if not a.merge and (a.shard_id is None or not 0<=a.shard_id<a.num_shards):
        raise ValueError("Specify one valid --shard-id")
    name=a.name or a.split
    if not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}",name):
        raise ValueError(name)
    root=(WORK/"scenes"/name).resolve()
    if root.parent!=WORK/"scenes":
        raise ValueError(root)
    for file,h in protocol["source_sha256"].items():
        if digest(file)!=h:
            raise RuntimeError(f"Official source changed: {file}")
    files=[WORK/"src/scenes.py", WORK/"src/sim.py", WORK/"src/sim_render.py",PROTOCOL,
           WORK/"plans/curobo.sha256", WORK/"plans/assets.expected",WORK/"bin/active",WORK/"bin/env"]
    files.extend(RT/"envs"/f"{task}.py" for task in tasks)
    files.extend(RT/"description/task_instruction"/f"{task}.json" for task in tasks)
    files.extend(RT/"assets/embodiments/aloha-agilex"/name for name in
                 ["config.yml","curobo_left.yml","curobo_right.yml"])
    sources={str(p):digest(p) for p in files}
    # Generate the exact official per-query CPU noise, without consuming any
    # process-global generator. Same value across all cells and policies.
    noise_spec=protocol["policy"]["noise"]
    if noise_spec != {"shape":[1,32,14],"dtype":"fp32","per_query_cpu_seed":42}:
        raise ValueError("Unexpected noise protocol")
    import torch
    noise=torch.randn((1,32,14),generator=torch.Generator(device="cpu").manual_seed(42),
                      device="cpu",dtype=torch.float32).numpy().tobytes()
    spec=dict(run_id=RUN,work=str(WORK),root=str(root),schema=SCHEMA,split=a.split,
        per_cell=a.per_cell,num_shards=a.num_shards,candidate_limit=10000,
        cells=cells,assignment="canonical selected cell position modulo num_shards",
        sources=sources,noise={**noise_spec,"sha256":sha(noise),"path":str(root/"noise.fp32")})
    return root,spec,noise


def register(a,root,spec,noise):
    if a.merge or a.resume:
        if not (root/"plan.json").is_file():
            raise RuntimeError("No explicit signed checkpoint for this dataset")
    root.mkdir(exist_ok=True,parents=True)
    # Concurrent first launches may arrive in either order. All use the same
    # canonical plan. The full protocol and chosen task code are part of it.
    with (root/"plan.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/"plan.json").is_file():
            if unseal(root/"plan.json")!=spec or digest(root/"noise.fp32")!=spec["noise"]["sha256"]:
                raise RuntimeError("Stage signature, noise or scene protocol mismatch")
        else:
            write(root/"noise.fp32",noise)
            seal(root/"plan.json",spec)


def assigned(spec,shard):
    return spec["cells"][shard::spec["num_shards"]]


def empty(spec,shard):
    return dict(run_id=RUN,signature=sha(raw(spec)),shard_id=shard,events=[],pending=None)


def next_row(spec,shard,position,offset,accepted):
    cells=assigned(spec,shard)
    if position==len(cells):
        return None
    if offset>=spec["candidate_limit"]:
        raise RuntimeError("No more candidates in this cell, never spill into the next stream")
    c=cells[position]
    seed=c["first"]+offset
    key=f"{spec['split']}.{c['task']}.{c['setting']}.{seed}"
    return dict(run_id=RUN,key=key,task=c["task"],setting=c["setting"],seed=seed,
        split=spec["split"],cell_index=c["order"],candidate_offset=offset,
        episode_index=accepted,step_limit=c["step_limit"])


def attempt_dir(root,shard,row,attempt):
    return root/f"shard_{shard:04d}"/row["key"]/f"attempt_{attempt:05d}"


def expected_pending(root,spec,shard,row,attempt):
    return dict(row=row,attempt=attempt,record_dir=str(attempt_dir(root,shard,row,attempt)),
                run_id=RUN,shard_id=shard,signature=sha(raw(spec)))


def replay_state(root,spec,shard,state,verify=False):
    original=empty(spec,shard)
    if any(state[k]!=original[k] for k in ("signature","run_id","shard_id")):
        raise RuntimeError("Foreign state")
    position=offset=accepted=attempt=0
    rows=[]
    for record in state["events"]:
        row=next_row(spec,shard,position,offset,accepted)
        if row is None:
            raise RuntimeError("Unexpected extra events")
        pending=expected_pending(root,spec,shard,row,attempt)
        if record["reservation"]!=pending:
            raise RuntimeError("Changed scene order or unexpected retry")
        if verify:
            folder=Path(pending["record_dir"])
            if unseal(folder/"receipt.json")!=record or unseal(folder/"reservation.json")!=pending:
                raise RuntimeError("Attempt changed after commit")
            for file,h in record["hashes"].items():
                if digest(folder/file)!=h:
                    raise RuntimeError(f"Changed evidence: {folder/file}")
        if record["outcome"] in ("interrupted","infrastructure"):
            attempt+=1
            continue
        if record["outcome"]=="accepted":
            if any(record["scene"].get(k)!=v for k,v in row.items()):
                raise RuntimeError("Accepted row is inconsistent with its reservation")
            rows.append(record["scene"])
            accepted+=1
        elif record["outcome"]!="rejected" or not record["reason"]:
            raise RuntimeError("Only a documented rejection can advance the stream")
        attempt=0
        offset+=1
        if accepted==spec["per_cell"]:
            position+=1
            accepted=offset=0
    row=next_row(spec,shard,position,offset,accepted)
    pending=expected_pending(root,spec,shard,row,attempt) if row else None
    if state["pending"] is not None and state["pending"]!=pending:
        raise RuntimeError("Uncommitted reservation mismatch")
    return pending,rows


def accepted_row(spec,row,folder,record):
    if any(record.get(k)!=v for k,v in row.items()) or read(folder/"sim_accepted.json")!=record:
        raise ValueError("Prepared scene key or native step limit changed")
    scene=read(folder/"sim_scene.json")
    initial=record["initial"]
    if (scene["instruction"]!=record["instruction"] or scene["instruction_type"]!="unseen" or
        not record["instruction"].strip() or scene["scene_sha256"]!=initial["scene_sha256"] or
        scene["key"]!=row["key"] or scene["seed"]!=row["seed"] or scene["step_limit"]!=row["step_limit"]):
        raise ValueError("Invalid initial scene or language evidence")
    with np.load(folder/"sim_initial.npz",allow_pickle=False) as data:
        for field in ("head","left","right","state"):
            if sha(data[field].tobytes())!=initial["hashes"][field]:
                raise ValueError("Initial native frame/state hash mismatch")
        if str(data["instruction"].item())!=record["instruction"]:
            raise ValueError("Instruction changed")
    return dict(record,instruction_type="unseen",noise=spec["noise"],record_dir=str(folder),
                initial_file=str(folder/"sim_initial.npz"),camera_file=str(folder/"sim_cameras.json"),
                scene_file=str(folder/"sim_scene.json"),scene_signature=sha(raw(spec)))


def receipt(pending,outcome,reason=None,scene=None):
    folder=Path(pending["record_dir"])
    files=["reservation.json","sim_events.jsonl","sim_config.json","sim_scene.json","sim_modules.json",
           "sim_cameras.json","sim_initial.npz","sim_accepted.json","sim_obs.jsonl","exception.txt"]
    hashes={n:digest(folder/n) for n in files if (folder/n).is_file()}
    event=dict(run_id=RUN,reservation=pending,outcome=outcome,reason=reason,
               scene=scene,hashes=hashes,end_ns=time.time_ns(),pid=os.getpid())
    seal(folder/"receipt.json",event)
    return event


def commit(state,checkpoint,event):
    if state["pending"]!=event["reservation"]:
        raise ValueError("Attempt did not match pending scene")
    state["events"].append(event)
    state["pending"]=None
    seal(checkpoint,state,replace=True)
    print("SCENE",event["outcome"],event["reservation"]["row"]["key"],
          "attempt",event["reservation"]["attempt"],event["reason"] or "",flush=True)


def run_shard(a,root,spec):
    import sim
    shard=a.shard_id
    directory=root/f"shard_{shard:04d}"
    directory.mkdir(exist_ok=True)
    checkpoint=directory/"state.json"
    with locked(directory/"shard.lock"):
        if a.resume:
            state=unseal(checkpoint)
            replay_state(root,spec,shard,state,verify=True)
            if state["pending"]:
                pending=state["pending"]
                folder=Path(pending["record_dir"])
                folder.mkdir(parents=True,exist_ok=True)
                seal(folder/"reservation.json",pending)
                if (folder/"receipt.json").exists():
                    event=unseal(folder/"receipt.json")
                else:
                    event=receipt(pending,"interrupted","Uncommitted previous process exit, retry same scene key")
                commit(state,checkpoint,event)
                replay_state(root,spec,shard,state,verify=True)
        else:
            if checkpoint.exists():
                raise FileExistsError(f"Use --resume with exactly this WORK, run_id and plan: {checkpoint}")
            state=empty(spec,shard)
            seal(checkpoint,state)
        launch=dict(run_id=RUN,pid=os.getpid(),started_ns=time.time_ns(),argv=sys.argv,
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),signature=state["signature"])
        with (directory/"launches.jsonl").open("ab") as f:
            f.write(raw(launch))
        while True:
            pending,rows=replay_state(root,spec,shard,state)
            if pending is None:
                break
            state["pending"]=pending
            seal(checkpoint,state,replace=True)
            folder=Path(pending["record_dir"])
            folder.mkdir(parents=True,exist_ok=False)
            seal(folder/"reservation.json",pending)
            row=pending["row"]
            try:
                accepted=sim.prepare(row,folder)
                if accepted is not None:
                    scene=accepted_row(spec,row,folder,accepted)
                    event=receipt(pending,"accepted",scene=scene)
                else:
                    events=[json.loads(line) for line in (folder/"sim_events.jsonl").read_text().splitlines()]
                    rejected=next(d for d in events if d["event"]=="rejected")
                    event=receipt(pending,"rejected",reason=rejected["reason"])
            except BaseException as exc:
                if not (folder/"receipt.json").exists():
                    write(folder/"exception.txt",traceback.format_exc().encode())
                    event=receipt(pending,"infrastructure",reason=repr(exc))
                    commit(state,checkpoint,event)
                raise
            commit(state,checkpoint,event)
        seal(directory/"complete.json",dict(run_id=RUN,shard_id=shard,
            signature=state["signature"],state_sha256=digest(checkpoint),accepted=len(rows)))
        print("SHARD_COMPLETE",shard,len(rows),flush=True)


def merge(root,spec):
    rows=[]
    events=[]
    checkpoints={}
    with locked(root/"merge.lock"):
        for shard in range(spec["num_shards"]):
            directory=root/f"shard_{shard:04d}"
            checkpoint=directory/"state.json"
            with locked(directory/"shard.lock"):
                complete=unseal(directory/"complete.json")
                state=unseal(checkpoint)
                pending,part=replay_state(root,spec,shard,state,verify=True)
                if pending is not None or complete!=dict(run_id=RUN,signature=sha(raw(spec)),
                        shard_id=shard,state_sha256=digest(checkpoint),accepted=len(part)):
                    raise RuntimeError(f"Shard {shard} incomplete")
                checkpoints[str(shard)]=complete["state_sha256"]
                events.extend(state["events"])
                rows.extend(part)
        rows.sort(key=lambda x:(x["cell_index"],x["candidate_offset"]))
        events.sort(key=lambda x:(x["reservation"]["row"]["seed"],x["reservation"]["attempt"]))
        if len(rows)!=len(spec["cells"])*spec["per_cell"] or len({r["key"] for r in rows})!=len(rows) or len({r["seed"] for r in rows})!=len(rows):
            raise RuntimeError("Incomplete or duplicate scene manifest")
        counts={k:sum(event["outcome"]==k for event in events)
                for k in ("accepted","rejected","interrupted","infrastructure")}
        if counts["accepted"]!=len(rows):
            raise RuntimeError("Accepted count mismatch")
        journal=root/"attempts.jsonl"
        write(journal,b"".join(raw(e) for e in events))
        manifest=dict(run_id=RUN,split=spec["split"],work=str(WORK),
            stream_plan=str(root/"plan.json"),plan_signature=sha(raw(spec)),shard_checkpoints=checkpoints,
            counts=counts,attempts=str(journal),attempts_sha256=digest(journal),
            rows=rows,rows_sha256=sha(raw(rows)))
        out=root/"manifest.json"
        write(out,raw(manifest))
        write(root/"manifest.sha256",f"{digest(out)}  {out}\n".encode())
        if read(out)!=manifest:
            raise RuntimeError("Manifest readback failed")
        print("SEALED",out,digest(out),counts,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--split",choices=("training","calibration","dev"),required=True)
    p.add_argument("--tasks",nargs="+",default=["all"])
    p.add_argument("--settings",nargs="+",default=["all"])
    p.add_argument("--per-cell",type=int,required=True)
    p.add_argument("--name")
    p.add_argument("--num-shards",type=int,required=True)
    p.add_argument("--shard-id",type=int)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--merge",action="store_true")
    args=p.parse_args()
    root,spec,noise=plan_from_args(args)
    register(args,root,spec,noise)
    if args.merge:
        merge(root,spec)
    else:
        run_shard(args,root,spec)


if __name__=="__main__":
    main()
