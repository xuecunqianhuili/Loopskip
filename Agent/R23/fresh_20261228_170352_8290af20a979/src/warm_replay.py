"""Additional R23 training forks, one environment process and one B1 TrainingFork server.

"check" authenticates inputs on CPU. "run" calls replay.child directly, which
creates a fresh hbridge session, queue, recording DB and VerifiedEpisode per
rollout. Only the simulator process stays alive across resets. No served
policy calls in the independent command-prefix diagnostic.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import traceback

import replay as rp
import scenes as sc

W, RID = rp.W, rp.RID
SELF = W / "src/warm_replay.py"
STAGES = (0, "diagnostic", *rp.BUDGETS)
FIXED = W / "router/Fixed42.pt"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def training(manifest):
    """Check the original scene ledger, including rejected and retried candidates."""
    m, root = rp.load(manifest), manifest.parent
    require(root.parent == W/"scenes" and manifest.name == "manifest.json" and
            manifest.with_suffix(".sha256").read_bytes() == f"{rp.digest(manifest)}  {manifest}\n".encode(),
            "Not a sealed scene manifest")
    spec = sc.unseal(root/"plan.json")
    signature = rp.sha(sc.raw(spec))
    require(m["run_id"] == spec["run_id"] == RID and m["work"] == spec["work"] == str(W)
            and m["split"] == spec["split"] == "training" and spec["root"] == str(root)
            and m["stream_plan"] == str(root/"plan.json") and m["plan_signature"] == signature
            and spec["schema"] == sc.SCHEMA, "Wrong run, stream or scene signature")
    expected = {"shape":[1,32,14], "dtype":"fp32", "per_query_cpu_seed":42,
                "path":str(root/"noise.fp32"), "sha256":rp.digest(root/"noise.fp32")}
    require(spec["noise"] == expected, "Noise identity")
    for file, digest in spec["sources"].items():
        require(rp.digest(file) == digest, f"Changed scene source {file}")
    rows, events, checkpoints = [], [], {}
    for i in range(spec["num_shards"]):
        folder = root/f"shard_{i:04d}"
        checkpoint = folder/"state.json"
        state = sc.unseal(checkpoint)
        pending, part = sc.replay_state(root, spec, i, state, verify=True)
        checkpoints[str(i)] = rp.digest(checkpoint)
        require(pending is None and state["pending"] is None and sc.unseal(folder/"complete.json") ==
                dict(run_id=RID, signature=signature, shard_id=i, state_sha256=checkpoints[str(i)],
                     accepted=len(part)), "Uncommitted scene shard")
        rows.extend(part)
        events.extend(state["events"])
    rows.sort(key=lambda r:(r["cell_index"], r["candidate_offset"]))
    events.sort(key=lambda e:(e["reservation"]["row"]["seed"], e["reservation"]["attempt"]))
    journal = root/"attempts.jsonl"
    require(m["attempts"] == str(journal) and m["attempts_sha256"] == rp.digest(journal)
            and journal.read_bytes() == b"".join(sc.raw(e) for e in events)
            and m["shard_checkpoints"] == checkpoints and m["rows_sha256"] == rp.sha(sc.raw(rows))
            and rows == rp.read_manifest(manifest)
            and len(rows) == m["counts"]["accepted"] == len(spec["cells"])*spec["per_cell"],
            "Training journal or accepted row mismatch")
    for r in rows:
        require(r["split"] == "training" and r["instruction_type"] == "unseen" and
                r["scene_signature"] == signature and r["noise"] == expected and "fork" not in r,
                "Training evidence changed")
    return rows


def inputs(a):
    require(Path(__file__).resolve() == SELF and Path(sc.__file__).resolve() == W/"src/scenes.py"
            and a.work == W == Path.cwd() and a.run_id == RID == sc.RUN,
            "Explicit WORK, script, cwd or run_id mismatch")
    manifest = rp.path(a.manifest)
    rows = training(manifest)
    selected = a.parent_index if a.parent_index is not None else list(range(len(rows)))
    require(selected == sorted(set(selected)) and 0 <= min(selected) <= max(selected) < len(rows)
            and a.fork_plan >= 1, "Use unique ascending zero-based parent indices and a positive fork plan")
    fixed = rp.load(FIXED.with_suffix(".json"))
    done = rp.load(W/"router/fixed/done.json")
    require(fixed["run_id"] == done["run_id"] == RID and fixed["kind"] == "Fixed42"
            and fixed["signature"] == done["signature"] and done["stage"] == "fixed"
            and fixed["sha256"] == rp.digest(FIXED) and fixed["report"] == done, "Fixed42 signature")
    seal = dict(run_id=RID, fixed=str(FIXED), fixed_sha256=fixed["sha256"], sources=rp.signature())
    sources = {f:rp.digest(W/f) for f in ("src/warm_replay.py", "src/scenes.py", "bin/active", "bin/env",
                  "router/Fixed42.json", "router/fixed/done.json")}
    info = dict(run_id=RID, work=str(W), manifest=str(manifest), manifest_sha256=rp.digest(manifest),
                plan_signature=rp.load(manifest)["plan_signature"], seal=seal, warm_sources=sources,
                parent_indices=selected, keys=[rows[i]["key"] for i in selected], plan_idx=a.fork_plan)
    return info, [(i,rows[i]) for i in selected]


def service(ready_file, seal):
    ready_file = rp.path(ready_file)
    r = rp.load(ready_file)
    require(rp.load(ready_file.with_suffix(".seal.json")) == seal and r["run_id"] == RID and
            r["policy"] == rp.POLICY and r["batch"] == 1 and r["gpu"].startswith("GPU-") and
            re.fullmatch(r"ws://127\.0\.0\.1:[0-9]+", r["url"]), "Wrong TrainingFork service")
    return dict(ready=str(ready_file), ready_sha256=rp.digest(ready_file),
                **{k:r[k] for k in ("pid","gpu","url","ready_ns")})


def terminal(job):
    """Use the committed SQLite row, even if the caller died before writing its reply."""
    eid = job["eid"]
    root = W/"records"/eid
    db = root/f"recording-{eid}.sqlite"
    if not db.exists():
        return None
    with closing(sqlite3.connect(rp.path(db).as_uri()+"?mode=ro", uri=True)) as conn:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_results'")
        if not exists.fetchone():
            return None
        rows = conn.execute("SELECT sid,eid,eval_id,task_name,status,metrics,steps FROM episode_results "
                            "WHERE status IN ('success','fail')").fetchall()
        if not rows:
            return None
        require(len(rows) == 1, "More than one terminal per dedicated eval ID")
        sid, uid, dbid, key, status, metrics, plans = rows[0]
        r = json.loads(metrics)
        expect = eid+"-RoboTwinR23"
        queue = conn.execute("SELECT eval_id,item,task_idx,shard_id,done FROM work_queue").fetchall()
        controls = conn.execute("SELECT count(*),min(step_id),max(step_id) FROM step_rows WHERE sid=? AND eid=?",
                                (sid,uid)).fetchone()
        require(queue == [(expect,0,0,0,1)] and dbid == expect and
                controls == (r["steps"],0,r["steps"]-1), "Incomplete shard or command journal")
    folder = rp.path(r["record_dir"])
    row = job["row"]
    require(folder == root/"episodes"/uid and rp.load(folder/"input.json") == row and
            rp.load(folder/"result.json") == r and r["run_id"] == RID and r["eval_id"] == eid and
            r["eid"] == uid and r["sid"] == sid and r["key"] == key == row["key"] and
            r["policy"] == rp.POLICY and r["shard_id"] == 0 and r["num_shards"] == 1 and
            all(r[k] == row[k] for k in ("task","setting","seed","instruction","step_limit")) and
            plans == r["plans"] == (r["steps"]+23)//24 and 0 < r["steps"] <= r["step_limit"] and
            ((status == "success" and r["success"] and r["termination"] == "eval_success") or
             (status == "fail" and not r["success"] and r["steps"] == r["step_limit"] and
              r["termination"] == "step_limit")), "Mismatched native terminal or session")
    return r


def audit(job, result):
    """Re-read signed job evidence after reset and again on explicit resume."""
    row, ctx = job["row"], job["row"]["fork"]
    branch, plan = ctx["branch"], ctx["plan"]
    diagnostic = branch == "diagnostic"
    folder = rp.path(job["diagnostic"] if diagnostic else result["record_dir"])
    events = [json.loads(line) for line in (folder/"sim_events.jsonl").read_text().splitlines()]
    names = [e["event"] for e in events]
    require(names[0] == "candidate" and names[-1] == "closed" and
            all(names.count(k) == 1 for k in ("expert_setup","expert_play","rollout_setup","rollout_ready")) and
            names.count("native_terminal") == int(not diagnostic) and
            all(e["key"] == row["key"] and e["run_id"] == RID for e in events),
            "Incomplete native setup, terminal or close evidence")
    if not diagnostic:
        require(result["env_pid"] == job["pid"] and result["service_pid"] == job["service"]["pid"]
                and result["gpu"] == job["service"]["gpu"], "Worker or server identity mismatch")
        if result["initial"] != row["initial"]:
            rp.fail(ctx,0,"manifest.initial",row["initial"],result["initial"])
        for n in range(result["plans"]):
            loc = folder/"plans"/f"{n:04d}"
            metadata = rp.load(loc/"policy.json")
            require(metadata == rp.load(loc/"metadata.json"), "Changed prediction metadata")
            rp.check_prediction(folder,ctx,n,metadata)
        if branch == 42:
            original = rp.load(rp.path(ctx["reference"])/"result.json")
            for k in ("success","steps","plans","termination"):
                if result[k] != original[k]:
                    rp.fail(ctx,result["steps"],"terminal."+k,original[k],result[k])
    if not branch:
        return
    # Check the exact control/observation order used by replay.diagnostic.
    steps = result["steps"] if branch == 42 else plan*24
    seen = []
    for step in range(steps+1):
        for kind in ("control","obs"):
            if kind == "control" and not step:
                continue
            if kind == "obs" and (step%24 or (step == steps and branch == 42)):
                continue
            name = f"{step:05d}_{kind}.json"
            actual = rp.load(folder/"prefix"/name)
            rp._ensure_same(ctx,name,actual)
            seen.append(actual)
    if diagnostic:
        require(result == dict(run_id=RID,exact=True,prefix_sha256=rp.sha(rp.encode(seen)),controls=steps,
                               observations=plan+1,parent_dir=ctx["reference"],diagnostic_dir=str(folder)),
                "Changed diagnostic evidence")


def reset_state():
    sim = sys.modules.get("sim")
    bridge = sys.modules.get("hbridge")
    return dict(closed=getattr(sim,"_count",0), busy=getattr(sim,"_busy",False),
                active_factory=getattr(bridge,"_ENV_FACTORY",None) is not None,
                task=type(sim._task).__name__ if sim and sim._task is not None else None,
                renderer=bool(sim and sim._renderer is not None), cwd=str(Path.cwd()))


def idle(state):
    return not state["busy"] and not state["active_factory"] and state["cwd"] == str(W)


def log(root,event,**data):
    entry = dict(run_id=RID, pid=os.getpid(), ts_ns=time.time_ns(), event=event, **data)
    with (root/"events.jsonl").open("ab") as f:
        f.write(sc.raw(entry))
        f.flush()
        os.fsync(f.fileno())
    print("WARM",event,data.get("key",""),data.get("branch",""),data.get("outcome",""),flush=True)


def run_parent(root, info, index, row, service_info):
    parent = root.with_name(root.name+f"_p{index:04d}")
    parent.mkdir(exist_ok=True)
    signature = info["warm_signature"]
    plan = info["plan_idx"]
    provenance = dict(info, eval_id=parent.name, parent_index=index, parent_key=row["key"],
                      warm_eval_id=root.name, candidates=1)
    sc.write(parent/"inputs.json",sc.raw(provenance))
    checkpoint = parent/"state.json"
    if not checkpoint.exists():
        sc.seal(checkpoint,dict(run_id=RID,signature=signature,key=row["key"],pending=None,attempts=[]))
    state = sc.unseal(checkpoint)
    require(state["signature"] == signature and state["key"] == row["key"], "Foreign parent checkpoint")
    results = {}
    mismatch = None

    def context(branch, folder):
        return dict(key=row["key"], branch=branch, reference=results[0]["record_dir"] if branch else None,
                    plan=plan, mismatch=str(folder/"first_mismatch.json"), seal=info["seal"])

    def finish(entry, outcome, **fields):
        e = dict(entry,outcome=outcome,end_ns=time.time_ns(),end_pid=os.getpid(),after=reset_state(),**fields)
        state["attempts"].append(e)
        state["pending"] = None
        sc.seal(checkpoint,state,replace=True)
        log(root,"reset_end",key=row["key"],signature=signature,**e)

    # Only the explicitly signed checkpoint determines the next job. A crash
    # after a native result was committed never causes a second normal rollout.
    attempt = 0
    while len(results) < len(STAGES):
        if 0 in results and results[0]["plans"] <= plan:
            break
        branch = STAGES[len(results)]
        eid = parent.name+f"_a{attempt:04d}_{branch}"
        folder = parent/f"attempt_{attempt:04d}_{branch}"
        file = folder/"job.json"
        reply = file.with_suffix(".result.json")
        marker = folder/"first_mismatch.json"
        record = dict(attempt=attempt,branch=branch,task=row["task"],setting=row["setting"],seed=row["seed"],
                      eval_id=eid,job=str(file))
        saved = attempt < len(state["attempts"])
        entry = state["attempts"][attempt] if saved else state["pending"]
        fresh = entry is None
        if fresh:
            require(not (W/"records"/eid).exists(), "Unexpected pre-existing rollout")
            require(idle(reset_state()), "Previous simulator or shard is still active")
            require(all(rp.digest(W/k) == h for k,h in info["warm_sources"].items()) and
                    rp.digest(info["manifest"]) == info["manifest_sha256"] and
                    rp.digest(FIXED) == info["seal"]["fixed_sha256"], "Warm inputs changed in process")
            job = dict(run_id=RID, row=dict(row,fork=context(branch,folder)), eid=eid,
                       diagnostic=str(folder/"prefix_check"), service=service_info, url=service_info["url"],
                       warm_signature=signature,pid=os.getpid())
            entry = dict(record,job_sha256=rp.sha(sc.raw(job)),start_ns=time.time_ns(),pid=os.getpid(),
                         before=reset_state())
            state["pending"] = dict(entry,reserved_job=job)
            sc.seal(checkpoint,state,replace=True)
        if not saved:
            job = state["pending"]["reserved_job"]
            entry = {k:v for k,v in state["pending"].items() if k != "reserved_job"}
            require(rp.sha(sc.raw(job)) == entry["job_sha256"], "Uncommitted job changed")
            folder.mkdir(exist_ok=True)
            sc.write(file,sc.raw(job))
        require(all(entry[k] == v for k,v in record.items()) and entry["job_sha256"] == rp.digest(file),
                "Changed warm attempt or branch order")
        job = rp.load(file)
        require(job["warm_signature"] == signature and job["eid"] == eid and job["run_id"] == RID and
                job["row"] == dict(row,fork=context(branch,folder)) and job["pid"] == entry["pid"] and
                job["diagnostic"] == str(folder/"prefix_check"), "Changed warm job")
        attempt += 1
        if saved and entry["outcome"] == "interrupted":
            continue
        if fresh:
            log(root,"reset_begin",key=row["key"],signature=signature,**entry)
            try:
                rp.child(file,entry["job_sha256"])
            except Exception:
                sc.write(folder/"exception.txt",traceback.format_exc().encode())
                if not marker.exists():
                    # Keep the explicit reservation. Only a subsequent --resume
                    # may retry it, after looking for a committed terminal.
                    log(root,"infrastructure",key=row["key"],signature=signature,**entry,
                        after=reset_state(),traceback=str(folder/"exception.txt"))
                    raise
            after = reset_state()
            require(idle(after) and after["closed"] == entry["before"]["closed"]+1,
                    "Missing simulator close, leaked factory or cwd")
        try:
            if marker.exists():
                raise rp.Divergence("Recorded replay mismatch")
            if branch == "diagnostic":
                result = rp.load(reply) if reply.exists() else None
            else:
                result = terminal(job)
                if reply.exists():
                    require(result == rp.load(reply),"Reply and native commit differ")
            if result is None:
                require(not fresh and not saved, "Missing committed result")
                finish(entry,"interrupted",reason="No complete result at explicit resume")
                continue
            audit(job,result)
            digest = rp.sha(sc.raw(result))
            if saved:
                require(entry["outcome"] == "complete" and entry["result_sha256"] == digest,
                        "Stored result changed")
            else:
                finish(entry,"complete",result_sha256=digest,recovered=not fresh,
                       record_dir=result.get("record_dir",job["diagnostic"]))
            results[branch] = result
        except rp.Divergence:
            mismatch = rp.load(marker)
            require(mismatch["key"] == row["key"] and mismatch["branch"] == branch and
                    mismatch["run_id"] == RID, "Foreign replay mismatch")
            if saved:
                require(entry["outcome"] == "diverged" and entry["mismatch_sha256"] == rp.digest(marker),
                        "Mismatch evidence changed")
            else:
                finish(entry,"diverged",mismatch_sha256=rp.digest(marker),mismatch=str(marker))
            break

    require(len(state["attempts"]) == attempt and state["pending"] is None, "Unexpected extra warm attempts")
    report = dict(provenance,checkpoint_sha256=rp.digest(checkpoint),attempts=attempt,short=[],
                  labels=0,independent_parents=0,discordant=0,labels_sha256=None)
    if mismatch:
        report.update(exact=False,first_mismatch=mismatch,discarded_pending=0)
    elif len(results) == 1:
        r = results[0]
        report.update(exact=None,short=[dict(key=row["key"],record_dir=r["record_dir"],steps=r["steps"])])
    else:
        evidence = results["diagnostic"]
        branches = {str(k):rp.branch_record(row,results[k],plan,k) for k in rp.BUDGETS}
        require(len({r["U"] for r in branches.values()}) == 1, "Selector proposal differs across budgets")
        label = dict(run_id=RID,split="train",parent_id=row["key"],key=row["key"],task=row["task"],
                     setting=row["setting"],seed=row["seed"],plan_idx=plan,replay_verified=True,
                     prefix_sha256=evidence["prefix_sha256"],diagnostic_dir=evidence["diagnostic_dir"],
                     reference=results[0]["record_dir"],U=branches["42"]["U"],
                     feature_path=str(Path(branches["42"]["plan_dir"])/"policy.pt"),branches=branches)
        sc.write(parent/"labels.jsonl",sc.raw(label))
        report.update(exact=True,labels=1,independent_parents=1,labels_sha256=rp.digest(parent/"labels.jsonl"),
                      discordant=int(len({r["success"] for r in branches.values()}) > 1))
    sc.write(parent/"summary.json",sc.raw(report))
    return report


def run(a, info, selection):
    require(re.fullmatch(re.escape(RID)+r"_replay_[a-zA-Z0-9_]+",a.eval_id) and len(a.eval_id) <= 130,
            "Use an explicit RUN_ID_replay_NAME eval ID")
    require(os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-") and
            "," not in os.environ["CUDA_VISIBLE_DEVICES"], "Use one admitted environment GPU UUID")
    server = service(a.ready,info["seal"])
    root = rp.path(W/"records"/a.eval_id)
    info.update(eval_id=a.eval_id,candidates=len(selection))
    info["warm_signature"] = rp.sha(sc.raw(info))
    if a.resume:
        require(rp.load(root/"inputs.json") == info, "Changed run, input, source or stage signature")
    else:
        root.mkdir()
        sc.write(root/"inputs.json",sc.raw(info))
    with sc.locked(root/"warm.lock"):
        log(root,"launch",signature=info["warm_signature"],argv=sys.argv,resume=a.resume,
            service=server,env_gpu=os.environ["CUDA_VISIBLE_DEVICES"])
        reports = []
        for i,row in selection:
            try:
                r = run_parent(root,info,i,row,server)
            except BaseException:
                log(root,"halt",signature=info["warm_signature"],key=row["key"],traceback=traceback.format_exc())
                raise
            reports.append(r)
            log(root,"parent",signature=info["warm_signature"],key=row["key"],eval_id=r["eval_id"],
                exact=r["exact"],labels=r["labels"],discordant=r["discordant"])
        # Consumers pass the individual IDs to bin/post.py. A short episode is
        # fully recorded but is never included as evidence of replayability.
        summary = dict(info,parents=[dict(eval_id=r["eval_id"],key=r["parent_key"],exact=r["exact"],
                         summary_sha256=rp.digest(W/"records"/r["eval_id"]/"summary.json")) for r in reports],
                       labels=sum(r["labels"] for r in reports),discordant=sum(r["discordant"] for r in reports),
                       diverged=sum(r["exact"] is False for r in reports),short=sum(bool(r["short"]) for r in reports),
                       post_eval_ids=[r["eval_id"] for r in reports if r["exact"] is not None])
        sc.write(root/"summary.json",sc.raw(summary))
        print("WARM_SUMMARY",rp.encode(summary).decode(),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role",choices=["check","run"])
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--fork-plan",type=int,default=1)
    p.add_argument("--parent-index",type=int,nargs="+")
    p.add_argument("--ready",type=Path)
    p.add_argument("--eval-id")
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    info, selected = inputs(a)
    if a.role == "check":
        if a.ready:
            service(a.ready,info["seal"])
        print("TRAINING_CHECK",rp.encode(info).decode())
    else:
        if not a.ready or not a.eval_id:
            p.error("run requires --ready and --eval-id")
        run(a,info,selected)


if __name__ == "__main__":
    main()
