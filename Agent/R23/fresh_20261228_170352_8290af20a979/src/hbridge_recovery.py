"""Explicit R23 cohort resume. Never searches for a run, process, job, or database.

Caller holds the group's lock. Every supervisor and shard must be stopped.
Only RecordingStore.finish/release may change rows. A previous terminal can
be reconciled into the queue, never released for another trial.
"""
from __future__ import annotations

from contextlib import ExitStack, closing
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import UUID, uuid4

from vla_eval.recording import RecordingStore, db_path_for_eval
from hbridge import WORK, RID, BENCH


def require(ok,msg):
    if not ok:
        raise RuntimeError("R23 recovery blocked: "+str(msg))


def local(path):
    p=WORK/Path(path)
    require(p.is_absolute() and p.resolve()==p and WORK in p.parents, f"unsafe path {p}")
    return p


def digest(p):
    h=hashlib.sha256()
    with local(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(local(p).read_text())


def lines(p):
    with local(p).open() as f:
        for row in f:
            yield json.loads(row)


def hold(stack,p):
    f=stack.enter_context(local(p).open("a"))
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def append(path,payload):
    with local(path).open("a") as f:
        f.write(json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def require_stopped(stack,label,spec,out):
    tags={f"{label}_{role}_{i}" for role,total in (("serve",spec["replicas"]),("run",spec["n"])) for i in range(total)}
    for tag in sorted(tags):
        hold(stack,WORK/"runtime"/(tag+".lock"))
    if out.is_dir():
        for i in range(spec["n"]):
            hold(stack,out/f"shard_{i}.lock")
    journal=WORK/"logs/stages.jsonl"
    latest={}
    if journal.exists():
        with local(journal).open() as f:
            fcntl.flock(f,fcntl.LOCK_SH)
            for line in f:
                row=json.loads(line)
                require(row["run_id"]==RID,"foreign process record")
                if row["tag"] in tags:
                    latest[row["id"]]=row
    for row in latest.values():
        if "exit_code" in row:
            continue
        pid=int(row["pid"])
        require(pid>0,"invalid PID")
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            continue
        raise RuntimeError(f"R23 cohort worker {pid} still exists, cannot reconcile its queue")


def reconcile(conn,spec,rows,out):
    conn.row_factory=sqlite3.Row
    eid=spec["eval_id"]
    benchmark=eid+"-"+BENCH
    root=conn.execute("SELECT eval_id FROM run_metadata").fetchall()
    queue=[dict(v) for v in conn.execute("SELECT * FROM work_queue ORDER BY item")]
    attempts=[dict(v) for v in conn.execute("SELECT * FROM episode_results ORDER BY rowid")]
    if not root and not attempts and not queue:
        return dict(action="uninitialized")
    require(len(root)==1 and root[0][0]==eid,"database eval ID mismatch")
    if not attempts and not queue:
        return dict(action="no_queue")
    require([q["item"] for q in queue]==list(range(len(rows))),"queue length or order changed")
    require(all(q["eval_id"]==benchmark and q["task_idx"]==q["item"] and
                (q["shard_id"] is None or 0<=q["shard_id"]<spec["n"]) for q in queue),"bad queue entry")
    require(all(x["num_shards"]==spec["n"] and x["eval_id"]==benchmark
                for x in conn.execute("SELECT * FROM eval_shards")),"shard count or eval ID mismatch")
    by_item=defaultdict(list)
    failed=[]
    for ep in attempts:
        ctx=json.loads(ep["context"])
        item=ctx["task_idx"]
        require(ep["eval_id"]==benchmark and 0<=item<len(rows),"unexpected recorder identity")
        require(rows[item]["key"]==ep["task_name"]==ctx["key"],"unexpected scene")
        require(ctx["policy"]==spec["policy"] and ctx["run_id"]==RID and ctx["eval_id"]==eid,"foreign episode")
        require(ep["status"] in ("error","success","fail"),"unexpected status")
        folder=local(out/"episodes"/str(UUID(ep["eid"])))
        terminal_file=folder/"result.json"
        events=folder/"sim_events.jsonl"
        terminal=[]
        if events.exists():
            terminal=[e for e in lines(events) if e["event"]=="native_terminal"]
        if ep["status"]=="error":
            # An exception after a real terminal is special: never rerun it.
            require(not terminal_file.exists() and not terminal,
                    f"{ep['eid']} reached a native terminal but its recorder failed")
            require(ep["failure_reason"],"error without cause")
            failed.append({k:ep[k] for k in ("sid","eid","task_name","failure_reason")})
        else:
            require(len(terminal)==1 and not ep["failure_reason"],"incomplete terminal evidence")
            r=read(terminal_file)
            require(r==json.loads(ep["metrics"]),"recorded and on-disk metrics differ")
            require(all(r[k]==rows[item][k] for k in ("run_id","key","task","setting","seed","instruction","step_limit")),
                    "manifest mismatch for valid episode")
            require(all(r[k]==terminal[0][k] for k in ("steps","plans","success","termination")),"native terminal mismatch")
            require(r["shard_id"]==ctx["shard_id"]==queue[item]["shard_id"] and
                    r["eid"]==ep["eid"] and r["sid"]==ep["sid"],"terminal shard or episode mismatch")
            require(ep["steps"]==r["plans"]==(r["steps"]+23)//24>0 and 0<r["steps"]<=r["step_limit"],
                    "terminal counters invalid")
            require(bool(r["success"])==(ep["status"]=="success") and (r["success"] or r["steps"]==r["step_limit"]),
                    "not an accepted terminal")
            count=conn.execute("SELECT count(*) FROM step_rows WHERE sid=? AND eid=?",(ep["sid"],ep["eid"])).fetchone()[0]
            require(count==r["steps"],"missing recorded controls")
        by_item[item].append(ep)
    finish=[]
    release=[]
    automatic=[]
    protected=[]
    for q in queue:
        item=q["item"]
        key=rows[item]["key"]
        records=by_item[item]
        valid=[e for e in records if e["status"] in ("success","fail")]
        require(len(valid)<=1,"multiple native terminals for one key")
        if valid:
            protected.append(key)
            if not q["done"]:
                finish.append([item,key])
        elif q["done"]:
            require(records and all(e["status"]=="error" for e in records),"unexplained queue completion")
            release.append([item,key])
        elif q["shard_id"] is not None:
            # The upstream queue prioritizes the same shard's unfinished claim.
            automatic.append([item,key,q["shard_id"]])
    return dict(action="reconcile",recording_id=benchmark,completed=len(protected),
                protected_sha256=hashlib.sha256(json.dumps(protected).encode()).hexdigest(),
                errors=failed,finish=finish,release=release,reclaim_by_owner=automatic)


def recover(spec,lock,dry_run=False):
    """Only for an explicit signed bin/group.py resume, before launching workers."""
    require(Path.cwd()==WORK and Path(__file__).resolve()==WORK/"src/hbridge_recovery.py","wrong WORK")
    eid=spec["eval_id"]
    label=eid.removeprefix(RID+"_")
    require(spec["run_id"]==RID and eid==RID+"_"+label and re.fullmatch(r"[A-Za-z0-9_-]+",label),
            "foreign eval")
    root=local(WORK/"runtime"/label)
    require(local(lock.name)==root/"lock" and os.path.samestat(os.fstat(lock.fileno()),(root/"lock").stat()),
            "wrong group lock")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(read(root/"spec.json")==spec and not (root/"complete.json").exists(),"unknown or completed group")
    sig=spec["signature"]
    require("plans/protocol.json" in sig and spec["manifest"] in sig and str(WORK/"src/cohort.py") in sig,
            "missing stage signatures")
    require(all(digest(k)==v for k,v in sig.items()),"input, code or protocol changed")
    manifest=read(spec["manifest"])
    rows=manifest["rows"]
    require(manifest["run_id"]==RID and len(rows)==spec["count"]==len({x["key"] for x in rows})
            and all(x["run_id"]==RID for x in rows),"input manifest mismatch")
    out=local(WORK/"records"/eid)
    db=local(db_path_for_eval(out,eid))
    summary=dict(run_id=RID,eval_id=eid,time_ns=time.time_ns(),pid=os.getpid(),attempt=str(uuid4()),
                 spec_sha256=digest(root/"spec.json"),source_sha256=digest(__file__),database=str(db))
    with ExitStack() as stack:
        require_stopped(stack,label,spec,out)
        if not db.exists():
            plan=dict(action="no_database")
        else:
            archived=read(out/"manifest.json")
            require(archived["run_id"]==RID and archived["eval_id"]==eid and archived["policy"]==spec["policy"]
                    and archived["num_shards"]==spec["n"] and archived["rows"]==rows,"harness manifest changed")
            require(all(digest(k)==v for k,v in archived["sources"].items()),"harness source changed")
            summary["harness_manifest_sha256"]=digest(out/"manifest.json")
            # A killed SQLite writer can leave a hot journal. Only the signed
            # quiescent resume may let SQLite perform its own atomic rollback.
            journal=local(str(db)+"-journal")
            if journal.exists() and not dry_run:
                summary["before_rollback_sha256"]=digest(db)
                summary["journal_sha256"]=digest(journal)
                append(root/"recovery.jsonl",dict(summary,phase="sqlite_open_after_interruption"))
                with closing(sqlite3.connect(db.as_uri()+"?mode=rw",uri=True,timeout=15)) as conn:
                    require(conn.execute("PRAGMA quick_check").fetchall()==[("ok",)],"SQLite integrity check failed")
            summary["before_sha256"]=digest(db)
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True,timeout=15)) as conn:
                conn.execute("BEGIN")
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='run_metadata'").fetchone():
                    plan=reconcile(conn,spec,rows,out)
                else:
                    require(not conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone(),"unknown database")
                    plan=dict(action="empty_database")
        summary.update(plan)
        if dry_run:
            return dict(summary,phase="dry_run")
        journal=root/"recovery.jsonl"
        append(journal,dict(summary,phase="planned"))
        if plan.get("release") or plan.get("finish"):
            require(digest(db)==summary["before_sha256"],"database changed while quiescent")
            store=RecordingStore(db)
            try:
                with store.transaction():
                    require(reconcile(store._conn,spec,rows,out)==plan,"queue state changed")
                    for item,_ in plan["finish"]:
                        store.finish(plan["recording_id"],item)
                    if plan["release"]:
                        store.release([(plan["recording_id"],item) for item,_ in plan["release"]])
                    after=reconcile(store._conn,spec,rows,out)
                    require(not after["finish"] and not after["release"] and after["errors"]==plan["errors"]
                            and after["protected_sha256"]==plan["protected_sha256"],"recovery postcondition")
            finally:
                store.close()
        summary.update(phase="committed",after_sha256=digest(db) if db.exists() else None)
        append(journal,summary)
        return summary
