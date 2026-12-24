"""Read-only census of LooSkip originals. Save a new snapshot with --capture.
Default is stdout, --pairs writes an exclusive *new* CSV. No simulation or refresh.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
from collections import Counter, defaultdict

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
RUN = ROOT / "outputs/wam_runs"
RESULT = ROOT / "results/libero"
EXP = ROOT / "experiments/2026-12-15"
FIVE = EXP / "05-ten-hour"
PRE = {f.stem.split("-")[-1] for f in (EXP / "04-throughput/runs").glob("partial_recording-*.sqlite")}
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
MODES = {"Joint": "joint2d_dual_balanced_n2", "G6": "static_g6_n2", "G4": "static_g4_n2",
         "G1": "static_g1_n2", "fast": "joint2d_dual_fast_n2"}


def utc(t=None):
    z = datetime.timezone.utc
    return (datetime.datetime.fromtimestamp(t,z) if t else datetime.datetime.now(z)).isoformat(timespec="seconds")


def fileinfo(p):
    return dict(bytes=p.stat().st_size,mtime=utc(p.stat().st_mtime),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def processes():
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid() or (proc/"cwd").resolve() != ROOT:
                continue
            args = (proc/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if not any(a in ("loopskip.wam.train","loopskip.wam.eval_libero","nvidia-smi",
                             "scripts/wam_libero/iteration.py","outputs/wam_runs/finish_full.py",
                             "outputs/wam_runs/schedule.sh") for a in args):
                continue
            gpu = [s.decode() for s in (proc/"environ").read_bytes().split(b"\0") if s.startswith(b"CUDA_VISIBLE_DEVICES=")]
            yield dict(pid=int(proc.name),command=" ".join(args).strip(),status=(proc/"stat").read_text().split()[2],
                       wchan=(proc/"wchan").read_text().strip(),gpu=gpu)
        except (OSError, IndexError):
            continue


def metrics(h):
    p = ROOT / "outputs/wam_libero" / (("h8_e8_" if h == 8 else "")+"stage1_skip7")
    f = p/"metrics.jsonl"
    logs = f.read_bytes().splitlines()
    rows = [json.loads(line) for line in logs]
    return dict(metrics=fileinfo(f), entries=len(rows), tail=rows[-1],
                increments_ok=all(x["update"]==i+1 for i,x in enumerate(rows)),
                weights={x.name:[utc(x.stat().st_mtime),x.stat().st_size] for x in p.glob("*.pt")})


def readonly(path):
    # immutable=1 avoids creating -shm or locking the training/eval processes.
    # Do not inspect a live WAL without its shared state.
    for ext in ("-wal","-journal"):
        companion = Path(str(path)+ext)
        if companion.exists() and companion.stat().st_size:
            raise RuntimeError(f"live SQLite journal, defer until checkpointed: {companion}")
    con = sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)
    con.row_factory=sqlite3.Row
    return con


def records(path,h,baseline):
    con=readonly(path)
    eval_id=con.execute("SELECT eval_id FROM run_metadata").fetchone()[0]
    assert path.stem=="recording-"+eval_id
    meta=json.loads(con.execute("SELECT metadata FROM eval_metadata").fetchone()[0])
    cfg=meta["config"]
    params=cfg["params"]
    suite,task=params["suite"],params["task_id"]
    assert path.parent.name==f"task{task:02}" and path.parent.parent.name==suite
    limit=700 if suite=="libero_10" else 400
    assert 0<=task<10 and suite in SUITES and cfg["episodes_per_task"]==50 and params["seed"]==42
    assert params["prefix"]==(8 if h==8 else 10) and cfg["max_steps"]==limit and cfg["mode"]=="sync"
    stats=Counter()
    result=[]
    for r in con.execute("SELECT * FROM episode_results ORDER BY episode_id"):
        i,status=r["episode_id"],r["status"]
        ctx=json.loads(r["context"])
        assert (ctx["suite"],ctx["task_id"],ctx["episode_idx"])==(suite,task,i) and 0<=i<50
        stats[status]+=1
        if status=="error":
            continue
        assert status in ("success","fail") and not r["failure_reason"]
        met=json.loads(r["metrics"])
        assert met["success"]==(status=="success")
        assert 0<r["steps"]<=limit and (status=="success" or r["steps"]==limit)
        steps=con.execute("SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id",
                          (r["sid"],r["eid"])).fetchall()
        assert [s["step_id"] for s in steps]==list(range(r["steps"]))
        seq=[json.loads(s["fields"]) for s in steps]
        assert not any(x["done"] for x in seq[:-1]) and seq[-1]["done"]==met["success"]
        a=hashlib.sha256(b"".join(struct.pack("<7f",*x["action"]) for x in seq)).hexdigest()
        assert a==met["action_sha256"]
        k=(suite,task)
        if k not in baseline:
            p=RESULT/f"baselines/loopedwam_e_ka4_n2/{suite}/task{task}.json"
            b=json.loads(p.read_text())
            assert (b["suite"],b["task"],b["seed"],b["trials"])==(suite,task,42,50)
            baseline[k]=b
        b=baseline[k]
        ref=b["episodes"][i]
        assert ref["episode"]==i and ref["initial_state_sha256"]==met["initial_state_sha256"]
        g=[s["action"][-1] for s in seq]
        result.append(dict(suite=suite,task=task,initial_id=i,initial_state_sha256=met["initial_state_sha256"],
                           eval_id=eval_id,status=status,steps=r["steps"],action_sha256=a,
                           first_close=next((j for j,v in enumerate(g) if v>0),None),
                           grip_switches=sum(v!=w for v,w in zip(g,g[1:])),
                           z_at_40=seq[40]["state"][2] if len(seq)>40 else None,
                           joint_gap_at_56=seq[56]["state"][6]-seq[56]["state"][7] if len(seq)>56 else None,
                           reference="official_E_Ka4_32_10_N2",reference_eval_id=b["evaluator"]["eval_id"],
                           reference_success=ref["success"],reference_steps=ref["steps"]))
    db=dict(file=str(path.relative_to(ROOT)),eval_id=eval_id,harness=meta["harness_version"],
            shard_complete=[s[0] for s in con.execute("SELECT complete FROM eval_shards")],
            status=dict(stats),step_rows=con.execute("SELECT count(*) FROM step_rows").fetchone()[0],
            work_items=con.execute("SELECT count(*) FROM work_queue").fetchone()[0])
    con.close()
    return db,result


def official_long():
    """Prioritize diagnostics only. This is a distinct 32/10 official comparator."""
    by_task={}
    for task in range(10):
        a,b=[json.loads((RESULT/f"baselines/loopedwam_e_ka{k}_n2/libero_10/task{task}.json").read_text()) for k in (1,4)]
        assert all((d["seed"],d["task"],d["suite"],len(d["episodes"]))==(42,task,"libero_10",50) for d in (a,b))
        c=Counter()
        for i,(x,y) in enumerate(zip(a["episodes"],b["episodes"])):
            assert x["episode"]==y["episode"]==i and x["initial_state_sha256"]==y["initial_state_sha256"]
            c["".join("S" if ep["success"] else "F" for ep in (x,y))]+=1
        by_task[task]=dict(instruction=a["instruction"],**c)
    return by_task


def inspect():
    snapshot=dict(utc=utc(), processes=list(processes()), training={h:metrics(h) for h in (8,32)},
                  plans={},sources={},datasets={},table={},logs={})
    for p in sorted((RUN/"plans").glob("*.jsonl")):
        snapshot["plans"][p.name] = [json.loads(s) for s in p.read_text().splitlines() if s]
    for name in ["paired8.log","train32.log","train8.log","rollout.stage","full.stage","train.stage"]:
        p=RUN/name
        snapshot["logs"][name] = dict(fileinfo(p),tail=p.read_text().splitlines()[-3:])
    snapshot["official_long_Ka1_Ka4"]=official_long()
    snapshot["controller"]=json.loads((FIVE/"status.json").read_text())
    snapshot["controller_plan"]=json.loads((FIVE/"config/iteration.json").read_text())
    snapshot["pause"]=(FIVE/"runs/pause.log").read_text().splitlines()
    snapshot["master_tags"]=[r["experiment_tag"] for r in csv.DictReader((RESULT/"paired_stats_and_plots/master_table.csv").open())]
    for p in [RUN/"plans/eval.yI402Ou9.jsonl",FIVE/"runs/pause.log",ROOT/"loopskip/wam/harness.py",
              RESULT/"training_logs/stage1_wam_skip.yaml",RUN/"schedule.sh",ROOT/"scripts/wam_libero/iteration.py"]:
        snapshot["sources"][str(p.relative_to(ROOT))]=fileinfo(p)
    rows=[]
    baseline={}
    for h in (8,32):
        for label,suffix in MODES.items():
            tag=("h8_e8_" if h==8 else "")+suffix
            dst=RESULT/("static_gears" if label.startswith("G") else "dynamic_routing")/tag
            files=sorted(dst.glob("libero_*/task*.json"))
            tasks={}
            for f in files:
                d=json.loads(f.read_text())
                assert d["seed"]==42 and d["trials"]==len(d["episodes"])==50
                assert d["action_horizon"]==h and d["executed_actions"]==(8 if h==8 else 10)
                assert [r["episode"] for r in d["episodes"]]==list(range(50))
                tasks[d["evaluator"]["eval_id"]]=d
            dbs=[]
            counts=defaultdict(Counter)
            keys=set()
            for p in sorted((RUN/"harness"/tag).glob("libero_*/task*/recording-*.sqlite")):
                db,eps=records(p,h,baseline)
                dbs.append(db)
                scope="before_04_cutover" if db["eval_id"] in PRE else "current"
                suite=p.parent.parent.name
                counts[scope,suite]["error"]+=db["status"].get("error",0)
                if db["eval_id"] in tasks:
                    d=tasks.pop(db["eval_id"])
                    assert len(eps)==50 and sum(e["status"]=="success" for e in eps)==d["successes"]
                    for e,t in zip(eps,d["episodes"]):
                        assert (e["initial_state_sha256"],e["status"]=="success",e["steps"])==(t["initial_state_sha256"],t["success"],t["steps"])
                for r in eps:
                    k=scope,suite,r["task"],r["initial_id"]
                    if k in keys:
                        raise RuntimeError(f"duplicate valid commits: {tag} {k}")
                    keys.add(k)
                    counts[scope,suite][r["status"]]+=1
                    rows.append(dict(scope=scope,tag=tag,**r))
            assert not tasks, "unmatched task JSON"
            snapshot["datasets"][tag]=dict(databases=dbs,task_json=len(files))
            for scope in (["current","before_04_cutover"] if h==8 and label=="Joint" else ["current"]):
                record={}
                for suite in SUITES:
                    c=counts[scope,suite]
                    record[suite]=[c["success"],c["fail"],c["error"],500-c["success"]-c["fail"]]
                snapshot["table"][tag+"_"+scope]=record
    return snapshot,rows


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--capture",action="store_true")
    ap.add_argument("--pairs",type=Path)
    args=ap.parse_args()
    s,rows=inspect()
    if args.capture:
        out=BASE/"raw"/("original_"+s["utc"].replace(":","")+".json")
        with out.open("x") as f:
            json.dump(s,f,indent=2)
        print(out)
    if args.pairs and rows:
        with args.pairs.open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(s["utc"],{h:d["tail"]["update"] for h,d in s["training"].items()},len(rows))
    print(s["table"])
