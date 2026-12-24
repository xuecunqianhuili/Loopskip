"""Read-only census of LooSkip originals. Save a new snapshot with --capture.
Data: original 8/8 + 32/10, historical 05 and official E-Ka4 comparator.
No GPU queries, locks, job control or shared result updates.
"""
import argparse
import math
import statistics
import re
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
            if proc.stat().st_uid != os.getuid() or not (proc/"cwd").resolve().is_relative_to(ROOT) or (proc/"cwd").resolve().is_relative_to(ROOT/"Agent"):
                continue
            args = (proc/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if not any(a in ("loopskip.wam.train","loopskip.wam.eval_libero","loopskip.wam.stage2",
                             "scripts/wam_libero/iteration.py","outputs/wam_runs/finish_full.py",
                             "outputs/wam_runs/schedule.sh","scripts/wam_libero/iterate.sh","multiprocessing.spawn") or a.endswith(("04-throughput/worker.py","04-throughput/watch.py")) for a in args):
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


def records(path,h,baseline,task05=None):
    trials=5 if task05 else 50
    con=readonly(path)
    eval_id=con.execute("SELECT eval_id FROM run_metadata").fetchone()[0]
    assert path.stem=="recording-"+eval_id
    meta=json.loads(con.execute("SELECT metadata FROM eval_metadata").fetchone()[0])
    cfg=meta["config"]
    params=cfg["params"]
    suite,task=params["suite"],params["task_id"]
    assert path.parent.name==f"task{task:02}" and path.parent.parent.name==suite
    limit=700 if suite=="libero_10" else 400
    assert 0<=task<10 and suite in SUITES and cfg["episodes_per_task"]==trials and params["seed"]==42
    assert params["prefix"]==(8 if h==8 else 10) and cfg["max_steps"]==limit and cfg["mode"]=="sync"
    stats=Counter()
    result=[]
    for r in con.execute("SELECT * FROM episode_results ORDER BY episode_id"):
        i,status=r["episode_id"],r["status"]
        ctx=json.loads(r["context"])
        assert (ctx["suite"],ctx["task_id"],ctx["episode_idx"])==(suite,task,i) and 0<=i<trials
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
        extra={}
        if task05:
            v=task05["evaluator"]
            assert v["version"]==meta["harness_version"] and eval_id==v["eval_id"]
            assert task05["instruction"]==r["task_name"] and met["task_name"]==task05["task_name"]
            episode=task05["episodes"][i]
            assert episode["episode"]==i and episode["seed"]==42 and episode["steps"]==r["steps"]
            for name in ["initial_state_sha256","action_sha256","success","task_name"]:
                assert episode[name]==met[name]
            exported=path.parent/r["jsonl_path"]
            assert exported.is_relative_to(path.parent)
            assert [json.loads(line) for line in exported.read_text().splitlines()]==[dict(step=j,**v) for j,v in enumerate(seq)]
            trace=episode["trace"]
            assert [x["physical_step"] for x in trace]==list(range(0,r["steps"],10))
            for x in trace:
                step=x["physical_step"]
                assert x["gripper_cmd"]==seq[step]["action"][-1]
                assert x["contact_delta"]==(round(math.dist(seq[step-1]["state"][6:],seq[step-2]["state"][6:]),5) if step else 0.)
                assert x["inference_batch"]==1 and x["cuda_graph"]
                assert len(x["action_gears"])==2 and x["action_depths"]==[[4,6,9,12,18,24,30][gear] for gear in x["action_gears"]]
                assert x["total_action_blocks"]==sum(x["action_depths"])
                assert (x["video_depth"],x["video_mode"]) in ((12,"fast12"),(30,"full30"))
                assert x["video_depth"]==30 or max(x["action_gears"])<=3
            extra=dict(jsonl=str(exported.relative_to(ROOT)), plans=len(trace), full30=sum(x["video_depth"]==30 for x in trace),
                       action_calls=sum(x["total_action_blocks"] for x in trace), last5_gears=[x["action_gears"] for x in trace[-5:]],
                       last_state=seq[-1]["state"], final_cmd=seq[-1]["action"])
        g=[s["action"][-1] for s in seq]
        result.append(dict(suite=suite,task=task,initial_id=i,initial_state_sha256=met["initial_state_sha256"],
                           eval_id=eval_id,status=status,steps=r["steps"],action_sha256=a,
                           first_close=next((j for j,v in enumerate(g) if v>0),None),
                           grip_switches=sum(v!=w for v,w in zip(g,g[1:])),
                           z_at_40=seq[40]["state"][2] if len(seq)>40 else None,
                           joint_gap_at_56=seq[56]["state"][6]-seq[56]["state"][7] if len(seq)>56 else None,
                           reference="official_E_Ka4_32_10_N2",reference_eval_id=b["evaluator"]["eval_id"],
                           reference_success=ref["success"],reference_steps=ref["steps"],**extra))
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
    snapshot["original_episodes"]=rows
    return snapshot,baseline



def verify04(s):
    records={}
    historical=[d for d in s["datasets"]["h8_e8_joint2d_dual_balanced_n2"]["databases"] if d["eval_id"] in PRE]
    assert len(historical)==len(PRE)==2
    for d in historical:
        origin=ROOT/d["file"]
        archived=EXP/"04-throughput/runs"/("partial_"+origin.name)
        c1,c2=readonly(origin),readonly(archived)
        for table in ["episode_results","eval_metadata","eval_shards","step_rows"]:
            assert c1.execute("SELECT * FROM "+table+" ORDER BY rowid").fetchall()==c2.execute("SELECT * FROM "+table+" ORDER BY rowid").fetchall()
        records[str(archived.relative_to(ROOT))]=dict(backup_of=d["file"],status=d["status"],step_rows=d["step_rows"])
        c1.close()
        c2.close()
    for p in sorted((EXP/"04-throughput/runs/smoke_db").rglob("*.sqlite")):
        c=readonly(p)
        params=json.loads(c.execute("select metadata from eval_metadata").fetchone()[0])["config"]["params"]
        rows=c.execute("select episode_id,status,metrics,steps from episode_results order by episode_id").fetchall()
        baseline=json.loads((RESULT/f'baselines/loopedwam_e_ka4_n2/{params["suite"]}/task{params["task_id"]}.json').read_text())
        assert all(r["steps"]==17 and json.loads(r["metrics"])["initial_state_sha256"]==baseline["episodes"][r["episode_id"]]["initial_state_sha256"] for r in rows)
        records[str(p.relative_to(ROOT))]=dict(limit=params["max_steps"],steps=[r["steps"] for r in rows],
                                             status=dict(Counter(r["status"] for r in rows)))
        c.close()
    return records


def verify_reference(baseline):
    """Independently cross-check the completed official JSON against its native SQLite."""
    refs={}
    for (suite,task),ref in baseline.items():
        cfg=ref["run_config"]
        assert cfg["official"] and cfg["action_loops"]==4 and cfg["steps"]==2 and not cfg["rolling_noise"]
        key=ref["evaluator"]["eval_id"]
        p=ROOT/ref["evaluator"]["recording"]/("recording-"+key+".sqlite")
        db=readonly(p)
        assert db.execute("select eval_id from run_metadata").fetchone()[0]==key
        assert db.execute("select complete from eval_shards").fetchone()[0]==1
        cfg=json.loads(db.execute("select metadata from eval_metadata").fetchone()[0])["config"]
        par=cfg["params"]
        assert (par["suite"],par["task_id"],par["prefix"],par["seed"])==(suite,task,10,42)
        rows=db.execute("select episode_id,status,metrics,steps from episode_results order by episode_id").fetchall()
        assert len(rows)==len(ref["episodes"])==50
        for i,(r,e) in enumerate(zip(rows,ref["episodes"])):
            assert r["episode_id"]==e["episode"]==i and r["steps"]==e["steps"]
            assert r["status"]==("success" if e["success"] else "fail")
            m=json.loads(r["metrics"])
            assert m["initial_state_sha256"]==e["initial_state_sha256"] and m["action_sha256"]==e["action_sha256"]
        refs[key]=dict(suite=suite,task=task,success=sum(r["status"]=="success" for r in rows),valid=len(rows))
        db.close()
    return refs


def discordant_steps(s):
    """Describe a failure by comparing native commands on the common observation length."""
    details=[]
    for row in s["05"]["episodes"]:
        if row["pair"]=="SS":
            continue
        db=RUN/"harness/loopedwam_e_ka4_n2"/row["suite"]/f'task{row["task"]:02}'/("recording-"+row["reference_eval_id"]+".sqlite")
        c=readonly(db)
        ref=[json.loads(v) for v, in c.execute("select fields from step_rows join episode_results using(sid,eid) where episode_id=? order by step_id",(row["initial_id"],))]
        c.close()
        joint=[json.loads(line) for line in (ROOT/row["jsonl"]).read_text().splitlines()]
        assert len(joint)==row["steps"] and len(ref)==row["reference_steps"]
        common=min(len(ref),len(joint))
        def summarize(seq):
            grip=[x["action"][-1] for x in seq]
            changes=[i for i in range(1,len(grip)) if grip[i]!=grip[i-1]]
            return dict(first_close=next((i for i,v in enumerate(grip) if v>0),None),switches=changes,
                        switches_in_common_duration=sum(i<common for i in changes))
        details.append(dict(suite=row["suite"],task=row["task"],initial_id=row["initial_id"],pair=row["pair"],joint=summarize(joint),
                           official=summarize(ref),common_steps=common,
                           step0_command_max_delta=max(abs(a-b) for a,b in zip(joint[0]["action"],ref[0]["action"]))))
    return details


def live_system():
    """Snapshot /proc at read time, without probing GPU drivers or acquiring any locks."""
    locks=Path("/proc/locks").read_text().splitlines()
    details={}
    for marker in [FIVE/"runs/controller.lock",FIVE/"runs/full.queue.paused",
                   EXP/"04-throughput/stop",RUN/"gear_review/matched.lock",
                   *sorted((FIVE/"runs").glob("*.exit"))]:
        if not marker.exists():
            details[str(marker.relative_to(ROOT))]=None
            continue
        stat=marker.stat()
        sig=(os.major(stat.st_dev),os.minor(stat.st_dev),stat.st_ino)
        held=[]
        for line in locks:
            match=re.search(r"\b([0-9a-f]+):([0-9a-f]+):(\d+)\b",line)
            if match and (int(match[1],16),int(match[2],16),int(match[3]))==sig:
                held.append(line)
        details[str(marker.relative_to(ROOT))]=dict(inode=sig,kernel_locks=held,modified=utc(stat.st_mtime),
                                                   contents=marker.read_text()[:180])
    hardware=[]
    for p in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        hardware.extend(ln.strip() for ln in p.read_text().splitlines() if ln.startswith(("Model:","Device Minor:")))
    return dict(markers=details, prior_gpu_assignment_only="04 training 0-3, 05 eval 4,5",
                hardware=hardware, affinity=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),
                visible={k:os.getenv(k) for k in ["CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","SLURM_JOB_GPUS","SLURM_STEP_GPUS"]},
                latest_matches_resume4340=os.path.samefile(FIVE/"checkpoints/resume_4340.pt",ROOT/"outputs/wam_libero/stage1_skip7/latest.pt"))


def verify05(baseline):
    tasks=FIVE/"outputs/joint_n2"
    harness=FIVE/"runs/harness/joint_n2"
    episode_rows=[]
    databases=[]
    ids=set()
    timing=[]
    video=[]
    gears=[]
    run=None
    for suite in SUITES:
        for task in range(10):
            p=tasks/suite/f"task{task:02d}.json"
            t=json.loads(p.read_text())
            v=t["evaluator"]
            if run is None:
                run=t["run_config"]
            assert run==t["run_config"]
            assert (t["suite"],t["task_id"],t["seed"],t["trials"],t["action_horizon"],t["executed_actions"])==(suite,task,42,5,32,10)
            assert v["mode"]=="sync" and v["envs_per_gpu"]==4 and v["max_batch_size"]==1 and v["timing"]=="single_graph"
            assert v["eval_id"] not in ids
            ids.add(v["eval_id"])
            path=harness/suite/f"task{task:02d}"/("recording-"+v["eval_id"]+".sqlite")
            assert path.parent==Path(v["recording"])
            db,eps=records(path,32,baseline,t)
            assert db["shard_complete"]==[1] and db["step_rows"]==sum(e["steps"] for e in eps)
            assert len(eps)==len(t["episodes"])==5 and [e["initial_id"] for e in eps]==list(range(5))
            assert t["successes"]==sum(e["status"]=="success" for e in eps)
            db.update(task_json=str(p.relative_to(ROOT)),task_json_sha256=fileinfo(p)["sha256"])
            databases.append(db)
            for e in eps:
                e["pair"]=("S" if e["status"]=="success" else "F")+("S" if e["reference_success"] else "F")
                for entry in t["episodes"][e["initial_id"]]["trace"]:
                    video.append(entry["video_depth"])
                    timing.append(entry["total_ms"])
                    gears.extend(entry["action_gears"])
            episode_rows.extend(eps)
    assert len(ids)==len(list(harness.rglob("*.sqlite")))==len(list(tasks.glob("libero_*/task*.json")))==40
    assert len(episode_rows)==len(list(harness.rglob("*.jsonl")))==200
    assert run["mode"]=="router" and run["video_mode"]=="auto" and run["steps"]==2 and not run["rolling_noise"]
    assert run["epsilon"]==[.08,.16] and run["video_threshold"]==.12
    assert Path(run["checkpoint"][0])==FIVE/"checkpoints/ema_4340.pt" and Path(run["router"][0])==FIVE/"outputs/router/joint.pt"
    for tag in ("checkpoint","router","dataset_stats","vae"):
        fn,n,mtime=run[tag]
        stat=Path(fn).stat()
        assert (n,mtime)==(stat.st_size,stat.st_mtime_ns)
    sums=json.loads((tasks/"summary.json").read_text())["overall"]
    assert sums["successes"]==sum(e["status"]=="success" for e in episode_rows)
    assert sums["gear_histogram"]==[gears.count(i) for i in range(7)]
    assert set(re.findall(r'\beval_id=(\w+)',(FIVE/"runs/evaluation.log").read_text()))==ids
    for p in ["controller.log","export.log","evaluation.log","paired.log"]:
        assert "Traceback (most recent call last)" not in (FIVE/"runs"/p).read_text()
    return dict(episodes=episode_rows,databases=databases,run=run,
                totals={s:dict(Counter(e["pair"] for e in episode_rows if s=="all" or e["suite"]==s)) for s in SUITES+["all"]},
                steps=sum(e["steps"] for e in episode_rows),action_calls=sum(e["action_calls"] for e in episode_rows),
                framework_errors=sum(d["status"].get("error",0) for d in databases),plans=len(timing),
                batch=1,video_histogram=dict(Counter(video)),gear_histogram=dict(Counter(gears)),
                depth_per_denoise=sum(e["action_calls"] for e in episode_rows)/len(gears),
                time_per_plan_ms=statistics.mean(timing),time_per_task_mean_ms=sums["observed_rollout_chunk_ms"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--capture",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to preserve all integrity checks")
    s,baseline=inspect()
    s["system"]=live_system()
    s["beijing"]=datetime.datetime.fromisoformat(s["utc"]).astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    for p in [FIVE/"runs"/f for f in ("controller.log","evaluation.log","export.log","joint.log","paired.log")]:
        s["logs"][str(p.relative_to(ROOT))]=dict(fileinfo(p),first=p.read_text().splitlines()[0],last=p.read_text().splitlines()[-1])
    s["05"]=verify05(baseline)
    s["04"]=verify04(s)
    s["official_E_Ka4"]=verify_reference(baseline)
    s["discordant_steps"]=discordant_steps(s)
    for p in [FIVE/"source/wam"/f for f in ("harness.py","eval_libero.py","model.py","policy.py","batched.py")]:
        s["sources"][str(p.relative_to(ROOT))]=dict(fileinfo(p),current_equal=p.read_bytes()==(ROOT/"loopskip/wam"/p.name).read_bytes())
    if args.capture:
        out=BASE/"raw"/("original_"+s["beijing"].replace(":","")+".json")
        with out.open("x") as f:
            json.dump(s,f,indent=2)
        print(out)
    print(s["beijing"],{h:d["tail"]["update"] for h,d in s["training"].items()},"original episodes",len(s["original_episodes"]))
    print("05", {k:v for k,v in s["05"].items() if k not in ("episodes","databases","run")})
    print("original processes",s["processes"])
