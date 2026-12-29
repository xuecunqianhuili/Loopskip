"""R23 Dev200 paired audit. Explicit inputs only, CPU; never starts an episode.

The partial mode only counts committed terminal rows. Outcome summaries are
written in a single pass after both policies pass all 200 paired audits.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from functools import lru_cache
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import sqlite3
import sys

import numpy as np
import torch

from recheck import W, RID, NOISE, LIMITS, local, read, rows, sha, same
from recheck_recovered import verify_episode
from recording_exception import EID,PROOF

KINDS=("Fixed42","Adaptive")
SETTINGS=("clean","randomized")
BUDGETS=(39,42,45)
FROZEN=W/"router/frozen"
PROTOCOL=W/"plans/protocol.json"
SETS={"".join(map(str,u)) for u in itertools.combinations(range(1,7),3)}
PHYSICAL=[0,1,2,*list(range(3,9))*4,9,10,11]


def raw(d):
    return (json.dumps(d,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()


def digest(p):
    return sha(local(p).read_bytes())


def write(path, content):
    path=local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.pending")
    tmp.write_text(content)
    os.replace(tmp,path)


def unseal(path):
    x=read(path)
    assert x["payload"]["run_id"]==RID and x["sha256"]==sha(raw(x["payload"])),path
    return x["payload"]


def dev_manifest(path,full):
    path=local(path)
    assert path.name=="manifest.json" and path.parent.parent==W/"scenes"
    assert local(path.with_suffix(".sha256")).read_text()==f"{digest(path)}  {path}\n"
    m=read(path)
    assert m["run_id"]==RID and m["split"]=="dev" and m["work"]==str(W)
    assert m["stream_plan"]==str(path.parent/"plan.json")
    plan=unseal(m["stream_plan"])
    assert plan["split"]=="dev" and plan["root"]==str(path.parent)
    assert plan["per_cell"]==2 and len(plan["cells"])==100
    assert sha(raw(plan))==m["plan_signature"]
    noise=plan["noise"]
    assert sha(NOISE)==noise["sha256"]==digest(noise["path"])
    assert noise["shape"]==[1,32,14] and noise["per_query_cpu_seed"]==42 and noise["dtype"]=="fp32"
    stream=read(PROTOCOL)["streams"]
    data=m["rows"]
    assert len(data)==m["counts"]["accepted"]==200==len({x["key"] for x in data})==len({x["seed"] for x in data})
    assert sha(raw(data))==m["rows_sha256"]
    assert Counter((x["task"],x["setting"]) for x in data)==Counter({(t,s):2 for t in LIMITS for s in SETTINGS})
    for i,row in enumerate(data):
        assert row["run_id"]==RID and row["split"]=="dev" and row["cell_index"]==i//2
        assert row["task"]==stream["task_order"][i//4] and row["setting"]==stream["setting_order"][i//2%2]
        assert row["episode_index"]==i%2 and row["step_limit"]==LIMITS[row["task"]]
        assert row["key"]==f"dev.{row['task']}.{row['setting']}.{row['seed']}"
        assert row["seed"]==stream["dev"]+row["cell_index"]*10000+row["candidate_offset"]
        assert 0<=row["candidate_offset"]<10000 and (i%2==0 or row["seed"]>data[i-1]["seed"])
        assert row["instruction_type"]=="unseen" and row["instruction"].strip()
        assert row["noise"]==noise and row["scene_signature"]==m["plan_signature"]
        if full:
            initial=row["initial"]
            scene=read(row["scene_file"])
            same(row,scene,"run_id key task setting seed instruction instruction_type step_limit","prepared scene")
            assert scene["scene_sha256"]==sha(scene["scene"])==initial["scene_sha256"]
            assert initial["camera_sha256"]==sha(read(row["camera_file"]))
            with np.load(local(row["initial_file"]),allow_pickle=False) as a:
                assert str(a["instruction"].item())==row["instruction"]
                assert {k:sha(a[k]) for k in ("head","left","right","state")}==initial["hashes"]
    if full:
        assert all(digest(p)==h for p,h in plan["sources"].items())
        assert digest(m["attempts"])==m["attempts_sha256"]
        accepted={}
        for event in rows(m["attempts"]):
            assert event["run_id"]==RID
            if event["outcome"]=="accepted":
                r=event["scene"]
                assert r["key"] not in accepted and unseal(local(r["record_dir"])/"receipt.json")==event
                accepted[r["key"]]=r
        assert accepted=={r["key"]:r for r in data}
        for shard,h in m["shard_checkpoints"].items():
            assert digest(path.parent/f"shard_{int(shard):04d}/state.json")==h
    return m


def frozen(signature):
    assert local(signature)==FROZEN/"verified.json"
    checked=read(signature)
    assert checked["run_id"]==RID and checked["pid"]!=checked["verification_pid"]
    assert {k:v for k,v in checked.items() if k!="verification_pid"}==read(FROZEN/"frozen.json")
    state=read(FROZEN/"stage.json")
    assert checked["signature"]==state["signature"]==sha({"run_id":RID,"settings":state["settings"]})
    assert state["run_id"]==RID and set(checked["probes"])==set(KINDS)
    assert state["settings"]["calibration"]==digest(checked["calibration"])
    assert state["settings"]["code"]==digest(W/"src/router_train.py")
    for name,h in state["settings"]["sources"].items():
        assert digest(W/name)==h
    from router import load_router
    models={}
    payloads={}
    for kind in KINDS:
        f=local(FROZEN/(kind+".pt"))
        seal=read(f.with_suffix(".json"))
        same(checked,seal,"signature run_id","router seal")
        assert checked["probes"][kind]["weights"]==seal["sha256"]==digest(f)
        assert seal["kind"]==kind and seal["source_sha256"]==state["settings"]["input_models"][kind]
        assert seal["source_sha256"]==digest(W/"router"/(kind+".pt"))
        obj=torch.load(f,map_location="cpu",weights_only=True)
        assert obj["kind"]==kind and obj["run_id"]==RID and obj["sources"]==state["settings"]["sources"]
        models[kind]=load_router(f)
        payloads[kind]=obj
    a,b=payloads.values()
    for name in ("stats","selector"):
        assert a[name].keys()==b[name].keys()
        for key,x in a[name].items():
            y=b[name][key]
            if torch.is_tensor(x):
                assert x.dtype==y.dtype and torch.equal(x,y)
            else:
                assert x==y
    assert a["threshold"]==b["threshold"] and b["cost"]==checked["price"]
    return checked,models


def expected_slots(route):
    if route=="P42":
        return [[0,1,2,*range(21,30)],list(range(30))]
    assert route[:1] in ("F","S","L") and route[1:] in SETS
    u=[int(c)+2 for c in route[1:]]
    v=[i for i in range(3,9) if i not in u]
    first=[] if route.startswith("F") else u
    second=list(range(3,9)) if route.startswith("L") else v
    return [[0,1,2,*first,*range(21,30)],[0,1,2,*second,*range(9,30)]]


class AuditRoutes:
    def __init__(self,kind,controller):
        self.kind,self.controller,self.requests=kind,controller,[]

    def __call__(self,meta,tensors,i):
        assert len(self.requests)==i
        d=meta["decision"]
        assert d["kind"]==self.kind and d["force_budget"] is None
        assert d["U"] in SETS and d["gate"]==(d["gate_score"]>d["threshold"])
        fixed="S"+d["U"] if d["gate"] else "P42"
        assert d["fixed_route"]==fixed
        b=d["budget"]
        assert b in BUDGETS
        if self.kind=="Fixed42":
            assert b==42 and d["cost"] is None and d["gains"] is None
        else:
            left,right=d["gains"]
            left+=d["cost"]
            right-=d["cost"]
            assert b==(42 if max(left,right)<=0 else 39 if left>=right else 45)
        expected={39:"F"+d["U"],42:fixed,45:"L"+d["U"]}[b]
        assert meta["route"]==expected
        assert expected_slots(expected)==meta["slots"]
        assert meta["physical"]==[[PHYSICAL[s] for s in step] for step in meta["slots"]]
        assert meta["calls"]==sum(len(step) for step in meta["slots"])==b
        replay,detail=self.controller(tensors["feature"])
        assert replay==expected and detail==d,("CPU router reload differs",meta["record_dir"])
        self.requests.append(dict(plan=i,step_before=24*i,budget=b,route=expected,U=d["U"],gate=d["gate"],
                                  slots=meta["slots"],physical=meta["physical"],feature=meta["sha256"]["feature"],
                                  noise=meta["sha256"]["noise"],actions=meta["sha256"]["actions"],
                                  metadata=str(local(meta["record_dir"])/"metadata.json")))


def database(kind,eval_id,manifest,partial):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,179}",eval_id):
        raise ValueError("Invalid evaluation ID")
    out=local(W/"records"/eval_id)
    db=local(out/f"recording-{eval_id}.sqlite")
    # The public Dev200 entry point has already enforced all 200 rows. Keep
    # this lower-level reader testable against our two-row engineering cohorts.
    count=len(manifest["rows"])
    stats=dict(policy=kind,eval_id=eval_id,db=str(db),completed=0,infrastructure_errors=0,remaining=count)
    if partial and not db.exists():
        return stats,{}
    m=read(out/"manifest.json")
    assert m["run_id"]==RID and m["eval_id"]==eval_id and m["policy"]==kind
    assert m["rows"]==manifest["rows"],"The evaluation must use the signed Dev200 rows in canonical order"
    if not partial:
        assert all(digest(p)==h for p,h in m["sources"].items())
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True,timeout=60)) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute("BEGIN")
        if partial and not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='run_metadata'").fetchone():
            return stats,{}
        identity=conn.execute("SELECT eval_id FROM run_metadata").fetchone()
        if partial and identity is None:
            return stats,{}
        assert identity[0]==eval_id
        queue={x["item"]:dict(x) for x in conn.execute("SELECT * FROM work_queue")}
        records=[dict(x) for x in conn.execute("SELECT * FROM episode_results")]
        shards=[dict(x) for x in conn.execute("SELECT * FROM eval_shards")]
    if queue or not partial:
        assert sorted(queue)==list(range(count))
        assert all(v["eval_id"]==eval_id+"-RoboTwinR23" and v["task_idx"]==k for k,v in queue.items())
    if not partial:
        assert len(shards)==m["num_shards"] and all(s["complete"] for s in shards)
        assert all(x["done"] for x in queue.values())
    valid={}
    errors=[]
    for rec in records:
        assert rec["eval_id"]==eval_id+"-RoboTwinR23"
        ctx=json.loads(rec["context"])
        key=rec["task_name"]
        row=m["rows"][ctx["task_idx"]]
        assert key==row["key"]==ctx["key"]
        assert ctx["run_id"]==RID and ctx["policy"]==kind
        if rec["status"]=="error":
            errors.append({k:rec[k] for k in ("sid","eid","task_name","failure_reason")})
            continue
        assert rec["status"] in ("success","fail") and not rec["failure_reason"]
        q=queue[ctx["task_idx"]]
        if not q["done"] and partial:
            continue  # terminal is flushed just before queue.finish()
        assert q["done"] and ctx["shard_id"]==q["shard_id"]
        r=json.loads(rec["metrics"])
        same(row,r,"task setting seed key run_id instruction step_limit","Dev row")
        same(rec,r,"eid sid","recording key")
        assert r["policy"]==kind and r["eval_id"]==eval_id
        assert rec["steps"]==r["plans"]==(r["steps"]+23)//24>0
        assert r["steps"]<=r["step_limit"] and (r["success"] or r["steps"]==r["step_limit"])
        assert r["termination"]==("eval_success" if r["success"] else "step_limit")
        assert bool(r["success"])==(rec["status"]=="success")
        assert key not in valid,"duplicate terminal for one scene"
        folder=local(out/"episodes"/rec["eid"])
        assert r==read(folder/"result.json")
        valid[key]=folder/"result.json"
    stats.update(completed=len(valid),remaining=count-len(valid),infrastructure_errors=len(errors))
    if not partial:
        assert len(valid)==count
        stats.update(errors=errors,manifest_sha256=digest(out/"manifest.json"),database_sha256=digest(db))
    return stats,valid


@lru_cache(maxsize=None)
def launch_identity(config_file,kind,eval_id):
    cfg=read(config_file)
    argv=cfg["argv"]
    assert local(W/argv[0])==W/("src/cohort.py" if kind=="F60" else "src/confirmed.py")
    option=lambda k: argv[argv.index("--"+k)+1]
    assert option("work")==str(W) and option("run-id")==RID and option("role")=="run"
    assert option("action-loops")=="4" and option("steps")=="2"
    path=local(option("job"))
    assert digest(path)==option("signature")
    job=read(path)
    assert job["run_id"]==RID and job["policy"]==kind and job["eval_id"]==eval_id
    assert path.parent.parent==W/"runtime"/eval_id.removeprefix(RID+"_")
    assert read(path.parent.parent/"spec.json")==job
    if kind=="F60":
        assert job["bundle"] is None
    else:
        assert kind in KINDS and local(job["bundle"])==FROZEN/(kind+".pt")
        assert job["signature"][str(W/"src/confirmed.py")]==digest(W/"src/confirmed.py")
        assert job["count"]==200 and job["signature"][job["bundle"]]==digest(job["bundle"])
    for filename,h in job["signature"].items():
        assert digest(W/filename)==h,filename
    shard=int(option("index"))
    replica=shard%job["replicas"]
    server=read(path.parent/f"server_{replica}.json")
    loaded=read(path.parent/f"loaded_{replica}.json")
    assert loaded["run_id"]==RID and loaded["signature"]==option("signature")
    assert loaded["router"]==job["bundle"] and server["run_id"]==RID and server["policy"]==kind
    assert server["pid"]==loaded["model"]["pid"] and server["url"]==cfg["config"]["server"]["url"]
    assert server["gpu"].removeprefix("GPU-")==loaded["model"]["gpu_uuid"].removeprefix("GPU-")
    assert server["batch"]==1
    assert loaded["model"]["frozen"] and loaded["model"]["elastic"]
    assert loaded["model"]["action_loops"]==4 and loaded["model"]["steps"]==2
    model=loaded["model"]
    assert model["run_id"]==RID and model["seed"]==42 and model["d"]==0.5
    assert model["horizon"]==32 and model["execute"]==24
    protocol=read(PROTOCOL)
    assert protocol["run_id"]==RID and model["checkpoint"]==protocol["policy"]["checkpoint"]
    sources={k:protocol["file_sha256"][model[k]] for k in ("checkpoint","stats","vae","t5")}
    for mod in ("policy_r23","policy_routes"):
        assert local(model["modules"][mod])==W/"src"/(mod+".py")
    for mod in ("loopedwam.policy","loopedwam_policy.deploy_policy","loopedwam.models.elastic"):
        p=local(model["modules"][mod])
        assert digest(p)==protocol["source_sha256"][str(p)]
    return dict(shard_id=shard,num_shards=job["n"],gpu=server["gpu"],service_pid=server["pid"],
                model_protocol_sha256=sources,loaded_metadata_sha256=digest(path.parent/f"loaded_{replica}.json"),
                env_pid=cfg["pid"],job=str(path),job_sha256=option("signature"),
                signed_manifest_sha256=job["signature"][job["manifest"]])


def summarize_episode(path,kind,controller,manifest_row):
    checker=AuditRoutes(kind,controller)
    report,_,_=verify_episode(path,True,route_checker=checker)
    r=report["result"]
    same(r,manifest_row,"task setting seed key instruction step_limit","final plan")
    config=path.parents[2]/f"shard_{r['shard_id']}_{r['sid']}.config.json"
    launch=launch_identity(config,kind,r["eval_id"])
    same(r,launch,"shard_id num_shards gpu service_pid env_pid","verified launcher")
    assert len(checker.requests)==r["plans"]
    assert all(x["noise"]==manifest_row["noise"]["sha256"] for x in checker.requests)
    assert read(path.parent/"input.json")==manifest_row
    assert manifest_row["instruction_type"]=="unseen"
    assert r["render"]["pid"]==r["env_pid"] and r["render"]["cuda_visible_devices"]==r["render"]["uuid"]
    assert r["render"]["render_cuda_id"]==0
    req=checker.requests
    budgets=[x["budget"] for x in req]
    routes=[x["route"] for x in req]
    budget_changes=sum(a!=b for a,b in zip(budgets,budgets[1:]))
    route_changes=sum(a!=b for a,b in zip(routes,routes[1:]))
    return dict(result=r,result_sha256=digest(path),launch=launch,requests=req,budget_switches=budget_changes,
                route_switches=route_changes,calls=sum(budgets),initial_vs_manifest=diff_initial(r["initial"],manifest_row["initial"]))


def diff_initial(a,b):
    fields=[k for k in ("scene_sha256","camera_sha256") if a[k]!=b[k]]
    fields.extend(k for k in ("head","left","right","state") if a["hashes"][k]!=b["hashes"][k])
    return fields


def pair(row,records,controllers):
    e={kind:summarize_episode(records[kind][row["key"]],kind,controllers[kind],row) for kind in KINDS}
    f,a=[e[k]["result"] for k in KINDS]
    same(f,a,"key task setting seed instruction step_limit","paired deployment")
    assert f["eval_id"]!=a["eval_id"] and f["eid"]!=a["eid"]
    first,second=[e[k]["requests"][0] for k in KINDS]
    if first["feature"]==second["feature"]:
        same(first,second,"U gate","same first feature")
    return dict(key=row["key"],task=row["task"],setting=row["setting"],seed=row["seed"],
                instruction=row["instruction"],initial_mismatches=diff_initial(f["initial"],a["initial"]),
                first_feature_match=first["feature"]==second["feature"],noise_sha256=row["noise"]["sha256"],
                adaptive_minus_fixed=int(a["success"])-int(f["success"]),**e)


def policy_stats(group,kind):
    episodes=[g[kind] for g in group]
    n=len(episodes)
    count=sum(int(e["result"]["success"]) for e in episodes)
    req=[q for e in episodes for q in e["requests"]]
    tiers=Counter(q["budget"] for q in req)
    calls=sum(e["calls"] for e in episodes)
    changes=sum(e["budget_switches"] for e in episodes)
    transitions=len(req)-n
    active=sum(e["result"]["plans"]>1 for e in episodes)
    assert calls==sum(k*v for k,v in tiers.items()) and set(tiers)<=set(BUDGETS)
    return dict(n=n,successes=count,success_rate=count/n,requests=len(req),
                budget_counts={str(k):tiers[k] for k in BUDGETS},
                budget_shares={str(k):tiers[k]/len(req) for k in BUDGETS},
                routes=dict(sorted(Counter(q["route"] for q in req).items())),
                budget_switches=changes,budget_transitions=transitions,
                switch_rate=changes/transitions if transitions else None,
                multirequest_episodes=active,episodes_switching=sum(e["budget_switches"]>0 for e in episodes),
                route_switches=sum(e["route_switches"] for e in episodes),
                calls_total=calls,calls_per_request=calls/len(req),calls_per_episode=calls/n,
                median_calls_per_episode=float(np.median([e["calls"] for e in episodes])),
                calls_delta_from_42=(calls-42*len(req))/len(req),
                within_budget_tolerance=abs(calls-42*len(req))*10<=len(req),collapsed=len(tiers)==1,
                control_steps=sum(e["result"]["steps"] for e in episodes),
                exact_manifest_inputs=sum(not e["initial_vs_manifest"] for e in episodes))


def paired_stats(group):
    n=len(group)
    diffs=[p["adaptive_minus_fixed"] for p in group]
    w,l,t=(diffs.count(x) for x in (1,-1,0))
    discordant=w+l
    # Exact two-sided McNemar conditional binomial tail including the observation.
    p=min(1.,2*sum(math.comb(discordant,j) for j in range(min(w,l)+1))/(1<<discordant))
    # Primary interval resamples entire task clusters, with each scene pair intact.
    # Use deterministic resampling confined to this statistical routine.
    task_order=sorted({x["task"] for x in group})
    by_task=np.asarray([[g["adaptive_minus_fixed"] for g in group if g["task"]==task] for task in task_order])
    assert by_task.shape[0]==50 and by_task.size==n
    rng=np.random.default_rng(23012026)
    draws=rng.integers(0,len(task_order),size=(20000,len(task_order)))
    boots=by_task.mean(1)[draws].mean(1)
    ci=np.quantile(boots,[.025,.975],method="linear").tolist()
    # Additional conservative paired interval as a sensitivity check. Split the
    # 5% error between m/n and W/m. This stays nondegenerate if m == 0.
    from scipy.stats import beta
    def binomial_interval(x,k):
        return (0. if not x else float(beta.ppf(.0125,x,k-x+1)),
                1. if x==k else float(beta.ppf(.9875,x+1,k-x)))
    d=binomial_interval(discordant,n)
    q=binomial_interval(w,discordant)
    bounds=[rate*(2*win-1) for rate in d for win in q]
    metrics={kind:policy_stats(group,kind) for kind in KINDS}
    assert w-l==metrics["Adaptive"]["successes"]-metrics["Fixed42"]["successes"]
    return dict(n=n,W=w,L=l,T=t,net_wins=w-l,delta=(w-l)/n,paired_ci95=ci,
                conservative_pair_ci95=[min(bounds),max(bounds)],mcnemar_exact_two_sided=p,
                initial_exact=sum(not g["initial_mismatches"] for g in group),
                initial_mismatch_fields=dict(Counter(k for g in group for k in g["initial_mismatches"])),
                first_feature_matches=sum(g["first_feature_match"] for g in group),
                paired_wins_11=sum(bool(g["Fixed42"]["result"]["success"] and g["Adaptive"]["result"]["success"]) for g in group),
                paired_losses_00=sum(not g["Fixed42"]["result"]["success"] and not g["Adaptive"]["result"]["success"] for g in group),
                **metrics)


def latency(path,verified):
    if not path:
        return dict(status="B1_PENDING")
    x=read(path)
    assert x["run_id"]==RID and x["script_sha256"]==digest(W/"src/router_b1.py")
    if x["status"]=="B1_PENDING":
        return dict(status=x["status"],reason=x.get("reason"),file=str(path))
    assert x["status"]=="OK" and x["freeze_signature"]==verified["signature"]
    assert x["model"]["gpu_uuid"]==x["gpu_uuid"] and x["repeats"]%2==0 and x["repeats"]>=2
    ms=x["measurements"]
    assert len(ms)==2*x["repeats"]*len(x["sources"])>0
    seen={}
    for i,m in enumerate(ms):
        block,slot=divmod(i,2)
        rep,j=divmod(block,len(x["sources"]))
        assert (rep,j,slot)==(m["rep"],m["input"],m["slot"])
        assert m["policy"]==KINDS[(rep+j+slot)%2]
        assert math.isfinite(m["latency_ms"]) and m["latency_ms"]>0
        assert sum(map(len,expected_slots(m["route"])))==m["calls"]
        k=j,m["policy"]
        v=m["route"],m["action_sha256"]
        assert seen.setdefault(k,v)==v
    assert any(r["pid"]==x["pid"] and (r["sm"] or 0)>0 for r in x["pmon"])
    assert not any(r["pid"]!=x["pid"] and ((r["sm"] or 0)>0 or (r["mem"] or 0)>0) for r in x["pmon"])
    stats={}
    for kind in KINDS:
        values=[m["latency_ms"] for m in ms if m["policy"]==kind]
        stats[kind]=dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95)))
        same(stats[kind],x["latency_ms"][kind],"n mean median p95","B1")
    return dict(status="OK",file=str(local(path)),sha256=digest(path),gpu_uuid=x["gpu_uuid"],scope=x["scope"],**stats)


def report(d):
    lines=["# R23 Dev200 配对复核","",f"本轮标识为 `{RID}`。统计只比较封版的两套部署策略。","",
           "|设置|有效对|Fixed42|Adaptive|Adaptive W/L/T|净胜|差值及配对 95% 区间，百分点|双侧精确 McNemar p|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s,g in d["groups"].items():
        lo,hi=g["paired_ci95"]
        rates=[f"{g[k]['successes']}/{g['n']} ({g[k]['success_rate']:.1%})" for k in KINDS]
        lines.append(f"|{s}|{g['n']}|{rates[0]}|{rates[1]}|{g['W']}/{g['L']}/{g['T']}|{g['net_wins']:+d}|"
                     f"{100*g['delta']:+.2f} [{100*lo:.2f}, {100*hi:.2f}]|{g['mcnemar_exact_two_sided']:.6g}|")
    lines.extend(["","W 表示仅 Adaptive 成功，L 表示仅 Fixed42 成功，T 包括双成功和双失败。"
                  "差值按 Adaptive 减 Fixed42 计算。配对区间以任务为单位有放回重采样 20,000 次，保留同任务下两种设置和场景配对，"
                  "取差值的第 2.5 和 97.5 百分位。没有不一致对时精确双侧检验记为 1。"
                  "JSON 另列基于独立场景对假设的保守区间，以两个分别为 97.5% 的 Clopper–Pearson 区间约束不一致率和不一致对中的胜率。","",
                  "|设置|策略|实际规划|39 / 42 / 45 占比|换档次数 / 相邻规划|发生换档局数 / 多次规划局数|每次规划调用|每局调用均值|累计调用|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for s,g in d["groups"].items():
        for kind in KINDS:
            x=g[kind]
            tiers=" / ".join(f"{x['budget_shares'][str(b)]:.2%}" for b in BUDGETS)
            lines.append(f"|{s}|{kind}|{x['requests']}|{tiers}|{x['budget_switches']}/{x['budget_transitions']}|"
                         f"{x['episodes_switching']}/{x['multirequest_episodes']}|{x['calls_per_request']:.4f}|"
                         f"{x['calls_per_episode']:.2f}|{x['calls_total']}|")
    lines.extend(["","调用数按实际执行的两个去噪步原槽逐项相加。各档位的分母为活跃请求数，换档只统计同一局内相邻规划。",""])
    for s,g in d["groups"].items():
        x=g["Adaptive"]
        detail="落入 ±0.10 范围" if x["within_budget_tolerance"] else "超出 ±0.10，预算未配平"
        collapse="该组仅使用一个档位。" if x["collapsed"] else ""
        lines.append(f"* {s} 的 Adaptive 平均调用相对 42 偏差为 {x['calls_delta_from_42']:+.4f}，{detail}。{collapse}"
                     f"两策略实测初态完全相同的场景有 {g['initial_exact']}/{g['n']}。")
    g=d["groups"]["overall"]
    if g["initial_exact"]!=g["n"]:
        lines.extend(["","两端按封存键、指令和上限保留全部场景对。部分重建后的初态存在差异，逐场景字段见 JSON。"
                      "因此无法将结果解释为每一对都在像素完全相同的初态下测得。"])
    lines.extend(["","## B1 延迟",""])
    if d["B1"]["status"]=="OK":
        b=d["B1"]
        lines.append(f"在 `{b['gpu_uuid']}` 上用同一输入交错测量，T5 已预热，包含路由，排除服务传输与落盘。")
        for kind in KINDS:
            x=b[kind]
            lines.append(f"* {kind} 测量 {x['n']} 次，平均 {x['mean']:.2f} ms，中位数 {x['median']:.2f} ms，P95 为 {x['p95']:.2f} ms。")
    else:
        lines.append("B1_PENDING。未将服务排队或仿真吞吐替代独立计时。")
    lines.extend(["","Dev200 属开发评估。没有独立随机预算对照，结果限于这两种部署策略，无法单独归因于按观测决定预算。","",
                  "## 复算","","```bash","source bin/active",shlex.join(["python",*sys.argv]),"```","",
                  f"场景清单为 `{d['manifest']}`，冻结签名为 `{d['signature']}`。",""])
    for kind in KINDS:
        q=d["recordings"][kind]
        lines.append(f"* {kind} 原始数据库为 `{q['db']}`，另保留 {q['infrastructure_errors']} 条框架异常。")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--signature",required=True,type=Path)
    p.add_argument("--fixed",required=True)
    p.add_argument("--adaptive",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--b1",type=Path)
    args=p.parse_args()
    out=local(args.out)
    assert args.fixed!=args.adaptive and out.suffix==".json"
    assert out not in (local(args.manifest),local(args.signature))
    assert not out.is_relative_to(W/"records") and not out.is_relative_to(FROZEN)
    result={"run_id":RID,"partial":args.partial,"manifest":str(local(args.manifest)),
            "signature_file":str(local(args.signature)),"audit_sha256":digest(__file__),
            "trace_check_sha256":digest(Path(__file__).with_name("recheck.py"))}
    if args.partial and (not local(args.signature).exists() or not local(args.manifest).exists()):
        result.update(status="awaiting_freeze_or_manifest",dev_pairs=0,remaining_pairs=200)
        write(out,raw(result).decode())
        print(result["status"])
        return
    verified,controllers=frozen(args.signature)
    manifest=dev_manifest(args.manifest,not args.partial)
    result.update(signature=verified["signature"],manifest_sha256=digest(args.manifest),
                  weights={k:verified["probes"][k]["weights"] for k in KINDS})
    rec={}
    records={}
    for kind,eval_id in zip(KINDS,(args.fixed,args.adaptive)):
        rec[kind],records[kind]=database(kind,eval_id,manifest,args.partial)
    n=len(set(records["Fixed42"])&set(records["Adaptive"]))
    result.update(recordings=rec,dev_pairs=n,remaining_pairs=200-n)
    if args.partial:
        result.update(status="progress_only")
        write(out,raw(result).decode())
        print(json.dumps({k:v["completed"] for k,v in rec.items()}|{"pairs":n}))
        return
    assert n==200
    pairs=[pair(r,records,controllers) for r in manifest["rows"]]
    assert all(x[k]["launch"]["signed_manifest_sha256"]==result["manifest_sha256"] for x in pairs for k in KINDS)
    groups={s:paired_stats([x for x in pairs if s=="overall" or x["setting"]==s]) for s in (*SETTINGS,"overall")}
    result.update(status="audited",groups=groups,pairs=pairs,B1=latency(args.b1,verified),
                  interval=dict(unit="task",bootstrap_n=20000,seed=23012026,level=.95,method="paired percentile"))
    assert sum(p["Adaptive"]["result"]["eid"]==EID for p in pairs)==1
    assert sum("recovery" in p[k]["result"] for p in pairs for k in KINDS)==1
    result["supplemental_audit"]=dict(standard=399,post_terminal_recoveries=1,eid=EID,proof=str(PROOF),sha256={str(z):digest(z) for z in (PROOF,W/"checks/recheck_recovered.py",W/"checks/recording_exception.py",W/"checks/paired.py")})
    markdown=report(result)+"\n另行核验 1 个原生终局，其他 399 局按原检查通过。Adaptive 的 "+EID+" 在原生成功后进程被终止。原件缺少 closed 和服务最终 metrics。重建依据为完整控制、仿真、服务与原生终局记录，详见 [恢复凭证]("+str(PROOF)+")。\n"
    write(out,raw(result).decode())
    write(out.with_suffix(".md"),markdown)
    print(out,out.with_suffix(".md"))


if __name__=="__main__":
    main()
