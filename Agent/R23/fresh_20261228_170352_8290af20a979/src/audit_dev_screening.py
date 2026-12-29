"""Independently audit Dev200 reservations, screening traces and same-key resumes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shlex

W=Path(os.environ["WORK"]).resolve()
RID=os.environ["RUN_ID"]
ROOT=W/"scenes/dev"


def require(ok,*details):
    if not ok:
        raise ValueError(details)


def read(p):
    p=Path(p).resolve()
    require(W in p.parents,p)
    return p.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()


def signed(p):
    bundle=json.loads(read(p))
    data=bundle["payload"]
    require(bundle["sha256"]==sha(canonical(data)) and data["run_id"]==RID,p)
    return data


def audit():
    protocol=json.loads(read(W/"plans/protocol.json"))
    m=json.loads(read(ROOT/"manifest.json"))
    plan=signed(ROOT/"plan.json")
    require(m["run_id"]==RID==protocol["run_id"] and m["split"]=="dev",RID)
    require(sha(read(ROOT/"manifest.json"))==read(ROOT/"manifest.sha256").decode().split()[0],"manifest")
    require(sha(canonical(plan))==m["plan_signature"] and sha(canonical(m["rows"]))==m["rows_sha256"],"seal")
    journal=read(ROOT/"attempts.jsonl")
    require(sha(journal)==m["attempts_sha256"],"journal")
    events=[json.loads(line) for line in journal.splitlines()]
    require([e["scene"] for e in events if e["outcome"]=="accepted"]==m["rows"],"accepted order")
    flow=protocol["streams"]
    require(len(flow["task_order"])==50 and flow["setting_order"]==["clean","randomized"],"cell order")
    jobs={}
    for line in read(W/"logs/stages.jsonl").splitlines():
        j=json.loads(line)
        if j["run_id"]!=RID or j["role"]!="scene" or not j["gpu"].startswith("GPU-"):
            continue
        argv=shlex.split(j["cmd"])
        if "--split" not in argv or argv[argv.index("--split")+1]!="dev":
            continue
        require(j["work"]==str(W) and j["protocol"]==sha(read(W/"plans/protocol.json")),j["tag"])
        require(j["script"]==sha(read(W/argv[2])),j["tag"])
        jobs[j["pid"]]=dict(tag=j["tag"],gpu=j["gpu"],args=argv[2:],source=j["script"],log=j["log"],
                             exit_code=j.get("exit_code"))
    launches={}
    for shard in range(plan["num_shards"]):
        folder=ROOT/f"shard_{shard:04d}"
        require(sha(read(folder/"state.json"))==m["shard_checkpoints"][str(shard)],folder)
        for launch in map(json.loads,read(folder/"launches.jsonl").splitlines()):
            pid=launch["pid"]
            require(pid in jobs and launch["run_id"]==RID and launch["signature"]==m["plan_signature"],pid)
            job=jobs[pid]
            require(launch["cuda_visible_devices"]==job["gpu"],pid)
            argv=job["args"]
            require(int(argv[argv.index("--shard-id")+1])==shard,pid)
            launches[pid]=dict(shard=shard,script=job["source"],tag=job["tag"],uuid=job["gpu"],
                               log=job["log"],exit=job["exit_code"],wrapper=None)
        for p in sorted(folder.glob("classifier_*.json")):
            c=signed(p)
            pid=c["pid"]
            require(c["spec"]==plan and c["argv"]==jobs[pid]["args"],p)
            require(all(sha(read(k))==v for k,v in c["sources"].items()),p)
            require(c["argv"][2]==jobs[pid]["source"],p)
            launches[pid]["wrapper"]=dict(file=str(p),hash=sha(read(p)),sources=c["sources"])
    cells=defaultdict(list)
    counts=Counter()
    rejects=Counter()
    classified=[]
    recoveries=[]
    classifier_evidence={}
    for e in events:
        r=e["reservation"]
        row=r["row"]
        folder=Path(r["record_dir"])
        require(folder==ROOT/f"shard_{r['shard_id']:04d}"/row["key"]/f"attempt_{r['attempt']:05d}",folder)
        require(signed(folder/"reservation.json")==r and signed(folder/"receipt.json")==e,folder)
        require(all(sha(read(folder/n))==h for n,h in e["hashes"].items()),folder)
        require(row["run_id"]==RID and row["split"]=="dev" and r["signature"]==m["plan_signature"],folder)
        cells[row["cell_index"]].append(e)
        counts[e["outcome"]]+=1
        if e["outcome"]=="interrupted":
            continue
        launch=launches[e["pid"]]
        require(launch["shard"]==r["shard_id"],folder)
        records=[json.loads(l) for l in read(folder/"sim_events.jsonl").splitlines()]
        require(all(z["pid"]==e["pid"] and z["key"]==row["key"] and z["run_id"]==RID for z in records),folder)
        if launch["wrapper"]:
            proof=signed(folder/"classifier.json")
            classifier_evidence[str(folder/"classifier.json")]=sha(read(folder/"classifier.json"))
            require(proof["key"]==row["key"] and proof["pid"]==e["pid"] and proof["attempt"]==r["attempt"],folder)
            require(proof["classifier"]==launch["wrapper"]["sources"],folder)
        if e["outcome"]!="rejected":
            continue
        reject=next(z for z in records if z["event"]=="rejected")
        require(e["reason"]==reject["reason"] and bool(e["reason"]),folder)
        category=e["reason"]
        if category.startswith("Objects is unstable"):
            category="unstable during "+next(z["event"] for z in reversed(records) if z["event"].endswith("_setup"))
        if "classifier" in reject:
            require(reject["classifier"]==launch["wrapper"]["sources"] and "Traceback" in reject["trace"],folder)
            require(reject["cuda_free_bytes"]>=1600*1024**2 and "play_once" in reject["trace"],folder)
            category="expert missing grasp pose" if "IndexError" not in reject["trace"] else "expert failed before indexing an empty grasp"
            classified.append(dict(key=row["key"],attempt=r["attempt"],reason=e["reason"],evidence=str(folder/"sim_events.jsonl")))
        rejects[category]+=1
    require(set(cells)==set(range(100)) and len(m["rows"])==200,len(m["rows"]))
    per_cell=[]
    for k,group in sorted(cells.items()):
        task=flow["task_order"][k//2]
        setting=flow["setting_order"][k%2]
        seed=flow["dev"]+k*10000
        n=attempt=0
        accepted=[]
        for i,e in enumerate(group):
            r=e["reservation"]
            row=r["row"]
            require(row["key"]==f"dev.{task}.{setting}.{seed}" and row["seed"]==seed and row["task"]==task
                    and row["setting"]==setting and row["episode_index"]==n<2 and r["attempt"]==attempt
                    and r["shard_id"]==k%plan["num_shards"] and row["step_limit"]==protocol["simulation"]["tasks"][task],row)
            if e["outcome"] in {"infrastructure","interrupted"}:
                require(i+1<len(group) and group[i+1]["reservation"]["row"]==row,row)
                recoveries.append(dict(key=row["key"],attempt=attempt,reason=e["reason"],
                    retry=group[i+1]["outcome"],original=r["record_dir"],repeated=group[i+1]["reservation"]["record_dir"]))
                attempt+=1
            else:
                require(e["outcome"] in {"accepted","rejected"},e["outcome"])
                if e["outcome"]=="accepted":
                    n+=1
                    accepted.append(seed)
                attempt=0
                seed+=1
        require(n==2 and attempt==0,task,setting)
        per_cell.append(dict(task=task,setting=setting,attempts=len(group),accepted=accepted))
    require(all(counts[k]==v for k,v in m["counts"].items()),counts)
    return dict(run_id=RID,manifest_sha256=sha(read(ROOT/"manifest.json")),screened=len(events),
                unique_candidates=counts["accepted"]+counts["rejected"],counts=counts,rejected_reasons=rejects,
                launches=launches,classified=classified,recoveries=recoveries,cells=per_cell,
                classifier_evidence_sha256=sha(canonical(classifier_evidence)),classifier_receipts=len(classifier_evidence))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    require(a.work.resolve()==W and RID==a.run_id and W in a.output.resolve().parents,"identity")
    report=audit()
    with a.output.open("xb") as f:
        f.write(canonical(report))
    print("VERIFIED",report["counts"],report["rejected_reasons"],"reports",len(report["recoveries"]),sha(read(a.output)))
