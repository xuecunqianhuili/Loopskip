"""One pinned GR1 F/E evaluation pair. This process never runs training or changes workers."""
import os
import subprocess
import sys
import time
import traceback
from common13 import BENCH, C, D, OUT, P, R, locked, maybe, read, require, sha, stamp, write

require(BENCH == "robocasa_gr1" and D.samefile("."), "source shared/env.sh robocasa_gr1")
sys.path.insert(0, str(OUT / "shared/eval"))
import protocol as p
import metrics as m

L = p.L
RUN = [sys.executable, "-u", str(p.HERE / "run.py")]
BASELINE = [sys.executable, "-u", str(D / "src/gr1_capacity.py"), "baseline"]
SIDS = dict(F="95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4",
            E="8e3fdb6a0569f3b208e732d245bef348e405e60604922e52aa9c0609bfa64a14")
STATES = dict(F=R / "eval.json", E=R / "baseline.json")
TOTAL = 1200
STATUS = R / "pair.json"
RECEIPT = C / "pair" / SIDS["F"]
active = {}
seen = {"F": {}, "E": {}}


def busy(name):
    try:
        with locked(R / (name + ".lock"), False):
            return False
    except BlockingIOError:
        return True


def stopped():
    return any((R / k).exists() for k in ("stop", "stop_eval", "stop_pair"))


def publish(stage, **extra):
    state = dict(stage=stage, beijing=stamp(), pid=os.getpid(), counts={k:len(v) for k,v in seen.items()},
                 expected_each=TOTAL, signatures=SIDS, active=active, **extra)
    warm = maybe(R/"prestage_E.json",{})
    if warm.get("sig")==SIDS["E"]:
        state["official_precheck"]={k:warm.get(k) for k in ("time","stage","gpu","kind","cell","rep","why")}
    write(STATUS, state)
    print(state["beijing"], stage, state["counts"], active.get("phase"), active.get("services"), flush=True)


def plan():
    require(read(R / "eval_F.json")["sig"] == SIDS["F"], "different F run")
    f = p.validate(SIDS["F"])
    protocol = f["protocol"]
    e = p.receipt("E")
    require(f["model"]["candidate"] == "F" and L.digest(dict(protocol=protocol,model=e)) == SIDS["E"],
            "changed deployment, assets or backend")
    rows = p.full_rows()
    names = {L.logid(t["cell"],t["trial"])+".json":t for t in rows}
    require(len(names)==len(rows)==TOTAL and len({t["task"] for t in rows})==24, "GR1 cardinality")
    require(all((t["condition"],t["env_seed"],t["noise_seed"],t["limit"],t["slot"],t["B"]) ==
                ("tabletop",0,42,720,0,1) for t in rows), "wrong trial")
    for k, sid in SIDS.items():
        ref = maybe(R/f"eval_{k}.json")
        if ref:
            require(ref["sig"] == sid, "foreign run")
            p.validate(sid, check=False)
    return names, dict(signatures=SIDS, protocol=L.digest(protocol), rows=L.digest(rows),
                       acceleration=protocol["acceleration"], models={"F": f["model"],"E":e},
                       order=["F","E"], expected_each=TOTAL, route="C", B=1, N=2)


def scan(k, names):
    sid = SIDS[k]
    folder = p.root("full",sid)/"C"
    present = {path.name for path in folder.glob("*.json")}
    require(seen[k].keys() <= present <= names.keys(), "removed or foreign trial")
    if not present - seen[k].keys():
        return
    primary = L.load(p.root("cold",sid)/"primary.json")
    noise = L.load(p.gate(sid,primary)/"gate.json")["cases"][0]["noise"]
    for name in sorted(present - seen[k].keys()):
        scene = L.load(p.plan(sid)/"full"/name)
        trial = L.trialkey(names[name],scene)
        rec = L.load(folder/name)
        m.check_record(rec,trial,sid,"full",None,noise)
        m.check_accel(rec)
        card = rec["hardware"]
        proof = L.load(p.gate(sid,card)/"gate.json")
        require((proof["status"],proof["device"],proof["sig"])==("PASS",card,sid), "GPU gate missing")
        key = L.digest(dict(scene=scene,trial=trial))
        if k == "E":
            require(seen["F"][name]==key,"unpaired scene "+name)
        seen[k][name]=key


def observe(k, names):
    row = maybe(STATES[k],{})
    require(row.get("sig") in (None,SIDS[k]) and row.get("candidate", k)==k, "controller changed")
    active.clear()
    active.update({a:row.get(a) for a in ("stage","pid","time","phase","qualified","waiting_for_training",
                                         "episodes_per_hour","eta_s","gpu_mib_high_water")})
    active.update(model=k,services={slot:[x["kind"],x["cell"],x["pid"]] for slot,x in row.get("services",{}).items()})
    scan(k,names)
    return row


def finished(k, row):
    sid = SIDS[k]
    if row.get("stage")!="COMPLETE":
        return False
    require(row["sig"]==sid and row["episodes"]==len(seen[k])==TOTAL, "bad controller receipt")
    report = read(p.root("full",sid)/"report.json")
    require(report["n"]==TOTAL and report["sig"]==sid and report["model"]["candidate"]==k
            and report["status"]=="COMPLETE" and report["acceleration"]==p.backend(), "bad report")
    return True


def verify_pair():
    for flags in (["--verify-baseline"],[]):
        subprocess.run([*RUN,"verify",*flags],check=True)
    f,e = (p.root("full",SIDS[k]) for k in ("F","E"))
    trained, official = L.load(f/"paired.json"), L.load(e/"absolute.json")
    for path, result in ((f,trained),(e,official)):
        require(result=={k:v for k,v in read(path/"report.json").items() if k!="excluded"}, "report mismatch")
    require(not trained["missing_baseline"] and trained["compared_with"]["sig"]==SIDS["E"]
            and trained["compared_with"]["records_digest"]==official["records_digest"],"wrong baseline")
    left,right = (r["per_condition"]["tabletop"] for r in (trained,official))
    require(left["tasks"].keys()==right["tasks"].keys() and len(left["tasks"])==24, "task mismatch")
    for a,b,n in [(left,right,TOTAL)]+[(left["tasks"][t],right["tasks"][t],50) for t in left["tasks"]]:
        require(a["n"]==b["n"]==a["paired"]["n"]==n and
                a["successes"]-b["successes"]==a["paired"]["net"],"paired count mismatch")
    require(seen["F"]==seen["E"] and len(set(seen["F"].values()))==TOTAL, "scene mismatch")
    result = dict(signatures=SIDS,scene_keys_sha256=L.digest(seen["F"]),n_pairs=TOTAL,
                  F=left["successes"],E=right["successes"],paired=left["paired"],
                  F_path=str(f/"paired.json"), E_path=str(e/"absolute.json"))
    L.seal(RECEIPT/"verified.json",result)
    publish("DONE", result=result)


def check_capacity():
    require(sha(BASELINE[2])==read(R/"resource_plan.json")["script"],"changed E scheduler")


def run():
    names, spec = plan()
    RECEIPT.mkdir(exist_ok=True,parents=True)
    L.seal(RECEIPT/"plan.json",spec)
    write(R/"pair_process.json",dict(start=stamp(),pid=os.getpid(),script=sha(__file__),cmd=sys.argv))
    check_capacity()
    child = None
    while not stopped():
        f = observe("F",names)
        require(f.get("stage") not in ("UNSTABLE","BLOCKED","PAUSED"), str(f.get("why",f.get("stage"))))
        if not finished("F",f) or busy("super"):
            require(busy("super") or busy("eval") or read(STATES["F"])["stage"]=="COMPLETE","F controller exited")
            pipeline = maybe(R/"parallel_E.json",{})
            if pipeline.get("sig") == SIDS["E"]:
                scan("E",names)
                publish("MONITOR_F",official=pipeline["stage"],parallel_E=pipeline)
            else:
                publish("MONITOR_F",official="QUEUED")
        else:
            require(read(R/"stage.json")["stage"]=="DONE","F supervisor verification incomplete")
            # The E lease is shared with the optional earlier E worker.
            if (R/"prestage_E.lock").exists() and busy("prestage_E") and child is None and not STATES["E"].exists():
                publish("HANDOFF_E")
                time.sleep(10)
                continue
            e = observe("E",names)
            if e.get("stage") in ("UNSTABLE","BLOCKED","PAUSED"):
                raise RuntimeError(str(e.get("why",e.get("stage"))))
            if child is not None:
                require(child.poll() in (None,0),f"E exited {child.returncode}")
            if busy("eval") or (child and child.poll() is None):
                publish("MONITOR_E")
            elif finished("E",e):
                publish("VERIFY_BOTH")
                verify_pair()
                return
            else:
                require(child is None,"E returned without full receipt")
                check_capacity()
                require(e.get("stage") in (None,"WAITING","RUNNING","PRECHECK"),"unexpected E state")
                require(plan()[1]==spec and not stopped(),"changed queue or stop")
                if not busy("eval") and not busy("super"):
                    with (D/"logs/pair_baseline.log").open("a") as log:
                        child = subprocess.Popen(BASELINE,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    publish("START_E",controller=child.pid)
        time.sleep(30)
    publish("PAUSED")


if __name__=="__main__":
    with locked(R/"pair.lock",False):
        try:
            run()
        except Exception as exc:
            traceback.print_exc()
            publish("UNSTABLE" if active.get("stage")=="UNSTABLE" else "BLOCKED",reason=str(exc)[:2000])
            raise SystemExit(1)
