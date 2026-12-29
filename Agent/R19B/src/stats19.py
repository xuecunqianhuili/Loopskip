"""R19B F evidence and paired tests. Reads historical/sibling evidence without importing any controller."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, datetime, fcntl, hashlib, json, os, random, re, sys

B = Path(__file__).resolve().parents[1]
H = B.parent / "R13B"
A = B.parent / "R19A" / "handoff"
TWIN = "robotwin"
GR1 = "robocasa_gr1"
TOTAL = {TWIN:10000, GR1:1200}
EXEC = {TWIN:24, GR1:12}
NOISE = {TWIN:"85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9",
         GR1:"599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba"}
HIST_GR1 = "95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4"
BAD_TWIN = "e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422"
FIELDS = ("benchmark","task","condition","trial","env_seed","noise_seed","limit","valid_ordinal",
          "slot","B","scene_seed","instruction","initial_id","initial_obs")


def require(x, what):
    if not x:
        raise ValueError(str(what))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def digest(obj, ascii=True):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False,
                                     ensure_ascii=ascii).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda:fh.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def signed(path):
    entry = read(path)
    require(entry and digest(entry["data"]) == entry["sha256"], f"invalid R13 seal {path}")
    return entry["data"]


def store(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    buf = value if isinstance(value,str) else json.dumps(value, allow_nan=False, sort_keys=True,
                                                       ensure_ascii=False, indent=1) + "\n"
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    with temp.open("w",encoding="utf-8") as fh:
        fh.write(buf)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp,path)


def jsonlines(rows):
    return "".join(json.dumps(row,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n" for row in rows)


def verify_layout(domain, protocol, layout):
    twin = domain == TWIN
    trials = 100 if twin else 50
    n = protocol["native"]
    require((protocol["route"],protocol["B"],protocol["Kv"],protocol["Ka"],protocol["N"],protocol["H"],
             protocol["E"],protocol["seed"]) == ("C",1,4,4,2,32,EXEC[domain],42),"C contract")
    require(n["bench"] == ("twin" if twin else "gr1") and len(layout) == TOTAL[domain], "layout size")
    limits = n["limits"]
    require(len(limits) == (50 if twin else 24),"tasks")
    if twin:
        expected = dict(line.strip().split(": ") for line in (H.parent/"R13A/review/r13_steps.yml").read_text().splitlines() if line.strip() and not line.startswith("#"))
        require({k:int(v) for k,v in expected.items()} == limits, "step limits")
        require("Random(42)" in protocol["instruction_rng"],"unprotected instruction stream")
    else:
        require(set(limits.values()) == {720}, "720 controls")
    modes = ["clean","randomized"] if twin else ["tabletop"]
    require(sorted(n["cells"]) == sorted([t,m] for t in limits for m in modes), "cells")
    for i, row in enumerate(layout):
        c, trial = divmod(i,trials)
        task, mode = n["cells"][c]
        expected_row = dict(benchmark=n["bench"],task=task,condition=mode,cell=c,trial=trial,
                            env_seed=42 if twin else 0,noise_seed=42,limit=limits[task],valid_ordinal=trial,
                            worker=c%16,slot=0,B=1,device={"worker":c%16,"slot":0})
        require(row == expected_row,f"layout row {i}")


def check_scene(domain, t, s, prev):
    require(s["instruction"] and s["initial_id"] and s["initial_obs"] == digest(s["fields"]), "scene fields")
    if domain == GR1:
        require(s["ordinal"] == t["trial"] and s["scene_seed"] == 0 and len(s["rng_sha256"]) == 64,
                "GR1 scene/ordinal")
        require(s["frame_evidence"]["latest_rgb"]["sha256"] == s["fields"]["video.ego_view"][2] and
                len(s["frame_evidence"]["ego_upright"]["sha256"]) == 64, "GR1 pixels")
        return
    r = s["replay"].copy()
    require(r.pop("chain") == digest(r), "scene chain")
    seed = s["scene_seed"]
    start = prev["scene_seed"]+1 if prev else 4300000
    require(seed>=start and r["rejected"] == list(range(start,seed)) and
            r["previous"] == (prev["replay"]["chain"] if prev else None) and
            r["condition"] == "demo_"+t["condition"] and r["task"] == t["task"] and r["trial"] == t["trial"]
            and all(s[f] == r[f] for f in ("initial_id","scene_seed","instruction"))
            and s["instruction_type"] == "unseen" and s["step_limit"] == t["limit"], "scene replay")
    draw = r["draw"]
    require(draw["before"] == (prev["replay"]["draw"]["after"] if prev else digest(random.Random(42).getstate()))
            and all(len(draw[k]) == 64 for k in ("before","after","params","pool","np_before","np_after")),
            "instruction RNG chain")


def gates(root, sid, protocol, domain):
    d = root/"checks/eval"/sid
    require(not (d/"drift.json").exists() and not any(d.glob("GPU-*/differences/*.json")) and
            not any((root/"results"/sid).glob("differences/*.json")), "unresolved drift")
    devices = {}
    p = signed(d/"primary.json")
    backend = digest(protocol["acceleration"],False)
    for path in d.glob("GPU-*/gate.json"):
        g = signed(path)
        require(g["status"] == "PASS" and g["primary"] == p and g["sig"] == sid and
                g["device"]["uuid"] == path.parent.name and g["backend"] == backend, f"invalid gate {path}")
        require(len(g["cases"]) == 2 and all(c["noise"] == NOISE[domain] for c in g["cases"]), "gate noise")
        devices[path.parent.name] = g["device"]
    require(p["uuid"] in devices, "primary gate missing")
    return devices, backend


def record(domain, name, t, s, x, sid, devices, backend):
    tr = dict(t,**{k:s[k] for k in ("scene_seed","instruction","initial_id","initial_obs")})
    n = x["queries"]
    plans = x["plans"]
    e = EXEC[domain]
    require((x["sig"],x["kind"],x["route"],x["rep"],x["trial"]) == (sid,"full","C",None,tr), "identity")
    require(type(x["success"]) == bool and 0 < x["steps"] <= t["limit"] and
            n == len(plans) == len(x["plan_seconds"]) and n > 0 and
            len(x["commands"]) == x["steps"] == sum(o["executed"] for o in plans) and
            all(o["executed"] == e for o in plans[:-1]) and 0 < plans[-1]["executed"] <= e
            and plans[0]["raw_sha256"] == s["initial_obs"] and all(o["noise"] == NOISE[domain]
            and o["action"] for o in plans) and 0 < sum(x["plan_seconds"]) == x["planning_s"] <= x["episode_s"],
            "query count, time, noise or control")
    if domain == TWIN:
        require(x["scene_sha256"] == digest(s) and ((x["success"] and x["termination"] == "success") or
                (not x["success"] and x["termination"] == "step_limit" and x["steps"] == t["limit"])), "twin terminal")
    else:
        require(x["termination"] in ("horizon","truncated","terminated") and all(
                c["shape"] == [29] for c in x["commands"]), "GR1 terminal or control width")
    accel = x["acceleration"]
    gpu = x["hardware"]["uuid"]
    require(accel["requests"] == accel["graph_replays"] == n and accel["backend"] == backend and
            accel["batch"] == 1 and accel["lane"] in (0,1) and devices[gpu] == x["hardware"],"acceleration")
    key = digest(dict(scene=digest(s),trial={k:tr[k] for k in FIELDS}))
    out = dict(task=t["task"],mode=t["condition"],success=x["success"],seconds=x["episode_s"],
               planning=x["planning_s"],plans=n,steps=x["steps"],sha256=digest(x))
    return dict(name=name,key=key,trial=tr,scene_sha256=digest(s),noise=NOISE[domain],record=out,
                gpu=gpu,finished=x["finished"],termination=x["termination"])


def fingerprint(path):
    st = path.stat()
    return [st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_size]


def scan(domain, root, sid, fresh=False, candidate="F", use_cache=True):
    # Cache only signed record reductions. Rebind the full scene, row and device on each pass.
    # A completed report triggers a fresh scan before the final comparison.
    cache = B/domain/"review"/("verified-"+digest([str(root),sid])+".json")
    report_path = root/"results"/sid/"report.json"
    contract = digest([sha(Path(__file__)),sha(report_path) if report_path.exists() else None])
    old = {} if fresh or not use_cache else read(cache,{})
    prior = old.get("rows",{}) if old.get("contract") == contract else {}
    require(old.get("digest",digest(prior)) == digest(prior) or not prior, "cache damaged, retry --fresh")
    current = {}
    require(len(sid) == 64 and re.fullmatch("[a-f0-9]+",sid) and sid != BAD_TWIN,"signature")
    plan = root/"plans/eval"/sid
    result = root/"results"/sid
    manifest = signed(plan/"manifest.json")
    p = manifest["protocol"]
    require(sid == digest(manifest) and manifest["model"]["candidate"] == candidate,"run manifest")
    layout = signed(plan/"layout.json")
    verify_layout(domain,p,layout)
    files = {p.stem for p in (result/"C").glob("*.json")}
    data, bank, prefix, summaries = {}, {}, Counter(), {}
    if files:
        devices,backend = gates(root,sid,p,domain)
    for t in layout:
        c,j = t["cell"],t["trial"]
        name = f"{c:03d}-{j:03d}"
        if name not in files:
            continue
        try:
            require(prefix[c] == j,"noncontiguous ordinal")
            s = signed(plan/"full"/(name+".json"))
            check_scene(domain,t,s,bank.get(c))
            path = result/"C"/(name+".json")
            mark = fingerprint(path)
            was = prior.get(name,{})
            if was.get("mark") == mark and was["row"]["scene_sha256"] == digest(s):
                r = was["row"]
                require(r["gpu"] in devices and r["trial"] == dict(t,**{k:s[k] for k in
                        ("scene_seed","instruction","initial_id","initial_obs")}), "cached binding")
            else:
                x = signed(path)
                r = record(domain,name,t,s,x,sid,devices,backend)
            current[name] = dict(mark=mark,row=r)
            require(r["key"] not in summaries,"duplicate trial")
            data[name] = r
            summaries[r["key"]] = r["record"]
            prefix[c] += 1
            bank[c] = s
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    require(files == set(data), "foreign record")
    report = read(result/"report.json")
    if report:
        require(len(data) == report["n"] == TOTAL[domain] and report["sig"] == sid and
                report["model"] == manifest["model"] and report["status"] == "COMPLETE" and
                report["records_digest"] == digest(summaries,False), "report mismatch")
        for mode in {row["mode"] for row in summaries.values()}:
            m = [row for row in summaries.values() if row["mode"] == mode]
            require(report["per_condition"][mode]["successes"] == sum(r["success"] for r in m) and
                    report["per_condition"][mode]["n"] == len(m), "condition totals")
    if use_cache and (current != prior or old.get("contract") != contract):
        store(cache,dict(contract=contract,rows=current,digest=digest(current)))
    return data,manifest,report


def group(domain, trial):
    if domain == TWIN:
        return trial["condition"]
    return "PosttrainPnPNovel" if "/PosttrainPnPNovel" in trial["task"] else "PnP_Close"


def fold(domain, data, summary):
    groups, cells = defaultdict(list),defaultdict(list)
    for row in data:
        t = row["trial"]
        groups[group(domain,t)].append(row)
        cells[t["task"]+" | "+t["condition"]].append(row)
    return dict(overall=summary(data),groups={k:summary(g) for k,g in sorted(groups.items())},
                tasks={k:summary(g) for k,g in sorted(cells.items())})


def absolute(rows):
    n = len(rows)
    k = sum(r["record"]["success"] for r in rows)
    return dict(n=n,successes=k,rate=k/n)


def paired(rows):
    import numpy as np
    from scipy.stats import binomtest
    # Within a stratum, pairs fall into three categories. Multinomial sampling is
    # the exact distribution of resampling n empirical paired deltas with replacement.
    strata = defaultdict(Counter)
    for r in rows:
        t = r["trial"]
        strata[(t["task"],t["condition"])][r["delta"]] += 1
    w = l = 0
    rng = np.random.default_rng(42)
    boot = np.zeros(20000,dtype=np.int64)
    for _, counts in sorted(strata.items()):
        n = sum(counts.values())
        w += counts[1]
        l += counts[-1]
        draws = rng.multinomial(n,[counts[1]/n,counts[-1]/n,counts[0]/n],size=boot.size)
        boot += draws[:,0]-draws[:,1]
    n = len(rows)
    k1,k0 = (sum(r[key] for r in rows) for key in ("new","reference"))
    require(k1-k0 == w-l,"W/L")
    pv = binomtest(w,w+l,p=0.5,alternative="two-sided").pvalue if w+l else 1.0
    return dict(n=n,new_successes=k1,reference_successes=k0,new_rate=k1/n,reference_rate=k0/n,W=w,L=l,
                net=w-l,delta_pp=100*(w-l)/n,ci95_pp=np.percentile(boot*100/n,[2.5,97.5]).tolist(),
                exact_mcnemar_two_sided_p=float(pv))


def pair(domain,new,ref):
    require(len(new) == len(ref) == TOTAL[domain] and set(new) == set(ref),"incomplete pair")
    require(len({r["key"] for r in new.values()}) == len(new), "duplicate pair")
    output = []
    for name,a in sorted(new.items()):
        b = ref[name]
        require(a["key"] == b["key"] and all(a["trial"][k] == b["trial"][k] for k in FIELDS) and
                a["scene_sha256"] == b["scene_sha256"] and a["noise"] == b["noise"], f"scene differs at {name}")
        y,x = a["record"]["success"], b["record"]["success"]
        output.append(dict(name=name,key=a["key"],trial=a["trial"],scene_sha256=a["scene_sha256"],
                           new=y,reference=x,delta=int(y)-int(x),new_sha256=a["record"]["sha256"],
                           reference_sha256=b["record"]["sha256"]))
    return output


def state(root):
    s = read(root/"run/eval.json",{})
    m = read(root/"STATUS.json",{})
    sid = read(root/"run/eval_F.json",{}).get("sig")
    if s.get("sig",s.get("sid")) != sid:
        s = {}
    pid = s.get("pid")
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00",b" ").decode()
    except OSError:
        cmd = ""
    live = bool((str(root) in cmd and "run.py" in cmd) or ("eval19.py run " in cmd and
                root.is_relative_to(B) and root.name in cmd.split() and root.parents[1].name in cmd.split()))
    workers = {k:{field:r.get(field) for field in ("pid","uuid","renderer","kind","cell")}
               for k,r in s.get("services",{}).items()}
    if s.get("child_pid"):
        workers["current"] = dict(pid=s["child_pid"],kind=s.get("kind"),cell=s.get("cell"),
                                  uuid=s.get("device",{}).get("uuid"))
    return dict(sig=sid,pid=pid,alive=live,monitor=m.get("monitor"),stage=s.get("stage","PENDING"),
                source=str(root),phase=s.get("phase"),workers=workers,why=str(s.get("why",s.get("reason","")))[-640:],
                heartbeat=s.get("time"),eta_s=s.get("eta_s"),episodes_per_hour=s.get("episodes_per_hour"))


def budget(data):
    start,end = [],[]
    for row in data:
        f = datetime.datetime.fromisoformat(row["finished"]).timestamp()
        end.append(f)
        start.append(f-row["record"]["seconds"])
    return dict(first_episode_estimated_utc=datetime.datetime.fromtimestamp(min(start),datetime.timezone.utc).isoformat(),
                last_episode_utc=datetime.datetime.fromtimestamp(max(end),datetime.timezone.utc).isoformat(),
                episode_wall_span_s=max(end)-min(start),total_episode_s=sum(r["record"]["seconds"] for r in data),
                total_planning_s=sum(r["record"]["planning"] for r in data),
                by_gpu=dict(Counter(r["gpu"] for r in data)))


def audit(domain,root,kind,fresh):
    st = dict(expected=TOTAL[domain],verified=0,remaining=TOTAL[domain],complete=False,successes=None,**state(root))
    sid = st["sig"]
    if not sid:
        return st,{},{}
    try:
        data,manifest,report = scan(domain,root,sid,fresh)
        model = manifest["model"]
        expected = read(H/domain/"checks/merge.json") if kind != "F3" else read(B/domain/"checks/merge.json")
        require(expected and expected["status"] == "PASS" and model["checkpoint_sha256"] == expected["sha256"] and
                model["stats_sha256"] == expected["stats_sha256"], "checkpoint or statistics differ")
        if kind == "F3":
            require(expected["step"] == read(B/domain/"checks/lr.json")["final"],"not the 3-epoch EMA")
        final = bool(report)
        st.update(complete=final,verified=len(data),remaining=TOTAL[domain]-len(data),
                  protocol_sha256=digest(manifest["protocol"]),model=model,
                  graph_replays=sum(r["record"]["plans"] for r in data.values()))
        if final:
            st["stage"] = "COMPLETE"
            rows = list(data.values())
            dst = B/domain/"review"
            evidence = dst/f"{kind}_{sid}.jsonl"
            counts = fold(domain,rows,absolute)
            st.update(successes=counts["overall"]["successes"],rate=counts["overall"]["rate"],
                      groups=counts["groups"],report=str(root/"results"/sid/"report.json"),
                      records_digest=report["records_digest"],episodes=str(evidence))
            buf = jsonlines(rows)
            wanted = hashlib.sha256(buf.encode()).hexdigest()
            if not evidence.exists() or sha(evidence) != wanted:
                store(evidence,buf)
            st["episodes_sha256"] = wanted
            st["timing"] = budget(rows)
            store(dst/f"{kind}.absolute.json",dict(**counts,run=st))
        return st,data,manifest
    except Exception as exc:
        st.update(audit_error=f"{type(exc).__name__}: {exc}",complete=False)
        return st,{},{}


def protocol_info(domain, historical, manifest):
    src = A/f"{domain}.protocol.json"
    p = read(src,{})
    info = dict(path=str(src),status=p.get("status","MISSING"),version=p.get("protocol_version",p.get("version")),
                sha256=sha(src) if p else None, historical_reuse=False, compatible_with_A=False)
    if not p:
        return info
    try:
        require((p["domain"],p["N"],p["H"],p["E"],p["B"],p["Kv"],p["noise"]["sha256"],p["denominator"]) ==
                (domain,2,32,EXEC[domain],1,4,NOISE[domain],TOTAL[domain]),"A deployment differs")
        plan = Path(historical["source"])/"plans/eval"/historical["sig"]
        require(sha(plan/"layout.json") == p["layout"]["sha256"],"A layout differs")
        if domain == TWIN:
            require(p["compatibility"]["recovery_signature"] == historical["sig"] and
                    p["source_manifest"]["sha256"] == sha(plan/"manifest.json") and
                    p["compatibility"]["protocol_sha256"] == historical["protocol_sha256"] and
                    p["step_limits"] == manifest["protocol"]["native"]["limits"] and
                    p["instruction_rng"] == manifest["protocol"]["instruction_rng"] and
                    p["instruction_mode"] == "unseen" and Path(p["scene_source"]).resolve() == (plan/"full").resolve(),
                    "A RoboTwin manifest differs, F remains on R13B recovery")
            info.update(historical_reuse=True,compatible_with_A=True,
                        verified_scenes=p.get("verified_scenes"))
        else:
            lock = read(B/domain/"eval/protocol_lock.json",{})
            permitted = bool(p.get("r13_compatible") and historical["sig"] not in p.get("incompatible_signatures",[]))
            info.update(compatible_with_A=True,may_reuse_legacy=permitted,
                        cold_verified=False,renderer=p.get("renderer"),compatibility=p.get("compatibility"))
            if lock:
                require(lock["status"] == p["status"] == "READY" and lock["handoff_sha256"] == info["sha256"]
                        and lock["version"] == info["version"] and lock["cold_proof"], "GR1 cold verification")
                proof = Path(lock["cold_proof"])
                require(sha(proof) == lock["cold_sha256"],"GR1 cold receipt digest")
                receipt = read(proof)
                require(receipt["status"] == "PASS" and receipt["handoff_sha256"] == info["sha256"]
                        and len({r["path"] for r in receipt["replays"]}) == 2,"GR1 replay count")
                replays = []
                for r in receipt["replays"]:
                    path = Path(r["path"])
                    require(sha(path) == r["sha256"],"GR1 replay signature")
                    replays.append(signed(path))
                require(replays[0] == replays[1] and replays[0]["redraws"] == 96 and
                        replays[0]["trial"] == "003-001" and replays[0]["scored"] is False,"cold mismatches")
                require(not lock["reuse_F10850"] or permitted,"incompatible legacy render")
                info.update(cold_verified=True,historical_reuse=lock["reuse_F10850"])
    except Exception as exc:
        info.update(mismatch=str(exc),compatible_with_A=False)
    return info


def official(domain, info, fresh):
    """Read only a released E_F60 pointer. No directory search for alternative E runs."""
    f = A/f"{domain}.E_F60.json"
    st = dict(path=str(f),complete=False,expected=TOTAL[domain],verified=0,stage="PENDING")
    if not f.exists():
        return st,{}
    try:
        hand = read(f)
        st.update(stage=hand.get("status","UNKNOWN"),sha256=sha(f))
        require(st["stage"] in ("READY","COMPLETE","ACCEPTED","PASS") and info["compatible_with_A"] and
                info["status"] == "READY", "A has not released a compatible accepted score")
        proto = read(A/f"{domain}.protocol.json")
        require(hand.get("domain",domain) == domain and hand.get("protocol_version",hand.get("version")) == info["version"],
                "E version differs or absent")
        for k in ("N","H","E","B","Kv"):
            require(hand.get(k,proto[k]) == proto[k],f"E {k} differs")
        if domain == GR1:
            require(info.get("cold_verified"),"GR1 cold replay pending")
        ptr = hand.get("report",hand.get("report_path"))
        if isinstance(ptr,dict):
            require(sha(Path(ptr["path"])) == ptr["sha256"],"E report digest")
            ptr = ptr["path"]
        rowsfile = next((hand[k] for k in ("episodes","records","episodes_jsonl","records_jsonl","ledger",
                         "episode_manifest","episodes_path","results") if isinstance(hand.get(k),(dict,str))),None)
        if isinstance(rowsfile,str):
            rowsfile = dict(path=rowsfile,sha256=hand.get("episodes_sha256",hand.get("records_sha256",hand.get("ledger_sha256"))))
        if ptr and Path(ptr).name == "report.json" and Path(ptr).parent.parent.name == "results":
            report = Path(ptr)
            root = report.parents[2]
            sid = report.parent.name
            data,manifest,report_doc = scan(domain,root,sid,fresh,candidate="E")
            require(report_doc and sid == hand.get("sig",hand.get("signature",sid)),"E run identity")
            model = proto.get("model",{})
            expected = model.get("checkpoint_sha256") or proto["official_E"]["checkpoint"]["sha256"]
            statistics = model.get("stats_sha256") or proto["official_E"]["statistics"]["sha256"]
            require(manifest["model"]["checkpoint_sha256"] == expected and
                    manifest["model"]["stats_sha256"] == statistics,"E weight or normalization")
        elif isinstance(rowsfile,dict):
            path = Path(rowsfile["path"])
            require(sha(path) == rowsfile["sha256"], "unverified E records")
            data = {}
            layout = signed(Path(proto["layout"]["path"]))
            by_id = {(r["task"],r["condition"],r["trial"]):r for r in layout}
            rows = ([json.loads(s) for s in path.read_text().splitlines()] if path.suffix == ".jsonl" else read(path))
            if isinstance(rows,dict):
                rows = rows.get("rows",list(rows.values()))
            for x in rows:
                t = x["trial"] if isinstance(x.get("trial"),dict) else x
                if "mode" in t and "condition" not in t:
                    t = {**t,"condition":t["mode"]}
                base = by_id[(t["task"],t["condition"],t["trial"])]
                require(all(t.get(k,v)==v for k,v in base.items() if k not in ("device","worker")), "E layout")
                scene = x.get("scene_sha256",t.get("scene_sha256"))
                t = {**base,**{k:v for k,v in t.items() if k in FIELDS}}
                name = f'{t["cell"]:03d}-{t["trial"]:03d}'
                key = digest(dict(scene=scene,trial={k:t[k] for k in FIELDS}))
                require(name not in data and type(x["success"]) is bool and len(scene) == 64 and
                        x.get("route","C") == "C" and x.get("kind","full") == "full", "invalid E identity")
                data[name] = dict(key=key,trial=t,scene_sha256=scene,noise=x.get("noise_sha256",proto["noise"]["sha256"]),
                                  record=dict(success=x["success"],sha256=x.get("record_sha256",digest(x))))
        else:
            raise ValueError("A handoff lacks a supported report or SHA-256 bound episode ledger")
        require(len(data) == TOTAL[domain] and len({r["key"] for r in data.values()}) == len(data),"incomplete E")
        count = sum(r["record"]["success"] for r in data.values())
        require(hand.get("successes",count) == count,"E score differs")
        st.update(complete=True,verified=len(data),successes=count)
        return st,data
    except Exception as exc:
        st["gap"] = f"{type(exc).__name__}: {exc}"
        return st,{}


def compare(domain, title, left, right, dest):
    if not left[0]["complete"] or not right[0]["complete"]:
        return dict(status="PENDING",reason="需两套权重的全量逐局结果通过同协议验签。")
    try:
        rows = pair(domain,left[1],right[1])
        summary = fold(domain,rows,paired)
        ledger = dest/(title+".jsonl")
        store(ledger,jsonlines(rows))
        result = dict(status="COMPLETE",comparison=title,episodes=str(ledger),sha256=sha(ledger),
                      method="Paired resampling within task x mode, 20000 draws, seed 42, percentile 95%, exact two-sided McNemar",
                      **summary)
        store(dest/(title+".json"),result)
        return dict(status="COMPLETE",summary=str(dest/(title+".json")),**summary["overall"])
    except Exception as exc:
        return dict(status="GAP",reason=f"{type(exc).__name__}: {exc}")


def render(domain,r,dst):
    past = r["historical"]
    rows = [f"# {domain} 全深闭环核验", "", r["utc"], "",
            "| 轮次 | 已验签 | 成功数 | 成功率 | 阶段 |","|---|---:|---:|---:|---|"]
    for label,st in (("R13B F10850",past),("同协议 F10850",r["short"]),("3 epoch EMA",r["long"]),("官方 E",r["official"])):
        k = st.get("successes")
        rate = f"{k/st['expected']:.2%}" if k is not None and st["complete"] else "—"
        rows.append(f"| {label} | {st['verified']}/{st['expected']} | {k if rate!='—' else '—'} | {rate} | {st['stage']} |")
    rows.extend(["","## 身份与口径",""])
    if domain == TWIN:
        rows.append(f"旧协议 {BAD_TWIN[:12]} 有 {r['excluded']} 条记录，因指令漂移整轮隔离。表中 R13B 仅指 recovery 新协议。")
        rows.append("分组为 clean 和 randomized，每组 50 项任务各 100 局。")
    else:
        rows.append("[历史 1,200 局原始签名与场景](R13B_signed_evidence.tar.gz)单独存档，[校验和](R13B_signed_evidence.tar.sha256)随附。"
                    "只有通过同一版本冷启动与逐位验证的两组全量结果可以配对。")
        pixels = read(dst/"legacy_protocol_audit.json")
        if pixels:
            rows.append(f"[初态核验](legacy_protocol_audit.json)确认 {pixels['reset_identities']} 个非图像身份一致。"
                        f"抽取时已有 {pixels['frames_available']} 个新首帧，其中 {pixels['different_policy_rgb']} 个送入策略的 RGB 哈希发生变化。")
        rows.append("按任务名将 6 项 PnP_Close 和 18 项 PosttrainPnPNovel 分组，并逐项列出 24 项任务。")
    info=r["protocol"]
    rows.append(f"交接版本 `{info.get('version')}`，状态 {info['status']}。")
    for k,label in (("historical","R13B 历史结果"),("short","同协议 F10850"),("long","3 epoch EMA")):
        st=r[k]
        if k=="short" and st==past:
            continue
        if st.get("audit_error"):
            rows.extend(["",f"{k} 核验未通过。{st['audit_error']}"])
        if st.get("groups"):
            rows.extend(["",f"**{label}**  " + "，".join(f"{g} {v['successes']}/{v['n']}（{v['rate']:.2%}）" for g,v in st["groups"].items()) + "。"])
    if info.get("mismatch"):
        rows.extend(["",f"交接差异。{info['mismatch']}"])
    if r["official"].get("gap"):
        rows.extend(["",f"官方 E 对照缺口。{r['official']['gap']}"])
    rows.extend(["","## 配对",""])
    for name,o in r["comparisons"].items():
        if o["status"] == "COMPLETE":
            lo,hi=o["ci95_pp"]
            rows.append(f"- [{name}]({name}.json) 共 {o['n']} 对，W/L 为 {o['W']}/{o['L']}，净胜 {o['net']:+d} 局，"
                        f"成功率差 {o['delta_pp']:+.3f} 个百分点，95% 区间 [{lo:+.3f}, {hi:+.3f}]，双侧精确 McNemar p={o['exact_mcnemar_two_sided_p']:.6g}。")
        else:
            rows.append(f"- {name} 暂不配对。{o.get('reason','')}")
    rows.extend(["","每对统一核对任务、模式、初态、指令、观测、完整场景、噪声、步数上限与批次身份。按任务和模式分层配对重抽 20,000 次，seed 42。"
                 "正式失败和超时照计。续训阶段改变了学习率日程，差异包含训练量和日程变化。无关闭未来监督的单独对照。","",
                 "逐局跨度由最早完成时间减该局耗时估算起点，截止最后一次正式提交，包含间歇等待。服务耗时总和允许并行重叠。","",
                 "[完整进度与证据路径](progress.json)",""])
    store(dst/"evaluation.md","\n".join(rows))


def run(domain,fresh=False):
    dst = B/domain/"review"
    dst.mkdir(exist_ok=True,parents=True)
    old = H/domain/("recovery" if domain == TWIN else "")
    base = B/domain/"eval"
    with (dst/"stats.lock").open("a+") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        hist = audit(domain,old,"R13B",fresh)
        info = protocol_info(domain,hist[0],hist[2])
        short = audit(domain,base/"F10850","F10850",fresh)
        if (domain == TWIN and (hist[0]["alive"] or not short[0]["sig"])) or (
                domain == GR1 and info["historical_reuse"]):
            short = hist
        long = audit(domain,base/"F3","F3",fresh)
        e = official(domain,info,fresh)
        if domain == GR1 and not info.get("cold_verified"):
            short[0].update(stage="NEED_COLD_REPLAY" if info["status"] == "READY" else "NEED_PROTOCOL",
                            complete=False)
        primary,with_e = True,True
        if domain == GR1:
            for run_data in (short,long):
                if run_data[0]["complete"] and run_data is not hist:
                    p = run_data[2]["protocol"]
                    if not (info.get("cold_verified") and p.get("handoff_sha256") == info["sha256"]
                            and p.get("version") == info["version"]):
                        primary = with_e = False
        elif short[0]["complete"] and long[0]["complete"]:
            p,q = short[2]["protocol"],long[2]["protocol"]
            primary = all(p.get(k)==q.get(k) for k in ("native","instruction_rng","cells_by_worker","H","E","N","B","Kv","Ka","seed","route"))
            with_e = primary
        gap = dict(status="GAP",reason="签名或协议不一致，保留各自绝对成绩。")
        comparisons = {"F3_minus_F10850":compare(domain,"F3_minus_F10850",long,short,dst) if primary else gap}
        for kind,obj in (("F10850",short),("F3",long)):
            name=kind+"_minus_E"
            comparisons[name] = compare(domain,name,obj,e,dst) if with_e else gap
        result = dict(domain=domain,utc=now(),protocol=info,historical=hist[0],short=short[0],long=long[0],
                      official=e[0],comparisons=comparisons)
        if domain == TWIN:
            result.update(excluded=len(list((H/domain/"results"/BAD_TWIN/"C").glob("*.json"))),
                          excluded_sig=BAD_TWIN)
        store(dst/"progress.json",result)
        render(domain,result,dst)
        return result


def self_test(domain):
    """Synthetic confusion tables only. No score or fixture enters an evaluation folder."""
    source = H/domain/("recovery" if domain == TWIN else "")
    sid = read(source/"run/eval_F.json")["sig"]
    layout = signed(source/"plans/eval"/sid/"layout.json")
    data = []
    for sign in (0,1):
        raw = {}
        for i,t in enumerate(layout):
            tr = dict(t,scene_seed=43+i,instruction="CPU test",initial_id=str(i),initial_obs=str(i))
            y = i < 8 if sign else i == 8
            key = digest(tr)
            raw[str(i)] = dict(key=key,trial=tr,scene_sha256=key,noise=NOISE[domain],
                               record=dict(success=y,sha256=digest([sign,i])))
        data.append(raw)
    old,new = data
    x = pair(domain,new,old)
    obs = fold(domain,x,paired)
    p = obs["overall"]
    require((p["n"],p["W"],p["L"],p["net"],p["exact_mcnemar_two_sided_p"]) ==
            (TOTAL[domain],8,1,7,0.0390625), "known exact result")
    require(p == paired(x), "seeded determinism")
    require(paired(pair(domain,old,old))["ci95_pp"] == [0.0,0.0],"perfect ties")
    require(sum(t["n"] for t in obs["groups"].values()) == TOTAL[domain] and
            len(obs["tasks"]) == (100 if domain==TWIN else 24),"report partition")
    cases = {"missing":dict(list(old.items())[1:]),"scene":dict(old),"instruction":dict(old),"noise":dict(old)}
    cases["scene"]["0"] = dict(old["0"],scene_sha256="mismatch")
    cases["instruction"]["0"] = dict(old["0"],trial=dict(old["0"]["trial"],instruction="mismatch"))
    cases["noise"]["0"] = dict(old["0"],noise="mismatch")
    for name,changed in cases.items():
        try:
            pair(domain,new,changed)
        except ValueError:
            continue
        raise ValueError("accepted invalid "+name)
    result = dict(domain=domain,utc=now(),status="PASS",scored=False,synthetic=True,checks=[
        "W/L/net", "two-sided exact McNemar", "seeded bootstrap", "perfect ties", "strata counts",
        *["reject "+k for k in cases]],script_sha256=sha(Path(__file__)))
    store(B/domain/"review/stats_selftest.json",result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("domain",choices=TOTAL)
    ap.add_argument("--fresh",action="store_true",help="rehash every raw signed result")
    ap.add_argument("--self-test",action="store_true",help="check synthetic examples only")
    args = ap.parse_args()
    output = self_test(args.domain) if args.self_test else run(args.domain,args.fresh)
    print(json.dumps(output,ensure_ascii=False,allow_nan=False))
