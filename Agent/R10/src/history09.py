"""Inspect the historical R08 records independently from the current policy or scheduler."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from common import R08, C, SUITES, COMMIT, BASE_SHA, OFFICIAL_STATS_SHA, read, digest, save, canonical
from devices import MAP

HIST = "H8_ep30_N5"

def key(row):
    return row["suite"], row["task_id"], row["episode"]


def historical():
    p = R08/"plans"/(HIST+".json")
    pl = read(p)
    c = pl["config"]
    assert canonical(c) == pl["id"]
    assert c["sha256"] == BASE_SHA and c["stats"] == OFFICIAL_STATS_SHA and c["commit"] == COMMIT
    assert [c[k] for k in ("H","E","K","N","seed","settling","batch","mujoco_offsamples")] == [8,8,4,5,42,30,4,0]
    assert c["noise_sha256"] == "4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394"
    for name, sha in c["code"].items():
        assert digest(R08/name) == sha, name
    for i in range(8):
        device = read(R08/"checks"/f"health_{i}.json")
        assert device["visible"] == device["gl_uuid"] == device["cuda_uuid"] == MAP[i]["visible"]
        assert device["egl"] == MAP[i]["egl"] and device["pci"] == MAP[i]["pci"]
    rows = []
    by_batch = defaultdict(list)
    slots = Counter()
    for j in pl["jobs"]:
        s, t = j["suite"], j["task"]
        task = read(R08/"results"/HIST/s/f"task{t:02d}.json")
        assert task["plan_id"] == pl["id"] and task["errors"] == 0
        slots[j["gpu"],j["slot"]] += 1
        for i, r in enumerate(task["episodes"]):
            assert i == r["episode"] and i in range(50)
            trace = R08/"recordings"/HIST/s/f"task{t:02d}"/"traces"/(r["eid"]+".jsonl")
            events = [json.loads(line) for line in trace.read_text().splitlines()]
            assert [x["physical_step"] for x in events] == list(range(0,r["steps"],8))
            for ev in events:
                assert (ev["physical"], ev["slot"], ev["inference_batch"]) == (j["gpu"],j["slot"],4)
                assert ev["plan_id"] == pl["id"] and ev["episode"] == i
                by_batch[ev["physical"], ev["worker"], ev["batch_call"]].append(
                    (ev["slot"], s, t, i, ev["physical_step"], ev["active_slots"]))
            rows.append(dict(suite=s, task_id=t, episode=i, gpu=j["gpu"], slot=j["slot"],
                        success=r["success"], steps=r["steps"], initial_state_sha256=r["initial_state_sha256"],
                        first_frame_sha256=events[0]["rgb_sha256"], rgb_sha256=[x["rgb_sha256"] for x in events],
                        action_sha256=r["action_sha256"],requests=len(events),
                        terminal="success" if r["success"] else "timeout"))
    assert len(rows) == len(set(map(key,rows))) == 2000
    scores = [sum(r["success"] for r in rows if r["suite"]==s) for s in SUITES]
    assert scores == [491,490,485,467], scores
    assert len(slots) == 32 and sorted(slots.values()) == [1]*24+[2]*8
    info = Counter()
    examples = []
    for k, events in sorted(by_batch.items()):
        assert all(e[5] == sorted(d[0] for d in events) for e in events)
        if len({e[4] for e in events}) > 1:
            info["mixed_step_batches"] += 1
            if len(examples) < 4:
                examples.append(dict(gpu=k[0], process=k[1], batch=k[2], events=list(map(list, sorted(events)))))
        info[f"active_{len(events)}"] += 1
    assert info["mixed_step_batches"] > 0
    data = dict(plan_sha256=digest(p), r08_protocol=pl["id"], weight=c["sha256"], stats=c["stats"],
                harness=c["commit"], source=str(p), wait_ms=c["wait_ms"], padding=c["padding"],
                mixed_step_examples=examples, batches=len(by_batch), counts=dict(info),
                source_code=c["code"], jobs_per_card_slot={str(k):v for k,v in sorted(slots.items())},
                historical_successes=scores, episodes=len(rows), episode_digest=canonical(rows))
    return data, rows


def first_divergence(r,row):
    import hashlib, sqlite3, numpy as np
    from contextlib import closing
    folder=R08/'recordings'/HIST/r['suite']/f"task{r['task_id']:02d}"
    (db,)=folder.glob('recording-*.sqlite')
    assert not Path(str(db)+'-wal').exists() or Path(str(db)+'-wal').stat().st_size==0
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
        sid,eid=c.execute('SELECT sid,eid FROM episode_results WHERE episode_id=?',(r['episode'],)).fetchone()
        a=np.asarray([json.loads(f[0])['action'] for f in c.execute(
            'SELECT fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id',(sid,eid))],dtype='<f4')
    b=np.asarray(row['commands'],dtype='<f4')
    assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_sha256']
    assert hashlib.sha256(b.tobytes()).hexdigest()==row['action_sha256']
    n=min(len(a),len(b))
    d=np.flatnonzero((a[:n].view('<u4')!=b[:n].view('<u4')).any(axis=1))
    i=int(d[0]) if len(d) else None
    frame=next((j*8 for j,(x,y) in enumerate(zip(r['rgb_sha256'],row['rgb_sha256'])) if x!=y),None)
    if i is None and len(a)!=len(b): i=n
    if frame is None and len(r['rgb_sha256'])!=len(row['rgb_sha256']):
        frame=min(len(r['rgb_sha256']),len(row['rgb_sha256']))*8
    first=min((k for k in (i,frame) if k is not None),default=None)
    cause=('state' if r['initial_state_sha256']!=row['initial_state_sha256'] else
           'terminal_only' if first is None else 'rgb' if first==frame else 'command')
    return dict(first_rgb_step=frame, first_command_step=i,first_changed_event=cause,
           r08_steps=len(a),r09_steps=len(b),different_commands_in_overlap=int(len(d)),
           maximum_command_delta=float(np.abs(a[:n].astype(np.float64)-b[:n]).max()),
           initial_state_equal=r['initial_state_sha256']==row['initial_state_sha256'],
           first_r08_command=None if i is None or i>=len(a) else a[i].tolist(),
           first_r09_command=None if i is None or i>=len(b) else b[i].tolist(),
           shared_prefix=n if i is None else i,first_different_step_zero_based=True)


def compare(rows, plan):
    data, previous = historical()
    assert read(C/"r08_eval_audit.json") == data
    originals = {key(x):x for x in previous}
    assert len(rows) == len(set(map(key,rows))) == 2000 and set(map(key,rows)) == set(originals)
    mismatches, moved = Counter(), Counter()
    changed=Counter({s:0 for s in SUITES})
    by_assignment=Counter({k:0 for k in ('unchanged','gpu','slot','both')})
    diag=Counter()
    p=plan['protocol']
    assert canonical(p)==plan['protocol_sha256'] and canonical(p['topology'])==plan['topology_sha256']
    spec=read(C.parent/'results/B0_42/spec.json')
    assert spec['model_sha256']==BASE_SHA and spec['noise_seed']==spec['env_seed']==42
    assert spec['protocol_sha256']==plan['protocol_sha256'] and spec['topology_sha256']==plan['topology_sha256']
    for row in rows:
        assert all(row[k]==v for k,v in spec.items())
    gate=read(C/'repeat_B0_42.json')
    repeated=(gate['status']=='PASS' and gate['spec']==spec and gate['differences']==0
        and set(gate['padding_gpus'])=={t['gpu'] for t in p['topology']}
        and [w['wave'] for w in gate['waves']]==p['repeat'] and len(p['repeat'])>0
        and all(len(set(w['attempts']))==len(set(w['workers']))==2 for w in gate['waves']))
    # Distinct code digests alone do not establish a scheduling change. Verify actual
    # slot membership for every B4 call against the precommitted synchronization rule.
    sync=True
    assert len(p['waves'])==500
    for idx,w in enumerate(p['waves']):
        batch=rows[4*idx:4*idx+4]
        assert idx==w['wave'] and len(w['slots'])==4
        for i,(r,slot) in enumerate(zip(batch,w['slots'],strict=True)):
            assert key(r)==key(slot) and r['slot']==slot['slot']==i
            assert r['wave']==idx and r['worker']==w['worker'] and r['gpu']==w['gpu']
            sync &= r['active_slots']==[[j for j,x in enumerate(batch) if x['requests']>step]
                                       for step in range(r['requests'])]
    assert sync
    schedule_changed=(sync and data['counts']['mixed_step_batches']>0 and
                      data['r08_protocol']!=plan['protocol_sha256'])
    details = []
    for row in rows:
        k = key(row)
        r = originals[k]
        assert row["model_sha256"] == BASE_SHA and row["noise_seed"] == 42
        diffs = [f for f in ("initial_state_sha256","first_frame_sha256","rgb_sha256",
                              "action_sha256","steps","requests","terminal","success") if row[f]!=r[f]]
        mismatches.update(diffs)
        gpu,slot = row["gpu"]!=r["gpu"],row["slot"]!=r["slot"]
        moved.update(dict(changed_gpu=int(gpu),changed_slot=int(slot),changed_either=int(gpu or slot)))
        diagnosis=first_divergence(r,row) if diffs else None
        if diffs:
            changed[k[0]]+=1
            by_assignment['both' if gpu and slot else 'gpu' if gpu else 'slot' if slot else 'unchanged']+=1
            diag[diagnosis['first_changed_event']]+=1
        details.append(dict(suite=k[0], task_id=k[1], episode=k[2],
                            assignment_r08=[r["gpu"],r["slot"]], assignment_r09=[row["gpu"],row["slot"]],
                            diagnosis=diagnosis,
                            differences={f:{"r08":r[f],"r09":row[f]} for f in diffs}))
    checks=dict(schedule_changed=schedule_changed,initial_states_equal=not mismatches['initial_state_sha256'],
                first_frames_equal=not mismatches['first_frame_sha256'],repeat_verified=repeated)
    approved=repeated and (not mismatches or all(checks.values()))
    mode='REJECTED' if not approved else 'NEW_BASELINE' if mismatches else 'EXACT'
    result = dict(status='PASS' if approved else 'BLOCKED',mode=mode,
                  rebase_checks=checks,changed_episodes=sum(changed.values()),changed_by_suite=dict(changed),
                  trajectory_diagnosis=dict(diag),by_assignment=dict(by_assignment),
                  historical=data,current_protocol=plan["protocol_sha256"],
                  assignment_changes=dict(moved), identical_protocol=data['r08_protocol']==plan['protocol_sha256'],
                  reason="R08 indexed each independent episode stream per slot and combined asynchronous requests. "
                         "R09 uses 500 fixed synchronized waves with static padding until all four slots end.",
                  differences=dict(mismatches), episodes=2000, details=details)
    save(C/"history_42.json",result)
    assert approved, (checks,dict(mismatches))
    return result


if __name__ == "__main__":
    data,rows=historical()
    if (C/"r08_eval_audit.json").exists():
        assert read(C/"r08_eval_audit.json")==data
    else:
        save(C/"r08_eval_audit.json",data)
    print(data["counts"], data["historical_successes"])
