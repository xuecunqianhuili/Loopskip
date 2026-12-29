"""Only the identified terminal goes through the additional proof. Other episodes use recheck directly."""
from recheck import *
from recheck import verify_episode as original_check
from recording_exception import verify_incident,EID
def verify_store(d, result, controls, req):
    sid,eid,eval_id = result["sid"],result["eid"],result["eval_id"]
    assert d == W/"records"/eval_id/"episodes"/eid
    db = local(result["db"])
    assert db == d.parents[1]/f"recording-{eval_id}.sqlite"
    cfg = read(d.parents[1]/f"shard_{result['shard_id']}_{sid}.config.json")
    manifest = d.parents[1]/"manifest.json"
    m = read(manifest)
    same(result,m,"eval_id run_id num_shards policy","manifest")
    entry = cfg["config"]["benchmarks"][0]
    assert entry["benchmark"] == "hbridge:R23Benchmark" and entry["mode"] == "sync"
    assert entry["params"]["manifest_sha256"] == sha(manifest.read_bytes())
    assert entry["max_steps"] is None and entry["episodes_per_task"] == 1
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True, timeout=30)) as conn:
        conn.row_factory = sqlite3.Row
        assert conn.execute("SELECT eval_id FROM run_metadata").fetchone()[0] == eval_id
        rec = conn.execute("SELECT * FROM episode_results WHERE sid=? AND eid=?",(sid,eid)).fetchone()
        assert rec is not None and rec["eval_id"] == eval_id+"-RoboTwinR23"
        assert rec["task_name"] == result["key"] and rec["steps"] == result["plans"]
        assert rec["status"] == ("success" if result["success"] else "fail")
        assert not rec["failure_reason"] and json.loads(rec["metrics"]) == result
        ctx = json.loads(rec["context"])
        same(result,ctx,"eval_id key run_id shard_id num_shards policy","SQLite context")
        assert m["rows"][ctx["task_idx"]] == read(d/"input.json")
        q = conn.execute("SELECT * FROM work_queue WHERE eval_id=? AND item=?",
                         (rec["eval_id"],ctx["task_idx"])).fetchone()
        assert q is not None and q["shard_id"] == result["shard_id"] and q["done"] == 1
        n = conn.execute("SELECT count(*) FROM episode_results WHERE eval_id=? AND task_name=? AND status IN ('success','fail')",
                         (rec["eval_id"],result["key"])).fetchone()[0]
        assert n == 1, f"multiple completed attempts for same key: {n}"
        steps = conn.execute("SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id",
                             (sid,eid)).fetchall()
        assert len(steps) == len(controls)
        for i,(r,c) in enumerate(zip(steps,controls)):
            assert r["step_id"] == i and json.loads(r["fields"]) == c, ("SQLite control", i)
    start, end = read(d/"service_start.json"), read(d/"service_end.json")
    same(result,start,"run_id gpu sid eid policy","server start")
    assert start["step"] == 0 and start["batch"] == 1 and start["chunk_size"] is None
    assert start["pid"] == end["pid"] == result["service_pid"] != result["env_pid"]
    assert end["result"] == {} and end["plans"] == len(req) == 10
    srv = rows(d/"service_requests.jsonl")
    assert len(srv) == len(req)
    for i,(client,server) in enumerate(zip(req,srv)):
        assert {k: client[k] for k in server} == server, ("client and service", i)
    return {"db":str(db),"task_idx":ctx["task_idx"],"claimed_by":q["shard_id"],"done":q["done"],
            "status":rec["status"],"framework_steps":rec["steps"],"step_rows":len(steps),
            "recording_id":rec["eval_id"],"manifest":str(manifest),"config":cfg["config"]}


def verify_episode(path, is_harness, *, route_checker=None):
    if local(path).parent.name!=EID:
        return original_check(path,is_harness,route_checker=route_checker)
    path = local(path)
    result = read(path)
    d = path.parent
    assert is_harness
    verify_incident(d,result)
    assert path.name == "result.json" and result["record_dir"] == str(d)
    assert result["run_id"] == RID
    assert result["policy"] == ("F60" if route_checker is None else route_checker.kind)
    assert bool(result.get("eval_id")) == is_harness
    controls = rows(d/"controls.jsonl")
    requests = rows(d/"requests.jsonl")
    sim = rows(d/"sim_steps.jsonl")
    obs = rows(d/"sim_obs.jsonl")
    events = rows(d/"sim_events.jsonl")
    scene = read(d/"sim_scene.json")
    same(result,scene,"run_id task setting seed instruction step_limit render","scene")
    assert scene["instruction_type"] == "unseen" and scene["python_random_seed"] == result["seed"]
    assert result["initial"]["scene_sha256"] == scene["scene_sha256"] == sha(scene["scene"])
    assert result["initial"]["camera_sha256"] == obs[0]["camera_sha256"] == sha(read(d/"sim_cameras.json"))
    assert result["initial"]["hashes"] == obs[0]["hashes"]
    assert result["step_limit"] == LIMITS[result["task"]]
    assert result["steps"] == len(controls) == len(sim) > 0
    assert result["plans"] == len(requests) == len(obs) == (len(controls)+23)//24
    assert result["steps"] <= result["step_limit"]
    assert result["success"] or result["steps"] == result["step_limit"]
    assert result["termination"] == ("eval_success" if result["success"] else "step_limit")
    assert result["steps_file"] == str(d/"controls.jsonl") and result["plans_file"] == str(d/"requests.jsonl")
    assert all(x["run_id"] == RID for x in events+obs+sim)
    assert all(x["key"] == result["key"] for x in events+obs+sim)
    stages = [x["event"] for x in events]
    required = "candidate expert_setup expert_play expert_end rollout_setup rollout_ready native_terminal".split()
    assert [s for s in stages if s in required] == required, stages
    assert events[stages.index("expert_end")]["plan_success"]
    term = events[stages.index("native_terminal")]
    same(result,term,"steps plans success termination seed step_limit task setting instruction","native terminal")
    assert scene["render"]["render_pci"] == scene["render"]["cuda_pci"]
    for k,(cmd,s) in enumerate(zip(controls,sim)):
        assert cmd["step_id"] == k and s["step"] == k+1
        assert cmd["plan_idx"] == s["plan"] == k//24 and cmd["offset"] == s["offset"] == k%24
        assert cmd["qpos"] == s["qpos"] and len(s["qpos"]) == 14
        assert cmd["done"] == s["done"] == (k == len(controls)-1)
        assert s["success"] == bool(s["done"] and result["success"])
        if k:
            assert cmd["start_ns"] >= controls[k-1]["end_ns"] and s["before"] == sim[k-1]["after"]
        if not is_harness:
            assert cmd["pending_after_pop"] == 23-k%24
    floor = {}
    if is_harness:
        floor = verify_store(d,result,controls,requests)
    else:
        reset = read(d/"author_reset.json")
        assert reset["remaining"] == 24*len(requests)-len(sim) and reset["after_reset"] == 0
        assert result["service_pid"] == result["env_pid"] and result["author_deploy"] == reset["source"]
    plans, transitions = [], []
    for i,(o,req) in enumerate(zip(obs,requests)):
        k=24*i
        assert np.array_equal(np.float32(sim[k]["before"]), o["state"]), ("qpos at boundary",k)
        if i:
            assert np.array_equal(np.float32(sim[k-1]["after"]),o["state"])
            assert sim[k-1]["end_ts"] <= o["ts"] <= req["request_ns"]/1e9+1e-6
            transitions.append({"step":k,"previous_command":sim[k-1]["qpos"],
                                "previous_state":obs[i-1]["state"], "new_state":o["state"],
                                "state_changed":obs[i-1]["state"] != o["state"],
                                "views_changed":[key for key in VIEWS if o["hashes"][key] != obs[i-1]["hashes"][key]],
                                "previous_control_end_s":sim[k-1]["end_ts"],"new_env_observation_s":o["ts"],
                                "server_request_ns":req["request_ns"],"new_observation":o["hashes"]})
        plans.append(verify_plan(d,result,i,o,req,controls,is_harness,route_checker))
    report = {"result":result, "recording":floor, "plans":plans, "feedback":transitions,
              "feedback_observed":any(t["views_changed"] and t["state_changed"] for t in transitions),
              "calls":sum(p["calls"] for p in plans), "first_command":sim[0]["qpos"],
              "first_before":sim[0]["before"],"first_after":sim[0]["after"],"terminal":term}
    return report, sim, scene


