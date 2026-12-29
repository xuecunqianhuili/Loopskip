"""Recompute R23 episode validity from local raw artifacts. CPU only; no policy calls."""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import UUID

import numpy as np
from PIL import Image
import torch
import yaml

from loopedwam.data.normalizer import MODES, load_normalizers
from loopedwam.data.text import DEFAULT_PROMPT

W = Path(__file__).resolve().parents[1]
RID = "R23_" + W.name.removeprefix("fresh_")
if not __debug__ or Path(os.environ["WORK"]).resolve() != W or RID != os.environ["RUN_ID"]:
    raise RuntimeError("Run with this WORK/bin/active sourced and Python checks enabled")
torch.set_num_threads(2)
LIMITS = yaml.safe_load((W/"deps/RoboTwin/task_config/_eval_step_limit.yml").read_text())
NORM = load_normalizers(W/"weights/robotwin50/LoopedWAM-E/dataset_stats.json", MODES["robotwin"])
NOISE = torch.randn((1,32,14), generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32)
VIEWS = ("head","left","right")


def local(path):
    path = Path(path).resolve()
    assert W in path.parents, path
    return path


def read(path):
    return json.loads(local(path).read_text())


def rows(path):
    return [json.loads(s) for s in local(path).read_text().splitlines()]


def sha(raw):
    if torch.is_tensor(raw):
        raw = raw.detach().contiguous().view(torch.uint8).numpy()
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    if not isinstance(raw, bytes):
        raw = json.dumps(raw, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _uid(s):
    return UUID(s.removeprefix("GPU-"))


@lru_cache(maxsize=1)
def tokenizer():
    from loopedwam.models.wan_video_text_encoder import HuggingfaceTokenizer
    return HuggingfaceTokenizer(name=str(W/"weights/Wan2.1-T2V-1.3B/google/umt5-xxl"),seq_len=128,clean="whitespace")


def packed(obs):
    rgb = []
    for name in VIEWS:
        size = (320,256) if name == "head" else (160,128)
        image = Image.fromarray(obs[name])
        assert image.mode == "RGB"
        rgb.append(np.asarray(image.resize(size, Image.Resampling.BILINEAR)))
    combined = np.vstack((rgb[0],np.hstack((rgb[1],rgb[2]))))
    # Explicit rounding after conversion and each operator, as in deploy_policy.py.
    x = torch.from_numpy(combined).permute(2,0,1).to(dtype=torch.bfloat16)
    return (x.float() * (2.0/255.0)).bfloat16() - 1.0


def same(ref, actual, fields, tag):
    for k in fields.split():
        assert ref[k] == actual[k], (tag, k, ref[k], actual[k])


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
    assert end["result"]["metrics"] == result and end["plans"] == len(req)
    srv = rows(d/"service_requests.jsonl")
    assert len(srv) == len(req)
    for i,(client,server) in enumerate(zip(req,srv)):
        assert {k: client[k] for k in server} == server, ("client and service", i)
    return {"db":str(db),"task_idx":ctx["task_idx"],"claimed_by":q["shard_id"],"done":q["done"],
            "status":rec["status"],"framework_steps":rec["steps"],"step_rows":len(steps),
            "recording_id":rec["eval_id"],"manifest":str(manifest),"config":cfg["config"]}


def verify_plan(d, result, plan, obs_rec, req, controls, is_harness, route_checker=None):
    start=24*plan
    p = d/"plans"/f"{plan:04d}"
    assert req["plan_dir"] == str(p) and req["step_before"] == obs_rec["step"] == start
    assert req["plan_idx"] == obs_rec["plan"] == plan
    same(result,req,"service_pid gpu key run_id eval_id sid eid shard_id","request")
    assert req["batch"] == 1 and req["sent_ns"] <= req["request_ns"] <= req["start_ns"]
    assert req["start_ns"] <= req["finish_ns"] <= req["received_ns"] <= controls[start]["start_ns"]
    if start:
        assert controls[start-1]["end_ns"] <= req["sent_ns"]
    check = read(p/"inference.json")
    assert {k:req[k] for k in check} == check
    meta = read(p/"metadata.json")
    assert meta == read(p/"policy.json")
    assert meta["pid"] == result["service_pid"] and _uid(meta["gpu_uuid"]) == _uid(result["gpu"])
    assert meta["run_id"] == RID and meta["action_loops"] == 4 and meta["d"] == [0.5,0.5]
    assert meta["prefills"] == 1 and meta["seed"] == 42 and meta["steps"] == 2
    if route_checker is None:
        assert result["policy"] == "F60" and meta["route"] == "F60" and meta["calls"] == 60
        assert meta["slots"] == [list(range(30))]*2
        assert meta["physical"] == [[0,1,2,*list(range(3,9))*4,9,10,11]]*2
    assert meta["instruction"] == result["instruction"] == obs_rec["instruction"] == req["observation"]["instruction"]
    assert meta["prompt"] == DEFAULT_PROMPT.format(task=result["instruction"])
    with np.load(local(p/"obs.npz"), allow_pickle=False) as data:
        assert set(data.files) == {*VIEWS,"state","instruction"}
        obs = {k:data[k] for k in data.files}
    assert obs["instruction"].item() == result["instruction"]
    for k in (*VIEWS,"state"):
        arr = obs[k]
        if k in VIEWS:
            assert arr.shape == (240,320,3) and arr.dtype == np.uint8
        else:
            assert arr.shape == (14,) and arr.dtype == np.float32 and arr.tolist() == obs_rec["state"]
        assert obs_rec["hashes"][k] == meta["sha256"][k] == sha(arr)
        assert req["observation"][k] == {"shape":list(arr.shape),"dtype":arr.dtype.str,"sha256":sha(arr)}
    if not is_harness:
        assert req["author_image_sha256"] == meta["sha256"]["image"]
        assert req["author_state_sha256"] == meta["sha256"]["state"]
    tensors = torch.load(local(p/"policy.pt"),map_location="cpu",weights_only=True)
    for name,t in tensors.items():
        assert sha(t) == meta["sha256"][name], ("tensor digest", plan, name)
    if route_checker is not None:
        route_checker(meta, tensors, plan)
    assert tensors["noise"].dtype == torch.float32 and torch.equal(tensors["noise"],NOISE)
    assert tensors["image"].shape == (3,384,320) and tensors["image"].dtype == torch.bfloat16
    assert torch.equal(packed(obs),tensors["image"]), ("raw to packed RGB", plan)
    assert torch.equal(tensors["state"],torch.from_numpy(obs["state"]))
    normalized = NORM["state"].forward(tensors["state"])
    assert normalized.tolist() == meta["proprio"] and torch.equal(normalized,tensors["proprio"].reshape(-1))
    mask = tensors["context_mask"]
    assert mask.dtype == torch.bool and mask.shape == (1,128) and mask.any()
    token_ids,valid_mask = tokenizer()([meta["prompt"]],return_mask=True,add_special_tokens=True)
    assert torch.equal(valid_mask.bool(),mask) and torch.equal(token_ids,tensors["token_ids"])
    assert meta["mask"] == mask[0].tolist() and tensors["token_ids"][mask].tolist() == meta["valid_token_ids"]
    assert tensors["context"].shape == (1,128,4096) and torch.count_nonzero(tensors["context"][~mask]) == 0
    packet = np.load(local(p/"packet.npy"),allow_pickle=False)
    assert packet.shape == (32,14) and np.isfinite(packet).all() and packet.dtype == np.float32
    assert req["packet_sha256"] == sha(packet) == meta["sha256"]["actions"]
    assert torch.equal(NORM["action"].backward(tensors["normalized_actions"].float())[0],tensors["actions"])
    for j,c in enumerate(controls[start:start+24]):
        assert packet[j].tolist() == c["qpos"], ("packet to command", start+j)
    return dict(plan=plan,step=start,folder=str(p),observation=obs_rec["hashes"],camera=obs_rec["camera_sha256"],
                sha256=meta["sha256"],calls=meta["calls"],slots=meta["slots"],state=obs_rec["state"],
                prompt=meta["prompt"],valid_tokens=meta["valid_token_ids"],queue_ms=req["queue_ms"],
                peak_bytes=meta["peak_bytes"],peak_reserved_bytes=meta["peak_reserved_bytes"],
                predict_ms=req["predict_ms"],request_ns=req["request_ns"],finish_ns=req["finish_ns"])


def verify_episode(path, is_harness, *, route_checker=None):
    path = local(path)
    result = read(path)
    d = path.parent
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
    required = "candidate expert_setup expert_play expert_end rollout_setup rollout_ready native_terminal closed".split()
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


def delta(a,b):
    a,b = np.asarray(a),np.asarray(b)
    if a.shape != b.shape:
        return {"shapes":[list(a.shape),list(b.shape)]}
    err=np.abs(a.astype(np.float64)-b.astype(np.float64))
    detail={}
    if err.any():
        idx=np.unravel_index(np.argmax(err>0),err.shape)
        detail=dict(first_index=list(map(int,idx)),first_native=a[idx].item(),first_other=b[idx].item())
    return {**detail,"mae":float(err.mean()),"max_abs":float(err.max()),"changed":int(np.count_nonzero(err)),
            "total":err.size,"fraction":float(np.count_nonzero(err)/err.size)}


def nested_first(a,b,field):
    if type(a)==type(b) and isinstance(a,dict) and a.keys()==b.keys():
        for k in a:
            if a[k]!=b[k]:
                return nested_first(a[k],b[k],field+"."+k)
    if type(a)==type(b) and isinstance(a,list):
        for i,(u,v) in enumerate(zip(a,b)):
            if u!=v:
                return nested_first(u,v,f"{field}[{i}]")
    return dict(nested_field=field,first_native=a,first_other=b)


def compare(left, right):
    a,sim_a,scene_a = left
    b,sim_b,scene_b = right
    changes = []
    def mark(k,field,u,v,detail=None):
        if u != v:
            changes.append({"step_before":k,"field":field,"native":u,"other":v,**(detail or {})})
    for field in ("task","setting","seed","step_limit","expert_info","scene_sha256","instruction"):
        detail = {}
        if field=="scene_sha256" and scene_a[field]!=scene_b[field]:
            detail=nested_first(scene_a["scene"],scene_b["scene"],"scene")
        mark(0,field,scene_a[field],scene_b[field],detail)
    for k,(s,t) in enumerate(zip(sim_a,sim_b)):
        if k%24 == 0:
            p,q = a["plans"][k//24], b["plans"][k//24]
            for field in ("step","camera","prompt","valid_tokens"):
                mark(k,field,p[field],q[field])
            fields=(*VIEWS, "state","image","proprio","token_ids","context_mask","context",
                    "noise","first_frame_latents","normalized_actions","actions")
            for f in fields:
                u,v = p["sha256"][f], q["sha256"][f]
                if u == v:
                    continue
                def array(r):
                    path = local(r["folder"])
                    if f in VIEWS:
                        with np.load(path/"obs.npz",allow_pickle=False) as data:
                            return data[f]
                    return torch.load(path/"policy.pt",map_location="cpu",weights_only=True)[f].float().numpy()
                mark(k,f,u,v,delta(array(p),array(q)))
        for f in ("before","qpos","after","articulation_qpos"):
            if s[f] != t[f]:
                mark(k,f,sha(s[f]),sha(t[f]),delta(s[f],t[f]))
        for f in ("done","success"):
            mark(k,f,s[f],t[f])
    for field in ("steps","plans","success","termination"):
        mark(min(len(sim_a),len(sim_b)),"terminal."+field,a["result"][field],b["result"][field])
    first={}
    for row in changes:
        first.setdefault(row["field"],row)
    return {"exact":not changes,"first_difference":changes[0] if changes else None,
            "first_by_field":first, "differences":len(changes), "changes":changes,
            "same_task_seed_instruction": all(a["result"][k] == b["result"][k] for k in ("task","setting","seed","instruction")),
            "same_noise":all(p["sha256"]["noise"] == sha(NOISE) for p in a["plans"]+b["plans"]),
            "same_terminal":all(a["result"][k]==b["result"][k] for k in ("success","termination","steps","plans"))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    other=parser.add_mutually_exclusive_group(required=True)
    other.add_argument("--harness", type=Path)
    other.add_argument("--repeat-native", type=Path)
    parser.add_argument("--out",type=Path, required=True)
    args=parser.parse_args()
    out=local(args.out)
    d={"run_id":RID,"valid":False,"native_path":str(local(args.native)),
       "other_path":str(local(args.harness or args.repeat_native)),
       "source_sha256":sha(Path(__file__).read_bytes())}
    try:
        left=verify_episode(args.native,False)
        right=verify_episode(args.harness or args.repeat_native, bool(args.harness))
        assert left[0]["result"]["record_dir"] != right[0]["result"]["record_dir"]
        cmp=compare(left,right)
        d.update(native=left[0], comparison=cmp, exact=cmp["exact"], first_difference=cmp["first_difference"],
                 feedback_observed=right[0]["feedback_observed"],valid=True)
        d["harness" if args.harness else "repeat_native"]=right[0]
        print(json.dumps({k:d[k] for k in ("valid","exact","feedback_observed","first_difference")},ensure_ascii=False))
    except BaseException as e:
        import traceback
        d.update(error=repr(e),traceback=traceback.format_exc())
        raise
    finally:
        out.parent.mkdir(parents=True,exist_ok=True)
        temp=out.with_name(out.name+f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        temp.replace(out)


if __name__=="__main__":
    main()
