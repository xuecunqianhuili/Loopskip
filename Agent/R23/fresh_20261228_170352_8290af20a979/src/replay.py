"""R23 training-only deterministic prefix test and single-transaction forks.

Every policy query goes through R23Server. The prefix check only plays saved
control commands, requests no policy, has no success metric and never supplies
a label. The independent 42 branch must also reproduce the parent's full run.
All policy rollouts use fresh processes and separate harness eval IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading

import numpy as np

W = Path(os.environ["WORK"]).resolve()
RID = os.environ["RUN_ID"]
SCRIPT = Path(__file__).resolve()
if SCRIPT != W / "src/replay.py" or RID != "R23_" + W.name.removeprefix("fresh_"):
    raise RuntimeError("Wrong replay workspace")
POLICY = "TrainingFork"
PROTOCOL = W / "plans/protocol.json"
BUDGETS = (42,39,45)


def path(p):
    p = Path(p)
    if not p.is_absolute() or W not in p.resolve().parents:
        raise ValueError(f"Expected absolute path under WORK: {p}")
    return p.resolve()


def load(p):
    return json.loads(path(p).read_text())


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(path(p).read_bytes())


def save(p, value):
    p = path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("xb") as f:
        f.write(encode(value)+b"\n")


def signature():
    names = ["src/"+n+".py" for n in ("sim","sim_render","replay","hbridge","router",
                                         "policy_r23","policy_routes","policy_t5")]
    names += ["plans/protocol.json","plans/harness.json","plans/policy.sha256","plans/wan.sha256"]
    return {name:digest(W/name) for name in names}


def validate(row):
    protocol = load(PROTOCOL)
    stream = protocol["streams"]
    i = stream["task_order"].index(row["task"])
    j = stream["setting_order"].index(row["setting"])
    lower = stream["training"] + 10000*(2*i+j)
    if (protocol["run_id"] != RID or row["run_id"] != RID or
        not lower <= int(row["seed"]) < lower+10000 or
        row.get("split","train") not in {"train","training"} or
        not row["instruction"].strip() or not row["key"]):
        raise ValueError("Only accepted training-stream manifests are permitted")


def read_manifest(p):
    raw = path(p).read_text()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = [json.loads(line) for line in raw.splitlines() if line]
    if isinstance(obj,dict):
        if obj.get("run_id",RID) != RID:
            raise ValueError("Wrong run")
        obj = obj["rows"] if "rows" in obj else [obj]
    if not obj or len({row["key"] for row in obj}) != len(obj) or len({row["seed"] for row in obj}) != len(obj):
        raise ValueError("Empty or duplicate parents")
    for row in obj:
        validate(row)
    return obj


class Divergence(RuntimeError):
    pass


def fail(context, step, field, expected, actual):
    data = dict(run_id=RID, key=context["key"], branch=context["branch"],step=step,
                field=field,expected=expected,actual=actual)
    p = path(context["mismatch"])
    if not p.exists():
        save(p, data)
    raise Divergence(encode(data).decode())


def fingerprints(ep,obs=None,control=None):
    """Read-only fingerprints of the environment, action and random generators."""
    import torch
    import sim
    env = ep.env
    physical = env.scene.physx_system.pack()
    arts = env.scene.get_all_articulations()
    g = torch.Generator(device="cpu").manual_seed(42)
    model_rng_before = sha(g.get_state().numpy().tobytes())
    noise = torch.randn((1,32,14),dtype=torch.float32,generator=g)
    state = dict(step=int(env.take_action_cnt),step_limit=int(env.step_lim),
        remaining=int(env.step_lim-env.take_action_cnt),instruction=str(env.get_instruction()),
        success=bool(env.eval_success),stage_success=bool(env.stage_success_tag),
        qpos=sim._sha(sim._state(env)), scene=sim._sha(sim._scene(env)),
        # The packed physics state includes velocity and articulation state.
        dynamics=sha(physical), articulations=[dict(qpos=sim._sha(a.get_qpos()),
            qvel=sim._sha(a.get_qvel()),qf=sim._sha(a.get_qf())) for a in arts],
        python_rng=sim._sha(random.getstate()),numpy_rng=sim._sha(np.random.get_state()),
        torch_rng=sha(torch.get_rng_state().numpy().tobytes()),
        cuda_rng=sha(torch.cuda.get_rng_state().cpu().numpy().tobytes()),
        model_generator_before=model_rng_before,noise=sha(noise.numpy().tobytes()),
        model_generator_after=sha(g.get_state().numpy().tobytes()))
    if obs is not None:
        state.update(cameras=sim._sha(env.cameras.get_config()),
                     head=sim._sha(obs["head"]),left=sim._sha(obs["left"]),
                     right=sim._sha(obs["right"]),state=sim._sha(obs["state"]))
    if control is not None:
        state.update(command=sim._sha(control))
    return state


def snapshot(ep, folder, kind, obs=None, command=None):
    entry = fingerprints(ep,obs,command)
    name = f"{entry['step']:05d}_{kind}.json"
    save(folder/"prefix"/name,entry)
    return name,entry


def differences(reference,name,actual):
    expected = load(reference/"prefix"/name)
    return [dict(step=actual["step"],event=name,field=k,expected=expected.get(k),actual=actual.get(k))
            for k in list(expected)+sorted(set(actual)-set(expected)) if expected.get(k)!=actual.get(k)]


def _ensure_same(ctx, name, actual):
    for d in differences(path(ctx["reference"]),name,actual):
        fail(ctx,d["step"],d["event"]+"."+d["field"],d["expected"],d["actual"])


def _control(reference,step):
    p = reference/"plans"/f"{step//24:04d}"/"packet.npy"
    commands = np.load(p, allow_pickle=False)
    if commands.shape != (32,14) or not np.isfinite(commands).all():
        raise RuntimeError("Invalid recorded packet")
    return commands[step%24].copy()


class VerifiedEpisode:
    def __init__(self,row,record_dir):
        from sim import env_factory,Rejected
        validate(row)
        self.ctx = row["fork"]
        self.folder = path(record_dir)
        self.branch = self.ctx["branch"]
        self.boundary = 24*self.ctx["plan"]
        try:
            self.episode = env_factory(row, self.folder)
        except Rejected as exc:
            # A newly rejected candidate that previously passed is not a
            # different parent. Record the failure under the same seed.
            fail(self.ctx,0,"native_check","accepted",str(exc))
        self.instruction = self.episode.instruction
        self.n = 0

    def obs(self):
        obs = self.episode.obs()
        if self.n <= self.boundary or self.branch in {0,42}:
            name,data = snapshot(self.episode,self.folder,"obs",obs=obs)
            if self.branch:
                _ensure_same(self.ctx,name,data)
        return obs

    def step(self,qpos):
        # Prefix commands must be byte identical. Send the control from the
        # parent after also checking the new server produced that same command.
        if self.branch and (self.n < self.boundary or self.branch == 42):
            recorded = _control(path(self.ctx["reference"]),self.n)
            if recorded.dtype != qpos.dtype or recorded.tobytes() != qpos.tobytes():
                fail(self.ctx,self.n,"prefix.command",sha(recorded.tobytes()),sha(qpos.tobytes()))
            qpos = recorded
        done = self.episode.step(qpos)
        self.n += 1
        if self.n <= self.boundary or self.branch in {0,42}:
            name,data = snapshot(self.episode,self.folder,"control",command=qpos)
            if self.branch:
                _ensure_same(self.ctx,name,data)
        return done

    def result(self):
        return self.episode.result()

    def close(self):
        self.episode.close()


def diagnostic(job):
    """Replay just the recorded command prefix, even if a pixel differed early."""
    import sim
    row = job["row"]
    validate(row)
    ctx = row["fork"]
    folder = path(job["diagnostic"])
    ref = path(ctx["reference"])
    try:
        ep = sim.env_factory(row,folder)
    except sim.Rejected as exc:
        fail(ctx,0,"native_check","accepted",str(exc))
    diff, fingerprints_seen = [], []
    try:
        step = 0
        for i in range(ctx["plan"]+1):
            obs = ep.obs()
            name, actual = snapshot(ep,folder,"obs",obs=obs)
            diff.extend(differences(ref,name,actual))
            fingerprints_seen.append(actual)
            if i == ctx["plan"]:
                break
            for _ in range(24):
                cmd = _control(ref,step)
                done = ep.step(cmd)
                step += 1
                name, actual = snapshot(ep,folder,"control",command=cmd)
                diff.extend(differences(ref,name,actual))
                fingerprints_seen.append(actual)
                if done:
                    fail(ctx,step,"premature_terminal",False,True)
        if diff:
            save(folder/"differences.json",diff)
            first = diff[0]
            fail(ctx,first["step"],first["event"]+"."+first["field"],first["expected"],first["actual"])
        return dict(run_id=RID, exact=True, prefix_sha256=sha(encode(fingerprints_seen)), controls=step,
                    observations=ctx["plan"]+1, parent_dir=str(ref), diagnostic_dir=str(folder))
    finally:
        ep.close()


def check_prediction(folder,ctx,n,metadata):
    """Verify actual K/V slot calls and every model input through the fork."""
    from policy_routes import plan
    branch = ctx["branch"]
    once = branch if branch and n == ctx["plan"] else None
    decision = metadata["decision"]
    if (metadata["run_id"] != RID or decision["kind"] != "Fixed42" or
        decision["force_budget"] != once or metadata["calls"] != (once or 42) or
        tuple(map(tuple,metadata["slots"])) != plan(metadata["route"]) or
        decision["budget"] != (once or 42) or metadata["prefills"] != 1 or metadata["seed"] != 42):
        raise RuntimeError("One-query override or slot count violated")
    if not once and metadata["route"] != decision["fixed_route"]:
        raise RuntimeError("Follow-up deviated from Fixed42")
    if n <= ctx["plan"] or branch in {0,42}:
        rng = load(folder/"prefix"/f"{24*n:05d}_obs.json")
        if metadata["sha256"]["noise"] != rng["noise"]:
            fail(ctx,n*24,"model.noise",rng["noise"],metadata["sha256"]["noise"])
        if branch:
            ref = load(path(ctx["reference"])/"plans"/f"{n:04d}"/"policy.json")
            for key in ("prompt","instruction","valid_token_ids","mask","proprio","d","seed"):
                if ref[key] != metadata[key]:
                    fail(ctx,n*24,"model."+key,ref[key],metadata[key])
            for key in ("U","gate","gate_score","fixed_route"):
                if ref["decision"][key] != decision[key]:
                    fail(ctx,n*24,"selector."+key,ref["decision"][key],decision[key])
            for k, expected in ref["sha256"].items():
                if k in ("actions","normalized_actions") and once in (39,45):
                    continue
                if metadata["sha256"].get(k)!=expected:
                    fail(ctx,n*24,"model."+k,expected,metadata["sha256"].get(k))


def serve(fixed,ready):
    import hbridge
    from policy_r23 import Policy
    from router import load_router
    fixed = path(fixed)
    ready = path(ready)
    controller = load_router(fixed)
    if controller.kind != "Fixed42":
        raise ValueError("Training forks require the frozen 42 controller")
    policy = Policy(router=controller,action_loops=4,steps=2)
    gate = threading.Lock()
    seal = dict(run_id=RID,fixed=str(fixed),fixed_sha256=digest(fixed),sources=signature())
    save(ready.with_suffix(".seal.json"),seal)
    def predict(obs,instruction,record_dir):
        loc = path(record_dir)
        folder,n = loc.parent.parent,int(loc.name)
        row = load(folder/"input.json")
        validate(row)
        ctx = row["fork"]
        if ctx["seal"] != seal or ctx["branch"] not in (0,*BUDGETS) or ctx["key"] != row["key"]:
            raise RuntimeError("Training request signature changed")
        with gate:
            if controller.force_budget is not None:
                raise RuntimeError("Stale intervention")
            if ctx["branch"] and n == ctx["plan"]:
                controller.force_budget = ctx["branch"]
            try:
                packet,meta = policy.predict(obs,instruction,record_dir=loc)
                if controller.force_budget is not None:
                    raise RuntimeError("Override was not consumed")
                check_prediction(folder,ctx,n,meta)
                return packet,meta
            finally:
                controller.force_budget = None
    hbridge.serve(predict,ready,policy=POLICY)


def child(job_path,signature_value):
    if digest(job_path)!=signature_value:
        raise RuntimeError("Training job changed")
    job = load(job_path)
    ctx = job["row"]["fork"]
    if ctx["seal"]["sources"] != signature() or job["run_id"] != RID:
        raise RuntimeError("Source or protocol changed")
    if ctx["branch"] == "diagnostic":
        result = diagnostic(job)
    else:
        import hbridge
        rows = hbridge.run([job["row"]],VerifiedEpisode,job["url"],job["eid"],0,1,policy=POLICY)
        if len(rows)!=1:
            raise RuntimeError("Expected one complete harness episode")
        result = rows[0]
        if result["key"] != ctx["key"] or result["eval_id"] != job["eid"] or result["run_id"] != RID:
            raise RuntimeError("Mismatched result")
    save(job_path.with_suffix(".result.json"),result)


def launch(root,index,branch,row,ready,seal,reference,fork_plan):
    eid = f"{root.name}.{index:04d}.{branch}"
    marker = root/"first_mismatch.json"
    context = dict(key=row["key"],branch=branch,reference=reference,plan=fork_plan,
                   mismatch=str(marker),seal=seal)
    job = dict(run_id=RID,row=dict(row,fork=context),url=ready["url"],eid=eid,
               diagnostic=str(root/f"{index:04d}.prefix"))
    file = root/f"{index:04d}.{branch}.job.json"
    save(file,job)
    cmd=[sys.executable,"-u",str(SCRIPT),"episode","--work",str(W),"--run-id",RID,
         "--job",str(file),"--sha256",digest(file)]
    save(file.with_suffix(".cmd.json"),cmd)
    # A new interpreter makes the renderer, cuRobo warmup and task state
    # independent, including in the non-policy diagnostic prefix check.
    result = subprocess.run(cmd,cwd=W)
    if marker.exists():
        raise Divergence("Replay diverged")
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode,cmd)
    return load(file.with_suffix(".result.json"))


def branch_record(row,result,plan,budget):
    folder = path(result["record_dir"])
    if (result["plans"] <= plan or result["steps"] <= 24*plan or
        any(row[k] != result[k] for k in ("key","task","setting","seed","instruction"))):
        raise RuntimeError("Branch did not reach the original planning boundary")
    routes = []
    total = 0
    for i in range(result["plans"]):
        loc = folder/"plans"/f"{i:04d}"
        m = load(loc/"policy.json")
        once = budget if i == plan else None
        if (m["decision"]["force_budget"] != once or m["calls"] != (once or 42)
            or m["decision"]["kind"]!="Fixed42"):
            raise RuntimeError("Missing intervention or changed follow-up")
        routes.append(m["route"])
        total += m["calls"]
    location = folder/"plans"/f"{plan:04d}"
    meta = load(location/"policy.json")
    return dict(plan_dir=str(location),success=int(result["success"]),route=meta["route"],
                calls=meta["calls"],routes=routes,cumulative_calls=total,plans=result["plans"],
                result_path=str(folder/"result.json"),eval_id=result["eval_id"],steps=result["steps"],
                intervention_controls=min(24,result["steps"]-24*plan),termination=result["termination"],
                U=meta["decision"]["U"])


def run(manifest,ready_file,eval_id,fork_plan=1):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,134}",eval_id) or fork_plan<1:
        raise ValueError("Supply a fresh eval ID and a nonempty control prefix")
    manifest = path(manifest)
    rows = read_manifest(manifest)
    ready_file = path(ready_file)
    ready,seal = load(ready_file),load(ready_file.with_suffix(".seal.json"))
    if (ready["run_id"] != RID or ready["policy"] != POLICY or seal["run_id"] != RID
        or seal["sources"] != signature() or digest(seal["fixed"]) != seal["fixed_sha256"]):
        raise ValueError("Invalid replay server seal")
    root = W/"records"/eval_id
    root.mkdir(exist_ok=False,parents=True)
    provenance = dict(run_id=RID,eval_id=eval_id,manifest=str(manifest),
                      manifest_sha256=digest(manifest),ready=str(ready_file),seal=seal,
                      candidates=len(rows),plan_idx=fork_plan)
    save(root/"inputs.json",provenance)
    labels,short = [],[]
    try:
        for i,row in enumerate(rows):
            parent = launch(root,i,0,row,ready,seal,None,fork_plan)
            ref = parent["record_dir"]
            if parent["plans"] <= fork_plan:
                short.append(dict(key=row["key"],record_dir=ref,steps=parent["steps"]))
                continue
            evidence = launch(root,i,"diagnostic",row,ready,seal,ref,fork_plan)
            if not evidence["exact"] or evidence["controls"]!=fork_plan*24:
                raise RuntimeError("Inadequate prefix evidence")
            branches = {}
            for budget in BUDGETS:
                result = launch(root,i,budget,row,ready,seal,ref,fork_plan)
                if budget == 42:
                    for k in ("success","steps","plans","termination"):
                        if result[k] != parent[k]:
                            ctx = load(path(result["record_dir"])/"input.json")["fork"]
                            fail(ctx,result["steps"],"terminal."+k,parent[k],result[k])
                branches[str(budget)] = branch_record(row,result,fork_plan,budget)
            if len({r["U"] for r in branches.values()})!=1:
                raise RuntimeError("Different proposals at a common intervention")
            labels.append(dict(run_id=RID,split="train",parent_id=row["key"],key=row["key"],
                task=row["task"],setting=row["setting"],seed=row["seed"],plan_idx=fork_plan,
                replay_verified=True,prefix_sha256=evidence["prefix_sha256"],
                diagnostic_dir=evidence["diagnostic_dir"],reference=ref,U=branches["42"]["U"],
                feature_path=str(Path(branches["42"]["plan_dir"])/"policy.pt"),branches=branches))
    except Divergence:
        report = dict(**provenance,exact=False,labels=0,short=short,
            first_mismatch=load(root/"first_mismatch.json"),discarded_pending=len(labels))
    except Exception as error:
        # A failed service or missing asset does not establish non-replayability.
        save(root/"summary.json",dict(**provenance,exact=None,labels=0,short=short,error=repr(error)))
        raise
    else:
        if labels:
            with (root/"labels.jsonl").open("xb") as f:
                for label in labels:
                    f.write(encode(label)+b"\n")
        discordant = sum(len({v["success"] for v in lab["branches"].values()})>1 for lab in labels)
        report = dict(**provenance,exact=True if labels else None,labels=len(labels),short=short,
            independent_parents=len(labels),discordant=discordant,
            labels_sha256=digest(root/"labels.jsonl") if labels else None)
    save(root/"summary.json",report)
    print("REPLAY",encode(report).decode(),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="role",required=True)
    for role in ("serve","run","episode"):
        cmd=sub.add_parser(role)
        cmd.add_argument("--work",required=True,type=Path)
        cmd.add_argument("--run-id",required=True)
        if role!="episode":
            cmd.add_argument("--ready",required=True,type=Path)
        if role=="serve":
            cmd.add_argument("--fixed",required=True,type=Path)
        if role=="run":
            cmd.add_argument("--eval-id",required=True)
            cmd.add_argument("--manifest",required=True,type=Path)
            cmd.add_argument("--fork-plan",type=int,default=1)
        if role=="episode":
            cmd.add_argument("--job",required=True,type=Path)
            cmd.add_argument("--sha256",required=True)
    args=parser.parse_args()
    if args.work.resolve()!=W or args.run_id!=RID:
        parser.error("Wrong WORK or run_id")
    if args.role=="serve":
        serve(args.fixed,args.ready)
    elif args.role=="run":
        run(args.manifest,args.ready,args.eval_id,args.fork_plan)
    else:
        child(path(args.job),args.sha256)


if __name__=="__main__":
    main()
