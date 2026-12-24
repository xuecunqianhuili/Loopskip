"""FullEval. Local inputs and frozen EMA models only. No simulator and no queue submissions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from contextlib import ExitStack
from unittest.mock import patch

BASE = Path("/home/jmguo/code/LooSkip")
D = BASE / "data/prepared/libero"
WAN = BASE / "checkpoints/Wan2.1-T2V-1.3B"
LONG = BASE / "experiments/2026-12-15/05-ten-hour"
MODELS = {
    32: (LONG / "checkpoints/ema_4340.pt", LONG / "outputs/router/joint.pt"),
    8: (BASE / "outputs/wam_libero/h8_e8_stage1_skip7/final.pt",
        BASE / "outputs/wam_libero/h8_e8_stage2_routers/joint.pt"),
}
# Historical R01 development frames, one per suite.
IDS = [2001, 60037, 122667, 173634]
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(BASE / "third_git/LoopedWAM/scripts"))
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import anyio
import numpy as np
import torch
from loopskip.wam import batched, eval_libero as ev, policy as module
from loopskip.wam.harness import WAMServer
from loopskip.wam.model import ACTION_GEAR_SLOTS, VIDEO_FAST_SLOTS, VIDEO_FULL_SLOTS
from loopedwam.data.windows import Windows
from loopedwam.data.text import prompt_path
from precompute_latents import decode_at


def sha(x):
    return hashlib.sha256(x).hexdigest()


def examples(ids):
    data = Windows(D)
    ts = np.load(D / "windows.npz")["timestamps"]
    episodes = json.loads((D / "episodes.json").read_text())
    rows = {}
    for i in ids:
        ep = episodes[int(data.episode_of[i])]
        pix = []
        for source in ep["videos"].values():
            frame = decode_at(BASE / source["path"], [source["from_timestamp"] + float(ts[i])])[0]
            pix.append((frame * 255).round().byte().permute(1, 2, 0).contiguous().numpy())
        assert len(pix) == 2
        state = data.states[i].numpy()
        prev = data.states[max(i - 1, int(data.ep_start[i]))].numpy()
        contact = float(np.linalg.norm(state[-2:] - prev[-2:]))
        prompt = data.prompt(i)
        assert prompt_path(D / "text", prompt).is_file()
        task = prompt.removeprefix(module.DEFAULT_PROMPT.format(task=""))
        assert module.DEFAULT_PROMPT.format(task=task) == prompt
        rows[i] = dict(inputs=(ev.format_views(pix), state, task, contact), pix=pix,
                       source=dict(idx=i, suite=ep["suite"], task=task, state=state.tolist(),
                                   delta=contact, image=sha(b"".join(x.tobytes() for x in pix))))
    return rows


def student(h):
    checkpoint, router = MODELS[h]
    p = module.WAMSkipPolicy(str(checkpoint), str(D / "dataset_stats.json"),
        str(WAN / "Wan2.1_VAE.pth"), str(WAN), mode="router", router_path=str(router),
        video_mode="auto", epsilon=(.08, .16), video_threshold=.12, decision_mode="error_threshold",
        steps=2, seed=42, fixed_noise=True, device="cuda:0", text_cache=str(D / "text"))
    assert (p.action_horizon, p.exec_prefix) == (h, 10 if h == 32 else 8)
    assert p.payload["ema_trainable"] and p.router.family == "joint"
    assert p.video_gate is not None and p.model.enable_fast_video
    return p


def execute(p, feed, ids, force=False):
    """Observe native operations. Forced fixtures additionally test mixed bypasses."""
    m = p.model
    g = torch.Generator(device="cpu").manual_seed(42)
    noise = torch.randn((1, p.action_horizon, 7), generator=g)
    inputs = [feed[i]["inputs"] for i in ids]
    observed = {"vae": [], "prefills": {}, "slots": [], "risk": {}, "gate": [],
                "noise_sha256": sha(noise.numpy().tobytes())}
    norm = []
    group = {}
    kv_ok = []
    encode = m.parent.encode_image
    prefill = m.prefill
    prelude = m.forward_prelude_slot0
    run = m._run_slot
    choose = p.router.select_gear
    risk = p.router.forward
    gate = p.video_gate.forward
    denorm = p.normalizer["action"].backward

    def image(x):
        observed["vae"].append(len(x))
        return encode(x)

    def video(x):
        y = gate(x)
        if force:
            y = torch.ones_like(y)
            y[ids.index(IDS[0])] = 0
        observed["gate"] = y.float().tolist()
        return y

    def visual(sample, video_mode="full30", **kwargs):
        result = prefill(sample, video_mode=video_mode, **kwargs)
        required = list(VIDEO_FAST_SLOTS if video_mode == "fast12" else VIDEO_FULL_SLOTS)
        for seq in result[2:4]:
            assert [j for j, x in enumerate(seq) if x is not None] == required
        assert video_mode not in observed["prefills"]
        observed["prefills"][video_mode] = dict(batch=len(result[0]), slots=required)
        observed["risk"][video_mode] = []
        group.update(mode=video_mode, cache=result[2:4], round=0, route=None)
        return result

    def begin(z, *args, **kwargs):
        if not group["round"]:
            assert torch.equal(z.cpu(), noise.expand_as(z.cpu()))
        group["round"] += 1
        return prelude(z, *args, **kwargs)

    def scores(features):
        err, logits = risk(features)
        group["errors"] = err.float().tolist()
        return err, logits

    def router(features, tau, **kwargs):
        gears = choose(features, tau, **kwargs)
        if force:
            fixtures = {IDS[0]:(0,1),IDS[1]:(3,6),IDS[2]:(4,1),IDS[3]:(0,1)}
            selected=[i for i in ids if (i==IDS[0])==(group["mode"]=="fast12")]
            gears = gears.new_tensor([fixtures[i][group["round"]-1] for i in selected])
        group["route"] = gears.tolist()
        threshold = p.epsilon[0] + tau.float() * (p.epsilon[1] - p.epsilon[0])
        observed["risk"][group["mode"]].append(dict(step=group["round"],
            gears=group["route"], errors=group["errors"], threshold=threshold.tolist()))
        return gears

    def slot(mot, index, s, x, freqs, tmod, cm, keys, vals, *args, **kwargs):
        assert mot.virtual_schedule()[s][1] == index
        assert keys[s] is not None and vals[s] is not None and len(keys[s]) == len(vals[s]) == len(x)
        observed["slots"].append([group["mode"], group["round"], s, index, len(x)])
        return run(mot, index, s, x, freqs, tmod, cm, keys, vals, *args, **kwargs)

    tail = m.forward_gear_tail
    def check_tail(x, tmod, cond, cache, *, gear, **kwargs):
        select = [i for i, label in enumerate(group["route"]) if label == gear]
        assert len(x) == len(select)
        for ref, actual in zip(group["cache"], cache[:2]):
            for s in ACTION_GEAR_SLOTS[gear][1:]:
                if actual[s] is not ref[s]:
                    a = actual[s]
                    kv_ok.append((a == ref[s].index_select(0, torch.tensor(select, device=a.device))).all())
                else:
                    assert len(x) == len(ref[s])
        return tail(x, tmod, cond, cache, gear=gear, **kwargs)

    def backward(z):
        norm.append(z.detach().float().cpu().numpy().copy())
        return denorm(z)

    with ExitStack() as stack:
        for obj, name, fn in [
            (m.parent, "encode_image", image), (p.video_gate, "forward", video),
            (m, "prefill", visual), (m, "forward_prelude_slot0", begin),
            (m, "forward_gear_tail", check_tail), (m, "_run_slot", slot),
            (p.router, "forward", scores), (p.router, "select_gear", router),
            (p.normalizer["action"], "backward", backward)]:
            stack.enter_context(patch.object(obj, name, fn))
        out = batched.predict_many(p, inputs)
    assert len(norm) == 1 and len(out) == len(norm[0]) == len(ids)
    assert observed["vae"] == [len(ids)] and len(observed["gate"]) == len(ids)
    if kv_ok:
        assert torch.stack(kv_ok).all().item()
    observed["gathered_tensors_checked"] = len(kv_ok)
    positions = {}
    rows = {}
    for i, key in enumerate(ids):
        raw, log = out[i]
        assert np.isfinite(raw).all() and log["video_gate_used"]
        cmd = ev.to_libero_actions(raw)
        assert np.array_equal(raw[:, :6], cmd[:, :6])
        assert np.array_equal(np.sign(.5 - raw[:, -1]), cmd[:, -1])
        mode = log["video_mode"]
        score = observed["gate"][i]
        assert mode == ("fast12" if score <= p.video_threshold else "full30")
        ix = positions.get(mode, 0)
        positions[mode] = ix + 1
        route = observed["risk"][mode]
        assert len(route) == 2 and [r["gears"][ix] for r in route] == log["action_gears"]
        assert sum(len(ACTION_GEAR_SLOTS[g]) for g in log["action_gears"]) == log["total_action_blocks"]
        scores = [dict(errors=r["errors"][ix], threshold=r["threshold"][ix]) for r in route]
        rows[key] = dict(norm=norm[0][i], raw=raw, cmd=cmd, video=mode, gate=score,
                         gears=log["action_gears"], scores=scores, correction=log["correction"])
        should = getattr(p,'adapter',None) is not None and mode=="full30" and log["action_gears"][1]!=6
        assert log['correction']['active']==should
    assert all(observed["prefills"][k]["batch"] == len(ids2)
               for k, ids2 in batched.groups([a["video"] for a in rows.values()]))
    assert sum(x[-1] for x in observed["slots"]) == sum(log["total_action_blocks"] for raw, log in out)
    # Every actual per-group call, its order, physical block, batch shape and K/V.
    expected = []
    for mode, risks in observed['risk'].items():
        for step, state in enumerate(risks,1):
            expected.append([mode,step,0,0,len(state['gears'])])
            for gear,sel in batched.groups(state['gears']):
                for slot in ACTION_GEAR_SLOTS[gear][1:]:
                    phys=slot if slot<3 else slot-18 if slot>=27 else 3+(slot-3)%6
                    expected.append([mode,step,slot,phys,len(sel)])
    assert expected==observed['slots']
    return rows, observed


def compare(base, other, e):
    records = {}
    for k, b in other.items():
        a = base[k]
        err = {key:float(np.abs(a[key] - b[key]).max()) for key in ("norm", "raw", "cmd")}
        records[k] = dict(**err, prefix_cmd=float(np.abs(a["cmd"][:e] - b["cmd"][:e]).max()),
            grip_flips=np.flatnonzero(a["cmd"][:, -1] != b["cmd"][:, -1]).tolist(),
            route_changed=(a["video"], a["gears"]) != (b["video"], b["gears"]))
    return dict(windows=records, max_abs={k:max(r[k] for r in records.values())
            for k in ("norm", "raw", "cmd", "prefix_cmd")},
            grip_flips=sum(len(r["grip_flips"]) for r in records.values()),
            route_changes=sum(r["route_changed"] for r in records.values()))


async def queues(p, feed, cap):
    """Run actual WAMServer callbacks in memory, with an early stop and session ID reuse."""
    srv = WAMServer(p, False, cap, 500)
    e, h = p.exec_prefix, p.action_horizon
    records = {}
    real_record = srv._record
    def record(obs, trace, raw, telemetry):
        output = real_record(obs, trace, raw, telemetry)
        records.setdefault(id(trace), []).append(dict(cmd=output["actions"].copy(),
            call=srv.calls, batch=telemetry.get("inference_batch", 1), delta=obs["contact_delta"]))
        return output
    srv._record = record

    class Session:
        def __init__(self, sid, idx, ep):
            self.session_id = sid
            self.episode_id = str(ep)
            self.ep = ep
            self.idx = idx
            self.sent = []

        async def begin(self):
            task = dict(suite="libero_spatial", task_id=0, episode_idx=self.ep)
            await srv.on_episode_start(dict(task=task), self)
            self.trace = srv.traces[srv.sessions[self.session_id]]
            assert not self.trace and self.session_id not in srv._chunk_buffers

        async def tick(self):
            i = len(self.sent)
            self.step = i
            obs = dict(physical_step=i)
            if i % e == 0:
                item = feed[self.idx]
                _, state, text, delta = item["inputs"]
                a, b = item["pix"]
                obs.update(images=dict(agentview=a, wrist=b), states=state, task_description=text,
                           contact_delta=delta if i else 0.)
            await srv.on_observation(obs, self)
            assert len(self.sent) == i + 1

        async def send_action(self, result):
            self.sent.append(result["actions"].copy())

        async def close(self):
            await srv.on_episode_end({}, self)
            assert self.session_id not in srv._chunk_buffers

    a, b, c = Session("A", IDS[0], 0), Session("B", IDS[1], 1), Session("A", IDS[0], 2)
    async def both(x, y):
        async with anyio.create_task_group() as g:
            g.start_soon(x.tick)
            g.start_soon(y.tick)

    async with anyio.create_task_group() as tg:
        await srv.on_serve_start(tg)
        await a.begin()
        if cap > 1:
            await b.begin()
            await both(a, b)
        else:
            await a.tick()
        await a.tick()
        await a.tick()
        assert not srv._chunk_buffers["A"].empty
        await a.close()
        await c.begin()
        if cap > 1:
            for _ in range(e - 1): await b.tick()
            await both(b, c)
            for _ in range(e - 1):
                await c.tick()
                await b.tick()
            await b.close()
            sessions = [a, b, c]
        else:
            for _ in range(e + 2): await c.tick()
            sessions = [a, c]
        await c.close()
        tg.cancel_scope.cancel()
    assert not srv._chunk_buffers
    result = {}
    for s in sessions:
        trace = records[id(s.trace)]
        starts = [z["physical_step"] for z in s.trace]
        assert starts == list(range(0, len(s.sent), e))
        assert all(row["cmd"].shape == (h, 7) for row in trace)
        assert trace[0]["delta"] == 0.
        expected = np.concatenate([r["cmd"][:e] for r in trace])[:len(s.sent)]
        assert np.array_equal(expected, s.sent)
        result[s.episode_id] = dict(sid=s.session_id, sent=len(s.sent), replans=starts,
            batches=[r["batch"] for r in trace], calls=[r["call"] for r in trace],
            contact=[r["delta"] for r in trace], routes=[t["action_gears"] for t in s.trace],
            video=[t["video_mode"] for t in s.trace])
    delta = float(np.abs(np.subtract(a.sent, c.sent[:3])).max())
    if cap == 1: assert delta == 0
    return dict(episodes=result, restart_max=delta, buffer_exact=True, calls=srv.calls, requests=srv.requests)


def plain(row):
    return {k:v.tolist() if isinstance(v, np.ndarray) else v for k,v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=int, required=True, choices=(8,32))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-only", action="store_true", help="decode the demo frames on CPU, no model")
    parser.add_argument("--graph", action="store_true", help="also compare native B1 CUDA graphs")
    args = parser.parse_args()
    if sys.flags.optimize: raise RuntimeError("Requires assertions")
    feed = examples(IDS)
    provenance = [x["source"] for x in feed.values()]
    if args.data_only:
        print(json.dumps(provenance))
        return
    if not args.out or args.out.exists():
        parser.error("Choose a new --out JSON file")
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    from mapping import ref
    assert dev==ref[int(os.environ['R03_GPU'])]['visible']
    assert args.student==32
    os.environ["WAM_EVAL_GRAPHS"] = "0"
    torch.cuda.set_device(0)
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==dev
    p = student(args.student)
    assert p.payload['step']==4340 and p.identity=='15bd96a62c456c2cf3507b6d8d8978d2'
    assert all(x.dtype==torch.float32 for m in (p.model.student_action,p.router,p.video_gate) for x in m.parameters())
    print("Loaded", p.identity, p.action_horizon, p.exec_prefix, flush=True)
    results = dict(student=args.student, checkpoint=str(MODELS[args.student][0]),
        router=str(MODELS[args.student][1]), identity=p.identity, ema=True,
        gpu=dev, model=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        compact_kv=p.model.compact_kv, batched=batched.__file__, policy=module.__file__,
        H=p.action_horizon, E=p.exec_prefix, N=p.steps, seed=p.seed, examples=provenance,
        epsilon=p.epsilon, video_threshold=p.video_threshold, observations={}, comparisons={})
    from loopskip.wam.compensation import Adapter,attach
    frozen=Path(__file__).resolve().parent/'training'/'adapter.pt'
    native,reference=execute(p,feed,IDS)
    fixture,fixture_obs=execute(p,feed,IDS,force=True)
    p.adapter=Adapter().cuda().requires_grad_(False).eval()
    zero,zero_obs=execute(p,feed,IDS)
    comparison=compare(native,zero,p.exec_prefix)
    assert comparison['max_abs']['norm']==0 and comparison['route_changes']==0
    assert zero_obs['slots']==reference['slots']
    results['comparisons']['zero_init']=comparison
    results['observations']['zero_init']=zero_obs
    attach(p,frozen)
    results['adapter_sha256']=sha(frozen.read_bytes())
    assert all(x.dtype==torch.float32 and not x.requires_grad for x in p.adapter.parameters())
    mixed,mixed_obs=execute(p,feed,IDS,force=True)
    mixed_rev,_=execute(p,feed,list(reversed(IDS)),force=True)
    assert mixed_obs['slots']==fixture_obs['slots'] and mixed_obs['gathered_tensors_checked']>0
    results['observations']['forced_mixed']=mixed_obs
    results['comparisons']['forced_reverse']=compare(mixed,mixed_rev,p.exec_prefix)
    assert results['comparisons']['forced_reverse']['max_abs']['cmd']<1e-4
    assert mixed[IDS[0]]['video']=='fast12' and mixed[IDS[1]]['gears'][1]==6
    for key in IDS:
        assert np.array_equal(fixture[key]['norm'][10:],mixed[key]['norm'][10:])
        if key in IDS[:2]:
            assert not mixed[key]['correction']['active']
            assert np.array_equal(fixture[key]['norm'],mixed[key]['norm'])
        else:
            assert mixed[key]['correction']['group_size']==2
    results['bypass']={k:dict(video=a['video'],gears=a['gears'],correction=a['correction']) for k,a in mixed.items()}
    single = {}
    for idx in IDS:
        rows, obs = execute(p, feed, [idx])
        single.update(rows)
        results["observations"][f"single_{idx}"] = obs
    results["single"] = {i:plain(row) for i,row in single.items()}
    batch = {}
    for name, ids in [("batch", IDS), ("reverse", list(reversed(IDS)))]:
        rows, obs = execute(p, feed, ids)
        batch[name] = rows
        results["observations"][name] = obs
        results[name] = {i:plain(row) for i,row in rows.items()}
        results["comparisons"]["single_" + name] = compare(single, rows, p.exec_prefix)
    results["comparisons"]["batch_reverse"] = compare(batch["batch"], batch["reverse"], p.exec_prefix)
    assert len({x["noise_sha256"] for x in results["observations"].values()}) == 1
    assert results["comparisons"]["batch_reverse"]["max_abs"]["cmd"]<1e-4
    assert results["observations"]["batch"]["slots"]==reference["slots"]
    assert results["observations"]["batch"]["risk"]==reference["risk"]
    for i in IDS:
        assert np.array_equal(native[i]['norm'][10:],batch['batch'][i]['norm'][10:])
    results['comparisons']['same_inputs']=compare(native,batch['batch'],p.exec_prefix)
    assert results['comparisons']['same_inputs']['route_changes']==0
    print("Comparisons", json.dumps(results["comparisons"]), flush=True)
    results["queues"] = {str(cap):anyio.run(queues, p, feed, cap) for cap in (4,)}
    results["peak_torch_MiB"] = torch.cuda.max_memory_allocated(0) / 1048576
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(json.dumps(dict(out=str(args.out.resolve()), queues=results["queues"],
        paths={i:[x["video"],x["gears"]] for i,x in single.items()},
        graph_B1=results.get("graph_B1"), peak_torch_MiB=results["peak_torch_MiB"])), flush=True)


if __name__ == "__main__":
    main()

