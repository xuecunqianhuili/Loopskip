"""R05: in-memory checks on four local frames; no rollouts or scores.

Frame loading and session callbacks derived from Agent/FullEval/precheck.py.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack
from unittest.mock import patch

BASE = Path("/home/jmguo/code/LooSkip")
D = BASE / "data/prepared/libero"
WAN = BASE / "checkpoints/Wan2.1-T2V-1.3B"
R = Path(__file__).resolve().parent
from collections import Counter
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


def student(pl):
    args = pl['argv']
    def get(opt):
        return args[args.index(opt)+1]
    assert get('--checkpoint') == pl['checkpoint'] and get('--router') == pl['router']
    assert pl['student_sha256'].startswith('e61cacd7ad90') and pl['router_sha256'].startswith('8555c50cb221')
    assert get('--mode') == 'router' and get('--video-mode') == 'auto'
    assert int(get('--steps')) == pl['N'] and int(get('--seed')) == 42
    assert list(map(float,args[args.index('--epsilon')+1:args.index('--epsilon')+3]))==[.08,.16]
    assert float(get('--video-threshold'))==.12 and '--rolling-noise' not in args
    assert pl['H']==32 and pl.get('pool_prefix',10)==10 and pl['E'] in (5,10)
    p = module.WAMSkipPolicy(pl['checkpoint'], get('--dataset-stats'), str(WAN/'Wan2.1_VAE.pth'), str(WAN),
        mode='router', router_path=pl['router'], video_mode='auto', epsilon=(.08,.16), video_threshold=.12,
        steps=pl['N'], seed=42, fixed_noise=True, device='cuda:0', text_cache=get('--text-cache'))
    assert p.identity=='b1e2b44825b941028bacb659a07b904e'
    assert (p.action_horizon,p.action_dim,p.exec_prefix,p.payload['step'])==(32,7,10,21700)
    assert p.payload['ema_trainable'] and p.router.family=='joint' and p.video_gate is not None
    assert p.model.enable_fast_video and p.router.gears.tolist()==list(range(7))
    assert all(v.dtype==torch.float32 for m in (p.model.student_action,p.router,p.video_gate) for v in m.parameters())
    return p


def execute(p,feed,ids,forced=False):
    """Observe true slot calls and z updates. Forced mode only fabricates routing decisions for coverage."""
    m = p.model
    n = p.steps
    noise = torch.randn((1,32,7),generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32)
    obs = dict(noise_sha256=sha(noise.numpy().tobytes()), forced=forced, groups={}, slots=[])
    current = {}
    checked = []
    inputs = [feed[i]['inputs'] for i in ids]
    original_video=p.video_gate.forward
    def video(x):
        y=original_video(x)
        if forced:
            y=y.clone()
            y[::2]=0
            y[1::2]=1
        obs['gate']=y.float().tolist()
        return y
    prefill=m.prefill
    def visual(sample,video_mode='full30',**kw):
        result=prefill(sample,video_mode=video_mode,**kw)
        required=list(VIDEO_FAST_SLOTS if video_mode=='fast12' else VIDEO_FULL_SLOTS)
        for seq in result[2:4]:
            assert [j for j,x in enumerate(seq) if x is not None]==required
        assert video_mode not in obs['groups']
        obs['groups'][video_mode]=dict(batch=len(result[0]),slots=required,steps=[])
        current.update(mode=video_mode,cache=result[2:4],j=0)
        return result
    scheduler=m.parent.infer_action_scheduler
    sched=scheduler.build_inference_schedule
    def grid(count,device,dtype,shift_override=None):
        assert count==n and shift_override==1.0 and dtype==torch.float32
        times,delta=sched(count,device,dtype,shift_override=shift_override)
        expected=torch.linspace(1.,0.,n+1,device=device,dtype=dtype)
        assert torch.equal(times,expected[:-1]*1000) and torch.equal(delta,expected.diff())
        current.update(times=times,deltas=delta)
        return times,delta
    tmod=m.base_tmod
    def base(tau,*,d,video_mode,native_timestep,**kw):
        j=current['j']
        assert d==1./n and video_mode==current['mode'] and j<n
        assert torch.equal(native_timestep,current['times'][j].expand_as(native_timestep))
        assert torch.equal(tau,native_timestep/1000.)
        current['tau']=tau
        return tmod(tau,d=d,video_mode=video_mode,native_timestep=native_timestep,**kw)
    begin=m.forward_prelude_slot0
    def prelude(z,*args,**kwargs):
        if current['j']==0:
            assert torch.equal(z.cpu(),noise.expand(len(z),-1,-1))
        else:
            assert torch.equal(z,current['next'])
        current.update(z=z,j=current['j']+1)
        return begin(z,*args,**kwargs)
    slot=m._run_slot
    def block(mot,index,s,x,freqs,tmod,cm,keys,vals,*args,**kw):
        assert mot.virtual_schedule()[s][1]==index==(s if s<3 else s-18 if s>=27 else 3+(s-3)%6)
        assert keys[s] is not None and vals[s] is not None and len(keys[s])==len(vals[s])==len(x)
        obs['slots'].append([current['mode'],current['j'],s,index,len(x)])
        return slot(mot,index,s,x,freqs,tmod,cm,keys,vals,*args,**kw)
    feature=batched.wam_joint_features
    def pooled(x,v,state,tau,d,contact,exec_prefix):
        assert exec_prefix==10 and x.shape[1]==32 and torch.equal(tau,current['tau']) and (d==1./n).all()
        f=feature(x,v,state,tau,d,contact,exec_prefix=exec_prefix)
        width=x.shape[-1]
        assert torch.equal(f[:,:width],x[:,:10].float().mean(1))
        assert torch.equal(f[:,width:2*width],x[:,10:].float().mean(1))
        return f
    original_risk=p.router.forward
    def risks(features):
        err,logits=original_risk(features)
        if forced:
            # Both visual groups contain two rows. Exercise a shallow gear and deepest fallback.
            err=torch.ones_like(err)
            err[0,0]=0
        current['err']=err
        return err,logits
    choose=p.router.select_gear
    def router(f,tau,**kw):
        fast=current['mode']=='fast12'
        assert kw['restrict_fast_video']==fast and kw['decision_mode']=='error_threshold'
        assert tuple(kw['epsilon'])==(.08,.16) and torch.equal(tau,current['tau'])
        selected=choose(f,tau,**kw)
        threshold=.08+tau.float()*(.16-.08)
        ok=current['err'][:,:(4 if fast else 7)]<=threshold[:,None]
        ok[:,-1]=True
        assert torch.equal(selected,ok.long().argmax(dim=1))
        current['route']=selected.tolist()
        obs['groups'][current['mode']]['steps'].append(dict(
            tau=float(tau[0]),d=1./n,delta=float(current['deltas'][current['j']-1]),
            threshold=float(threshold[0]),gears=current['route']))
        return selected
    tail=m.forward_gear_tail
    def checked_tail(x,tmod,cond,cache,*,gear,**kw):
        rows=[i for i,g in enumerate(current['route']) if g==gear]
        assert len(rows)==len(x)
        ix=torch.tensor(rows,device=x.device)
        for src,dst in zip(current['cache'],cache[:2]):
            for s in ACTION_GEAR_SLOTS[gear][1:]:
                if src[s] is not dst[s]:
                    checked.append((dst[s]==src[s].index_select(0,ix)).all())
                else:
                    assert len(src[s])==len(x)
        return tail(x,tmod,cond,cache,gear=gear,**kw)
    dispatch=batched.dispatch
    def update(model,x,tm,cond,cache,gears):
        assert gears==current['route']
        velocity=dispatch(model,x,tm,cond,cache,gears)
        current['next']=current['z']+velocity*current['deltas'][current['j']-1]
        return velocity
    denoise=batched.denoise
    def solve(*args,**kw):
        out=denoise(*args,**kw)
        assert current['j']==n and torch.equal(out[0],current['next'])
        return out
    with ExitStack() as stack:
        for obj,key,fn in [(p.video_gate,'forward',video),(m,'prefill',visual),
                (scheduler,'build_inference_schedule',grid),(m,'base_tmod',base),
                (m,'forward_prelude_slot0',prelude),(m,'_run_slot',block),
                (batched,'wam_joint_features',pooled),(p.router,'forward',risks),
                (p.router,'select_gear',router),(m,'forward_gear_tail',checked_tail),
                (batched,'dispatch',update),(batched,'denoise',solve)]:
            stack.enter_context(patch.object(obj,key,fn))
        out=batched.predict_many(p,inputs)
    assert not checked or torch.stack(checked).all().item()
    obs['gathered_tensors_checked']=len(checked)
    if forced:
        assert len(obs['groups'])==2 and checked
    actual=Counter()
    for mode,j,s,index,b in obs['slots']:
        actual[mode,j,s]+=b
    expected=Counter()
    rows={}
    for i,(raw,rec) in enumerate(out):
        mode=rec['video_mode']
        assert raw.shape==(32,7) and np.isfinite(raw).all()
        assert mode==('fast12' if obs['gate'][i]<=.12 else 'full30') and rec['video_gate_used']
        cmd=ev.to_libero_actions(raw)
        assert np.array_equal(raw[:,:6],cmd[:,:6]) and np.array_equal(np.sign(.5-raw[:,-1]),cmd[:,-1])
        idx=sum(x['video']==mode for x in rows.values())
        assert len(rec['action_gears'])==n
        assert [v['gears'][idx] for v in obs['groups'][mode]['steps']]==rec['action_gears']
        for j,g in enumerate(rec['action_gears'],1):
            expected.update((mode,j,s) for s in ACTION_GEAR_SLOTS[g])
        rows[ids[i]]=dict(video=mode,gears=rec['action_gears'],raw=raw,cmd=cmd)
    assert expected==actual and len(rows)==len(ids)
    obs['executed_action_slots']=sum(actual.values())
    return rows,obs


async def queues(p, feed, e):
    """Run actual WAMServer callbacks in memory, with an early stop and session ID reuse."""
    cap=4
    srv = WAMServer(p, False, cap, 15)
    assert srv.chunk_size==p.exec_prefix==10 and srv.query_graphs is None
    srv.chunk_size=e
    h=p.action_horizon
    normalize=srv._normalize_result
    trimmed=[]
    def check_trim(res,ctx):
        out=normalize(res,ctx)
        assert res["actions"].shape==(32,7) and out["actions"].shape==(e,7)
        assert np.array_equal(out["actions"],res["actions"][:e])
        trimmed.append(len(out["actions"]))
        return out
    srv._normalize_result=check_trim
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
            assert srv._chunk_buffers["A"].empty and srv._chunk_buffers["B"].empty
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
    assert len(trimmed)==srv.requests and srv.calls<srv.requests
    return dict(episodes=result, restart_max=delta, buffer_exact=True, calls=srv.calls, requests=srv.requests, trimmed=trimmed),records[id(a.trace)][0]['cmd']


def main():
    assert not sys.flags.optimize and os.environ['WAM_EVAL_GRAPHS']=='0'
    name=sys.argv[1]
    assert name.isalnum()
    plan=R/f'plans/{name}.json'
    pl=json.loads(plan.read_text())
    g=int(os.environ['R05_GPU'])
    assert g in range(7)
    stamp=json.loads((R/f'raw/smoke_{g}.json').read_text())
    assert os.environ['CUDA_VISIBLE_DEVICES']==stamp['visible']=='GPU-'+stamp['cuda_uuid']=='GPU-'+stamp['gl_uuid']
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid)==stamp['cuda_uuid']
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.20,0)
    feed=examples(IDS)
    p=student(pl)
    results=dict(H=32,E=pl['E'],N=p.steps,pool_prefix=p.exec_prefix,identity=p.identity,
        student_sha256=pl['student_sha256'],router_sha256=pl['router_sha256'],plan_sha256=sha(plan.read_bytes()),
        examples=[x['source'] for x in feed.values()],gpu=g,uuid=stamp['visible'],torch=str(torch.__version__),
        observations={},queues={},comparisons={})
    direct=batched.predict_many(p,[feed[i]['inputs'] for i in IDS])
    rows,results['observations']['native']=execute(p,feed,IDS)
    assert all(np.array_equal(raw,rows[k]['raw']) and log['action_gears']==rows[k]['gears'] for k,(raw,log) in zip(IDS,direct))
    rev,results['observations']['reverse']=execute(p,feed,IDS[::-1])
    _,results['observations']['forced_mixed_kv_only']=execute(p,feed,IDS,True)
    assert len({a['noise_sha256'] for a in results['observations'].values()})==1
    reverse_delta=max(float(np.max(np.abs(rows[i]['raw']-rev[i]['raw']))) for i in IDS)
    assert all(rows[i]['video']==rev[i]['video'] and rows[i]['gears']==rev[i]['gears'] for i in IDS)
    assert reverse_delta==0
    results['comparisons'].update(direct_exact=True,reverse_max_abs=reverse_delta)
    if p.steps!=2:
        p.steps=2
    reference=batched.predict_many(p,[feed[i]['inputs'] for i in IDS])
    if pl['N']==2:
        assert all(np.array_equal(x[0],y[0]) for x,y in zip(reference,direct))
    p.steps=pl['N']
    results['n2_reference']=[dict(sha=sha(raw.tobytes()),gears=log['action_gears'],mode=log['video_mode']) for raw,log in reference]
    if name=='B' and (R/'raw/check_A.json').is_file():
        assert results['n2_reference']==json.loads((R/'raw/check_A.json').read_text())['n2_reference']
        results['comparisons']['N2_restore_exact']=True
    first={}
    for e in dict.fromkeys([10,pl['E']]):
        results['queues'][str(e)],first[e]=anyio.run(queues,p,feed,e)
    assert np.array_equal(first[10],first[pl['E']])
    results['comparisons']['queue_switch_full_prediction_exact']=True
    results['peak_mib']=round(torch.cuda.max_memory_allocated(0)/1048576,2)
    path=R/f'raw/check_{name}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(results,indent=2,allow_nan=False))
    tmp.replace(path)
    print(path,results['comparisons'],results['queues'],flush=True)

if __name__=='__main__':main()
