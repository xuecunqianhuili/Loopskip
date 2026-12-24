"""Read-only CPU replay of R01 controls against R02 mixed inference. No simulator or socket."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import anyio
import r02_infer as rt
from loopskip.wam.train import Windows
from loopskip.wam.eval_libero import format_views, to_libero_actions
from loopskip.wam.batched import groups
from loopskip.wam.model import ACTION_GEAR_SLOTS, VIDEO_FAST_SLOTS
from loopskip.wam.router import wam_joint_features

R=Path(os.environ["R"])
R01=R.parent/"R01"
DATA=rt.PARENT/"data/prepared/libero"
sys.path.insert(0,str(Path.cwd()/"third_git/LoopedWAM/scripts"))
from precompute_latents import decode_at,resize
SAMPLES=[("A",0),("G6",2),("Joint",1),("JointFull",2),("Joint",0)]
TOL=1e-4
REPEAT=1e-5

def digest(x):
    return hashlib.sha256(x).hexdigest()

def data():
    w=Windows(DATA)
    ids=[r["idx"] for r in json.loads((R01/"split.json").read_text())["dev"][0:12:4]]
    assert ids==[2001,12309,22214]
    stamps=np.load(DATA/"windows.npz")["timestamps"]
    raw=[]
    for j,i in enumerate(ids):
        views=w.episodes()[w.episode_of[i]]["videos"]
        frames=[decode_at(v["path"],[v["from_timestamp"]+float(stamps[i])])[0] for v in views.values()]
        pix=[(f*255).round().byte().permute(1,2,0).contiguous().numpy() for f in frames]
        rgb=torch.cat([resize(f,[224,224],antialias=True) for f in frames],-1)*2-1
        assert torch.equal(rgb,format_views(pix))
        text=w.prompt(i).removeprefix(rt.DEFAULT_PROMPT.format(task=""))
        raw.append(((rgb,w.states[i].numpy(),text,.001*j),pix))
    return ids,raw


def sha_array(ar):
    return digest(np.ascontiguousarray(ar).tobytes())


def maxerr(a,b):
    return float(np.abs(np.asarray(a)-np.asarray(b)).max())


class Audit:
    """Instrument actual KV construction, read slots and physical blocks. No changes to natural scores."""
    def __init__(self,p):
        self.p=p
        m=p.model
        self.sample={}
        self.force=False
        self.native={}
        self.checks=[]
        self.runs=[]
        vae=m.parent.encode_image
        prefill=m.prefill
        run=m._run_slot
        norm=p.normalizer["action"]
        undo=norm.backward
        choose=p.router.forward
        gate=p.video_gate.forward
        start=m.forward_prelude_slot0
        def encode(x):
            out=vae(x)
            self.sample["latent"]=out
            self.sample["vae_batch"].append(len(x))
            return out
        def pre(sample,video_mode="full30",**kw):
            result=prefill(sample,video_mode=video_mode,**kw)
            live=list(VIDEO_FAST_SLOTS if video_mode=="fast12" else range(30))
            assert all([j for j,x in enumerate(seq) if x is not None]==live for seq in result[2:4])
            assert video_mode not in self.sample["prefill"]
            self.sample["prefill"][video_mode]=result[2:4]
            self.sample["video"].append((video_mode,len(result[0]),live))
            self.sample["mode"]=video_mode
            self.sample["round"]=0
            return result
        def prelude(z,*args,**kw):
            if self.sample["round"]==0:
                assert torch.equal(z,self.seed.expand_as(z))
            self.sample["round"]+=1
            return start(z,*args,**kw)
        def tap(mot,index,slot,x,freqs,tmod,cm,keys,vals,*args):
            assert keys[slot] is not None and vals[slot] is not None
            assert index==mot.virtual_schedule()[slot][1]
            assert len(x)==len(keys[slot])==len(vals[slot])
            self.sample["reads"].append((self.sample["mode"],self.sample["round"],slot,index,len(x)))
            # Verify exact per-row correspondence to the active prefill, even when dispatch gathers a subgroup.
            self.sample["values"].append((keys[slot],vals[slot]))
            return run(mot,index,slot,x,freqs,tmod,cm,keys,vals,*args)
        def denorm(x):
            self.sample["norm"]=x.numpy().copy()
            return undo(x)
        def video(f):
            v=gate(f)
            if self.force:
                # Stress equality, using the known R01 contact as a row marker.
                v=torch.where(f[:,-1]==.001,v.new_tensor(.12),v.new_tensor(.18))
            self.sample["gate"].extend(v.tolist())
            return v
        def router(f):
            errors,logits=choose(f)
            if self.force:
                # Controlled mixed path. Equality is eligible, deepest gear is fallback.
                errors=torch.ones_like(errors)
                for i,feat in enumerate(f):
                    step=int(feat[-3]<.75)
                    row=round(float(feat[-1])*1000)
                    gear={1:[2,0],2:[6,4],0:[4,6]}[row][step]
                    errors[i,gear]=.12 if step else .16
            self.sample["risk"].append((self.sample["mode"],self.sample["round"],errors.tolist()))
            return errors,logits
        self.seed=torch.randn((1,8,7),generator=torch.Generator(device="cpu").manual_seed(42))
        self.noise_sha=sha_array(self.seed)
        m.parent.encode_image=encode
        m.prefill=pre
        m._run_slot=tap
        m.forward_prelude_slot0=prelude
        norm.backward=denorm
        p.router.forward=router
        p.video_gate.forward=video
        self.restore=((m.parent,'encode_image',vae),(m,'prefill',prefill),(m,'_run_slot',run),
                      (m,'forward_prelude_slot0',start),(norm,'backward',undo),
                      (p.router,'forward',choose),(p.video_gate,'forward',gate))

    def clear(self):
        self.sample.clear()
        self.sample.update(vae_batch=[],prefill={},video=[],reads=[],values=[],gate=[],risk=[])

    def release(self):
        self.clear()
        for obj,attr,fn in self.restore:
            setattr(obj,attr,fn)

    def audit(self,ids,feed,ref=False,note="natural"):
        self.clear()
        p=self.p
        labels=[SAMPLES[i][0] for i in ids]
        inputs=[feed[SAMPLES[i][1]][0] for i in ids]
        if ref:
            label,=labels
            p.mode=str(rt.STATIC.get(label,"router"))
            p.video_mode="auto" if label=="Joint" else "full30"
            p.reset_episode(187+ids[0])
            outputs=[p.infer_with_telemetry(*inputs[0])]
            p.mode,p.video_mode="router","auto"
        else:
            outputs=rt.predict_mixed(p,inputs,labels)
        s=self.sample
        assert s["vae_batch"]==[len(ids)]
        print(note,"native" if ref else "mixed",ids,[(v["video_mode"],v["action_gears"]) for a,v in outputs])
        for i,(_,v) in enumerate(outputs):
            assert v["video_gate_used"]==(labels[i]=="Joint")
            if not ref:
                assert v["noise_sha256"]==self.noise_sha and v["policy"]==labels[i]
                assert v["inference_batch"]==len(ids) and v["normalized"]==s["norm"][i].tolist()
                assert v["video_slots"]==list(VIDEO_FAST_SLOTS if v["video_mode"]=="fast12" else range(30))
                assert [r["slots"] for r in v["routes"]]==[list(ACTION_GEAR_SLOTS[g]) for g in v["action_gears"]]
                assert [r["tau"] for r in v["routes"]]==[1.,.5]
        video_groups=list(groups([v["video_mode"] for _,v in outputs]))
        assert [(v,b) for v,b,_ in s["video"]]==[(v,len(rows)) for v,rows in video_groups]
        gates={j:g for j,g in zip([i for i,l in enumerate(labels) if l=="Joint"],s["gate"],strict=True)}
        risk=iter(s["risk"])
        reads=iter(zip(s["reads"],s["values"],strict=True))
        def check_slot(mode,step,slot,sub):
            (v,t,a,idx,n),kv=next(reads)
            assert (v,t,a,n)==(mode,step,slot,len(sub))
            for got,seq in zip(kv,s["prefill"][mode]):
                exp=seq[slot]
                for r,j in enumerate(sub):
                    if got[r].data_ptr()!=exp[j].data_ptr():
                        assert torch.equal(got[r],exp[j]),("KV gather",mode,step,slot,r,j)
        risks={j:[] for j in range(len(ids))}
        for mode,rows in video_groups:
            dynamic=[j for j in rows if labels[j] not in rt.STATIC]
            for step in [1,2]:
                check_slot(mode,step,0,list(range(len(rows))))
                gears=[outputs[j][1]["action_gears"][step-1] for j in rows]
                for gear,sub in groups(gears):
                    for slot in ACTION_GEAR_SLOTS[gear][1:]:
                        check_slot(mode,step,slot,sub)
                    for k in sub:
                        if not ref:
                            assert outputs[rows[k]][1]["routes"][step-1]["action_group"]==len(sub)
                if dynamic:
                    a,b,scores=next(risk)
                    assert (a,b)==(mode,step)
                    for j,score in zip(dynamic,scores,strict=True):
                        eps=float(torch.tensor([.16,.12][step-1]))
                        pred=score[:3 if mode=="fast12" else 6]
                        gear=next((k for k,z in enumerate(pred) if z<=eps),len(pred))
                        assert gear==outputs[j][1]["action_gears"][step-1]
                        if not ref:
                            r=outputs[j][1]["routes"][step-1]
                            assert score==r["errors"] and eps==r["epsilon"]
                        risks[j].extend(z-eps for z in pred)
            for k,j in enumerate(rows):
                ix=ids[j]
                raw,v=outputs[j]
                if not ref:
                    assert v["video_batch"]==len(rows) and v["video_gate_score"]==gates.get(j)
                if j in gates:
                    assert (gates[j]<=float(torch.tensor(.12)))==(mode=="fast12")
                arrays=dict(norm=s["norm"][j],raw=raw,cmd=to_libero_actions(raw),latent=s["latent"][j].numpy())
                kv=[[val[k] if val is not None else None for val in seq] for seq in s["prefill"][mode]]
                meta=dict(policy=labels[j],video=mode,gears=v["action_gears"])
                if ref:
                    self.native[ix]=dict(arrays=arrays,cache=kv,meta=meta,risk=risks[j],gate=gates.get(j))
                    continue
                base=self.native[ix]
                assert meta==base["meta"]
                err={key:maxerr(x,base["arrays"][key]) for key,x in arrays.items()}
                assert max(err.values())< (REPEAT if len(ids)==1 else TOL)
                assert np.array_equal(arrays["cmd"][:,-1],base["arrays"]["cmd"][:,-1])
                # KV tensor differences are diagnostic. Read slots and membership above must agree exactly.
                for key,left,right in zip(["key","value"],kv,base["cache"]):
                    err[key]=max((x-y).abs().max().item() for x,y in zip(left,right) if x is not None)
                detail={}
                if risks[j]:
                    a=np.array(base["risk"]);b=np.array(risks[j])
                    detail=dict(min_margin=float(abs(a).min()),score_max=maxerr(a,b),flips=int(((a<=0)!=(b<=0)).sum()))
                    assert detail["flips"]==0
                if j in gates:
                    detail.update(gate_margin=abs(base["gate"]-float(torch.tensor(.12))),gate_max=abs(gates[j]-base["gate"]))
                self.checks.append(dict(index=ix,order=ids,case=note,errors=err,**meta,**detail))
        assert next(reads,None) is None and next(risk,None) is None
        self.runs.append(dict(case=note,order=ids,native=ref,labels=labels,gate=s["gate"],video=s["video"],
                              slots=s["reads"],risks=s["risk"],outputs=[v["action_gears"] for _,v in outputs]))

@torch.inference_mode()
def margins(p):
    # R01 stored development KV only. This isolates the action threshold; no R02 split is read.
    out=[]
    m=p.model
    for base in range(0,80,4):
        path=R01/"raw/dev"
        cache,cond=torch.load(path/f"{base:03}.pt",map_location="cpu",mmap=True,weights_only=True)
        state=torch.tensor(np.load(path/f"{base:03}.npz")["state"])
        t=torch.ones(4)
        z=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous()
        x=m.forward_prelude_slot0(z,m.base_tmod(t,d=.5),cond,cache)
        vals=cache[1][0]
        f=wam_joint_features(x,vals,state,t,t*.5,t*0,exec_prefix=8)
        batch,risk,_=rt._route(p,x,(vals,),state,t,t*0,"full30")
        assert batch==p.router.select_gear(f,t).tolist()
        for j in range(4):
            sf=f[j:j+1]
            sr=p.router(sf)[0][0]
            single=p.router.select_gear(sf,t[:1]).item()
            eps=min(sr[0].item(),risk[j][0])
            # Artificial stress threshold only; retain the natural test separately.
            def stress(a):return p.router.select_gear(a,t[:len(a)],epsilon=(eps,eps)).tolist()
            out.append(dict(idx=base+j,margin=float((sr[:-1]-.16).abs().min()),
                            max_score_diff=maxerr(sr,risk[j]),normal=[single,batch[j]],
                            stress=[stress(sf)[0],stress(f)[j]],stress_eps=eps))
    assert all(d["normal"][0]==d["normal"][1] for d in out)
    return dict(inputs=len(out),nearest=min(r["margin"] for r in out),max_score_error=max(r["max_score_diff"] for r in out),
                normal_changes=0,stress_changes=sum(r["stress"][0]!=r["stress"][1] for r in out),records=out)


async def queue_check(p,feed,native,out):
    # No robot, simulator, service socket or episode rollout. Feed demonstration frames
    # to the exact on_observation callback and inspect the actual chunk buffer.
    from r02_bench import MixedServer
    trace=out/"traces"
    trace.mkdir(parents=True,exist_ok=False)
    s=MixedServer(p,2,1500,out)
    class Session:
        def __init__(self,sid,eid,idx):
            self.session_id=sid
            self.episode_id=eid
            self.index=idx
            self.sent=[]
        async def send_action(self,result):
            self.sent.append(np.asarray(result["actions"]).copy())
        async def start(self):
            label=SAMPLES[self.index][0]
            await s.on_episode_start(dict(task=dict(name=self.episode_id,policy=label)),self)
            assert s.sessions[self.session_id]["plans"]==0
        async def feed_one(self):
            n=len(self.sent)
            self.step=n
            inputs,pix=feed[SAMPLES[self.index][1]]
            obs=dict(physical_step=n)
            if n%8==0:
                obs.update(images=dict(agentview=pix[0],wrist=pix[1]),states=inputs[1],task_description=inputs[2],
                           contact_delta=0.)
            await s.on_observation(obs,self)
            assert len(self.sent)==n+1
            expected=native[self.index]["arrays"]["cmd"][n%8]
            assert maxerr(self.sent[n],expected)<TOL and self.sent[n][-1]==expected[-1]
        async def end(self):
            await s.on_episode_end({},self)
            assert self.session_id not in s._chunk_buffers and self.session_id not in s.sessions
    a=Session("sid1","joint",4)
    b=Session("sid2","A",0)
    c=Session("sid1","G6",1)
    async def together(first,second):
        async with anyio.create_task_group() as g:
            g.start_soon(first.feed_one)
            g.start_soon(second.feed_one)
    async with anyio.create_task_group() as tg:
        await s.on_serve_start(tg)
        await a.start()
        await b.start()
        await together(a,b)
        for _ in range(2):
            await b.feed_one()
            await a.feed_one()
        assert not s._chunk_buffers[a.session_id].empty
        await a.end()
        await c.start()
        for _ in range(5):
            await b.feed_one()
        await together(b,c)
        for _ in range(7):
            await c.feed_one()
            await b.feed_one()
        await b.end()
        await c.end()
        tg.cancel_scope.cancel()
    epochs={}
    for session in (a,b,c):
        eid=session.episode_id
        plans=[json.loads(line) for line in (trace/(eid+".plans.jsonl")).read_text().splitlines()]
        # The framework dispatches an unfilled first batch immediately. Only
        # requests arriving within the grace period are expected to combine.
        assert all(row["batch"] in (1,2) for row in plans)
        if eid in ("A","G6"):
            assert plans[-1]["batch"]==2 and plans[-1]["active"]==2
        emitted=np.concatenate([row["commands"] for row in plans])[:len(session.sent)]
        assert np.array_equal(emitted,np.array(session.sent))
        starts=[row["physical_step"] for row in plans]
        assert starts==list(range(0,len(session.sent),8))
        epochs[eid]=dict(sid=session.session_id,sent=len(session.sent),replans=starts,
                         calls=[v["call"] for v in plans],batches=[v["batch"] for v in plans],noise=[v["noise_sha256"] for v in plans])
    assert s.requests==4 and s.calls in (2,3) and not s.sessions and not s._chunk_buffers
    assert epochs["G6"]["calls"][0]==epochs["A"]["calls"][-1]
    assert len({n for row in epochs.values() for n in row["noise"]})==1
    return epochs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--six-only",action="store_true",help="Replay B=2 in reverse with 6 threads against 5-thread singles.")
    ap.add_argument("--queue6",action="store_true",help="Replay queue fixture at 6 threads after obtaining native 5-thread references.")
    args=ap.parse_args()
    assert os.getenv("CUDA_VISIBLE_DEVICES")=="" and torch.get_num_threads()==5
    ids,feed=data()
    print("input",ids,torch.get_num_threads())
    t=time.monotonic()
    p=rt.load_policy()
    name="parity6" if args.six_only else "parity"
    if args.queue6:name="parity_queue6"
    if (R/"raw"/(name+".json")).exists() or (R/"raw"/name).exists():
        name+=f"_{time.time_ns()}"
    target=R/"raw"/name
    result=dict(idx=ids,labels=SAMPLES,device="cpu",threads=torch.get_num_threads(),rt=str(rt.__file__),
                code_digest=digest(Path(rt.__file__).read_bytes()),input_hashes=[sha_array(q[0]) for q,pix in feed],
                tolerance=TOL,same_input_tolerance=REPEAT)
    if args.queue6:
        with torch.inference_mode():
            a=Audit(p)
            for i in [0,1,4]:
                a.audit([i],feed,ref=True)
            a.release()
        torch.set_num_threads(6)
        assert torch.get_num_threads()==6
        result.update(native_threads=5,threads=6,noise_sha256=a.noise_sha)
        result["sessions"]=anyio.run(queue_check,p,feed,a.native,target)
        result["session_path"]=str(target)
        result["pass"]=True
        result["elapsed"]=time.monotonic()-t
        with target.with_suffix(".json").open("x") as f:
            json.dump(result,f,allow_nan=False)
        print("PASS queues",result)
        return
    with torch.inference_mode():
        a=Audit(p)
        for j in range(len(SAMPLES)):
            a.audit([j],feed,ref=True)
        nat=a.native.copy()
        torch.set_num_threads(6)
        assert torch.get_num_threads()==6
        for ids6 in ([2,0],[3,1]):
            a.audit(ids6,feed,note="6threads_reverse_vs_native5")
        result["threads6"]={key:max(row["errors"][key] for row in a.checks) for key in ["norm","raw","cmd","latent","key","value"]}
        print("reverse 6 threads",result["threads6"])
        torch.set_num_threads(5)
        if args.six_only:
            result.update(noise_sha256=a.noise_sha,checks=a.checks,runs=a.runs,elapsed=time.monotonic()-t)
            result["pass"]=True
            with target.with_suffix(".json").open("x") as f:
                json.dump(result,f,allow_nan=False)
            a.release()
            return
        for seq in [[0],[1],[2],[3],[0,2],[2,0],[1,3],[3,1],[0,1,2,3],[3,2,1,0]]:
            a.audit(seq,feed)
        p.reset_episode(999)
        a.audit([0,1,2,3],feed,note="episode_reset")
        a.force=True
        for j in [2,3,4]:
            a.audit([j],feed,ref=True,note="forced")
        for seq in [[0,1,2,3,4],[4,3,2,1,0]]:
            a.audit(seq,feed,note="forced")
        a.release()
        result.update(noise_sha256=a.noise_sha,checks=a.checks,runs=a.runs)
        result["maxima"]={key:max(row["errors"][key] for row in a.checks) for key in ["norm","raw","cmd","latent","key","value"]}
        result["nearest_score"]=min(row["min_margin"] for row in a.checks if "min_margin" in row and row["case"]!="forced")
        result["nearest_gate"]=min(row["gate_margin"] for row in a.checks if "gate_margin" in row and row["case"]!="forced")
        print("MAX",result["maxima"])
        result["threshold"]=margins(p)
        print("threshold",{k:v for k,v in result["threshold"].items() if k!="records"})
    with (target.parent/(target.name+"_inference.json")).open("x") as f:
        json.dump(result,f,allow_nan=False)
    result["sessions"]=anyio.run(queue_check,p,feed,nat,target)
    result["session_path"]=str(target)
    print("PASS queues",result["sessions"])
    result["elapsed"]=time.monotonic()-t
    result["pass"]=True
    with target.with_suffix(".json").open("x") as f:
        json.dump(result,f,allow_nan=False)
    print("PASS",target,result["elapsed"])


if __name__=="__main__":
    main()
