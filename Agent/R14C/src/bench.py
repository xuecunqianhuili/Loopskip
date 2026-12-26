"""R14C: synchronized plain B1 first, then a separate stream-event replay at B1 and B4."""
from benchio import *
import sys, time, copy, subprocess, traceback
from devices import env_for, require, occupancy, now

clock=time.perf_counter_ns
LOG=D/'logs/bench/events.jsonl'
def note(event,**fields):
    with LOG.open('a') as f:
        print(json.dumps(dict(utc=now(),pid=os.getpid(),event=event,**fields),ensure_ascii=False,allow_nan=False),file=f,flush=True)
        os.fsync(f.fileno())
def probe(g):
    r=occupancy(g)
    t=dict(utc=now(),cpu_load=list(os.getloadavg()),gpu=g,sample=r)
    fields=['clocks.current.sm','clocks.current.graphics','clocks.current.memory','temperature.gpu','power.draw','utilization.gpu','memory.free']
    try:
        s=subprocess.check_output(['nvidia-smi','-i',r['visible'],'--query-gpu='+','.join(fields),
            '--format=csv,noheader,nounits'],encoding='utf8',timeout=8,stderr=subprocess.STDOUT)
        t['telemetry']=dict(zip(fields,s.strip().split(', '),strict=True))
    except Exception as err:t['sensor_error']=repr(err)
    return t
def available_inputs():
    return all(all(f.is_file() for f in source_wave(w)) for w in catalog()[2])
def gate(g):
    from devices import MAP
    assert read(CHECK/'step0.json')['status']=='PASS'
    for name in ('BS5-90','BS2-42'):
        path=CHECK/f'path_gpu{g}_{name}.json'
        if path.exists():
            if not path.with_suffix('.sha256').is_file():continue
            receipt=sealed(path)
            assert receipt['model']==F5 and receipt['noise']==NOISE and receipt['plans']==digest(PLAN/'paths.json')
            assert all(digest(f)==h for f,h in receipt['code'].items())
            assert receipt['gpu']==g
            assert receipt['status']=='PASS' and receipt['device']==MAP[g] and receipt['case']==name
            return dict(sha256=digest(path),name=path.name)
    raise SystemExit(75)
def release_if_needed(g,sample):
    # No partial rounds are committed. The scheduler can reassign the GPU between rounds.
    if sample['sample'].get('available_mib',0)<2048 or (D/f'runtime/quarantine{g}.json').exists():
        note('release',gpu=g,sample=sample)
        raise SystemExit(75)
def main(g,scope):
    assert scope in ('first40','b1','all')
    if not available_inputs():
        note('waiting_first_frames')
        raise SystemExit(75)
    with hold('bench'),hold(f'gpu{g}'):
        if (CHECK/'bench/all.json').is_file():
            from bench_verify import verify
            verify();return
        manifest,examples=dataset()
        certificate=gate(g)
        previous=save_seal(MANIFEST,manifest)
        for phase in PHASES:
            for j in range(nr(phase)):
                if target(phase,j).is_file():verified_round(phase,j,previous)
        os.environ.update(env_for([g]))
        load=probe(g)
        if load['sample'].get('available_mib',0)<8500:raise SystemExit(75)
        require(g)
        import torch
        from paths14b import Resident,DEFAULT_PROMPT,SHA,WEIGHT,PHYS,plan_for
        from adapter.eval_libero import format_views,to_libero_actions
        from benchprofile import Timeline,instrument,layout
        assert os.getenv('WAM_EVAL_GRAPHS')=='0' and torch.cuda.device_count()==1
        assert 'A800' in torch.cuda.get_device_name()
        free,total=torch.cuda.mem_get_info()
        if free<(6400+1600)*2**20:raise SystemExit(75)
        torch.cuda.set_per_process_memory_fraction(6400*2**20/total,0)
        assert digest(WEIGHT)==SHA==F5
        plans=sealed(PLAN/'paths.json')
        assert {k:plan_for(k) for k in CASES}==plans
        assert read(CHECK/'protocol.json')['sdpa']==dict(flash=torch.backends.cuda.flash_sdp_enabled(),mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
              math=torch.backends.cuda.math_sdp_enabled(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
              cudnn_tf32=torch.backends.cudnn.allow_tf32,workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'))
        session=str(time.time_ns())+'_'+str(os.getpid())
        session_dir=RAW/'sessions'/session
        note('start',session=session,gpu=g,pgid=os.getpgrp(),load=load)
        a=clock()
        p=Resident(case='BS5-90')
        p.trace_calls=False
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
        torch.cuda.synchronize()
        loading=clock()-a
        plain={};preparation={}
        for key in CASES:
            a=clock()
            policy=copy.copy(p);policy.set_route(key);plain[key]=policy
            preparation[key]=clock()-a
            assert policy.net is p.net and policy.text is p.text and policy.spec==plans[key]
        texts=[]
        for task in dict.fromkeys(data[0][3] for data in examples['b1']):
            prompt=DEFAULT_PROMPT.format(task=task)
            a=clock()
            ctx,mask=p.text(prompt)
            texts.append(dict(task=task,load_ns=clock()-a,valid=int(mask.sum()),context=sha(ctx.view(torch.uint8).numpy().tobytes())))
        assert len(texts)==40
        store(session_dir/'setup.json',dict(session=session,utc=now(),manifest=previous,load=load,
            gpu=g,uuid=load['sample']['visible'],egl=None,device=torch.cuda.get_device_name(),cert=certificate,
            pgid=os.getpgrp(),pid=os.getpid(),torch=str(torch.__version__),model_setup_ns=loading,
            static_preparation_ns=preparation,texts=texts,clock=str(time.get_clock_info('perf_counter'))))
        @torch.inference_mode()
        def served(case,data):
            # No callbacks, hashing, module timing, validation or intermediate synchronization inside.
            torch.cuda.synchronize()
            start=clock()
            policy=plain[case]
            images=torch.stack([format_views((a,w)) for a,w,s,t in data])
            states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
            prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
            args=policy.inputs(images,states,prompts)
            raw=policy.plan(args).cpu().numpy()
            actions=[to_libero_actions(r) for r in raw]
            torch.cuda.synchronize()
            end=clock()
            return checked(policy,args,case,start,end,raw,actions)
        @torch.inference_mode()
        def replay(case,data):
            timeline.reset()
            torch.cuda.synchronize()
            start=clock()
            policy=profiled[case]
            s1=clock()
            images=torch.stack([format_views((a,w)) for a,w,s,t in data])
            states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
            s2=clock()
            prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
            s3=clock()
            args=policy.inputs(images,states,prompts)
            raw=policy.plan(args).cpu().numpy()
            timeline.mark('return_cpu')
            post=clock()
            actions=[to_libero_actions(r) for r in raw]
            grip=clock()
            torch.cuda.synchronize()
            end=clock()
            timeline.host('dispatch',start,s1)
            timeline.host('images_state',s1,s2)
            timeline.host('prompt',s2,s3)
            timeline.host('gripper',post,grip)
            timeline.host('terminal_sync',grip,end)
            assert timeline.gpu==layout(policy.spec)
            return dict(checked(policy,args,case,start,end,raw,actions),**timeline.done())
        def checked(policy,args,case,start,end,raw,actions):
            n=len(raw)
            assert not policy.calls
            assert raw.shape==(n,8,7) and raw.dtype==np.float32 and np.isfinite(raw).all()
            assert all(sha(v.tobytes())==NOISE for v in args[-1].cpu().numpy())
            hashes=dict(physical=[raw_sha(v) for v in raw],commands=[raw_sha(a) for a in actions],
                        normalized=[raw_sha(v) for v in policy.last_normalized.cpu().numpy()])
            return dict(case=case,batch=n,start_ns=start,end_ns=end,hashes=hashes)
        def do_round(phase,j,warming=False):
            data=examples[phase][j]
            samples=[]
            ref=None
            if phase=='profile1' and not warming:
                ref=verified_round('b1',j,previous)
            for index,k in enumerate(rotation(j)):
                if phase=='b1':
                    a=served(k,data)
                elif phase=='profile1' and ref is not None:
                    a=replay(k,data)
                    assert a['hashes']==ref['samples'][index]['hashes'],('B1 instrumentation',k,j)
                elif phase=='profile1':
                    a=replay(k,data)
                else:
                    # B4 is a separate timing control only. Alternate within-pair order.
                    if j%2==0:base=served(k,data);a=replay(k,data)
                    else:a=replay(k,data);base=served(k,data)
                    assert a['hashes']==base['hashes'],('B4 instrumentation',k,j)
                    a['control']=base
                    if k=='F60':
                        rows=manifest['b4'][j]['samples']
                        assert a['hashes']['physical']==[r['raw_plan'] for r in rows]
                        assert a['hashes']['commands']==[r['command'] for r in rows]
                        assert a['hashes']['normalized']==[r['normalized'] for r in rows]
                samples.append(a)
            return samples
        timeline=None
        for phase in PHASES:
            limit=40 if scope=='first40' else nr(phase)
            todo=[j for j in range(limit) if not target(phase,j).exists()]
            if todo:
                if phase!='b1' and timeline is None:
                    timeline=Timeline()
                    bind=instrument(timeline)
                    profiled={k:bind(copy.copy(policy)) for k,policy in plain.items()}
                warm=[]
                for j in range(20):
                    if j%5==0:
                        print(now(),session,phase,'warmup',j,flush=True)
                        load=probe(g)
                        release_if_needed(g,load)
                    warm.append(dict(round=j,probe=load,samples=do_round(phase,j,True)))
                warmhash=store(session_dir/(phase+'_warmup.json'),warm)
                for l,j in enumerate(todo):
                    if l%5==0:
                        load=probe(g)
                        release_if_needed(g,load)
                        print(now(),session,phase,'round',j,flush=True)
                    note('round_start',session=session,gpu=g,phase=phase,round=j)
                    samples=do_round(phase,j)
                    r=dict(phase=phase,round=j,session=session,gpu=g,uuid=load['sample']['visible'],probe=load,
                           warmup=warmhash,samples=samples,manifest=previous,utc=now())
                    pth=target(phase,j)
                    h=store(pth,dict(record=r,sha256=canonical(r)))
                    verified_round(phase,j,previous)
                    note('committed',session=session,gpu=g,phase=phase,round=j,sha256=h)
                    if phase=='b1' and j==39:
                        publish_b1(40)
            if phase=='b1':
                if not (CHECK/'bench/first40.json').is_file():publish_b1(40)
                if limit==120:publish_b1(120)
                if scope!='all':break
        store(session_dir/'finish.json',dict(end=now(),load=probe(g),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
             reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        note('measured',session=session,gpu=g)
        if scope!='all':return
        from bench_stats import modules
        modules()
        from bench_verify import verify
        verify()
def publish_b1(limit):
    from bench_stats import b1
    from bench_verify import verify
    b1(limit)
    verify(b1_only=True,limit=limit)

if __name__=='__main__':
    if sys.argv[1]=='ready':raise SystemExit(0 if available_inputs() else 75)
    try:main(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'all')
    except SystemExit:raise
    except BlockingIOError:raise SystemExit(75)
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            note('memory_release',detail=traceback.format_exc())
            raise SystemExit(75)
        note('exception',detail=traceback.format_exc());raise
    except BaseException:
        note('exception',detail=traceback.format_exc());raise
