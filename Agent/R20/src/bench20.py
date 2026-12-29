"""Exclusive B1. Archived inputs can be opened only after the deployment seal."""
from common20 import *
import numpy as np
import math
CASES=['F60','U36','P42','BS2-42','R20']
def order(n):
    x=[CASES[(i+n//2)%5] for i in (0,1,4,2,3)]
    return x[::-1] if n%2 else x

def output_digests(eng,torch):
    """Read-only snapshots outside both timers. No model calls and no writes to graph tensors.

    An ordinary timed request intentionally omits routing diagnostics. At most
    one final output buffer can change. Only hashes survive this inspection.
    The instrumented replay identifies the executed slot even on a byte-identical repeat.
    """
    check(sorted(eng.graphs)==list(range(21)),'missing action graph')
    outputs=[eng.graphs[k].out[-1] for k in range(21)]
    address=lambda t:t.untyped_storage().data_ptr()
    keys=set(map(address,outputs))
    check(len(keys)==21 and not keys.intersection(map(address,[eng.z,eng.x,*eng.s.values()])),
          'aliased action graph output')
    check(all(v.shape==(1,32,29) and v.dtype==torch.float32 for v in outputs),'graph output ABI')
    with torch.inference_mode():
        raw=torch.stack(outputs).cpu().numpy()
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in raw]

def pair_replay(plain,replay):
    """Bind already completed plain measurements to a separate instrumented pass."""
    check(all(plain[k]==replay[k] for k in ('index','input_id','order')),'replay input order')
    for c in CASES:
        a,b=plain['times'][c],replay['times'][c]
        if c=='R20':
            check(len(b['route'])==1 and b['route'][0] in range(21),'missing replay route')
            u=b['route'][0]
            hashes=a.pop('_buffers')
            check(a['changed_buffers'] in ([],[u]),'different action graph in replay')
            a['route']=[u]
            a['route_source']='buffer_change_and_replay' if a['changed_buffers'] else 'identical_output_replay'
            a['output']=dict(shape=[1,32,29],dtype='torch.float32',sha256=hashes[u])
        check(all(a[k]==b[k] for k in ('input','noise','features','route','output','command')),
              ('plain and replay disagree',c,plain['index']))

def verify_records(records):
    stages=[(s,i) for s,n in [('warmup',20),('timing',120),('modules',120)] for i in range(n)]
    check([(r['stage'],r['index']) for r in records]==stages,'B1 coverage and order')
    check(len({r['input_id'] for r in records[20:140]})==120,'duplicate timing input')
    for row in records:
        j=row['index']; cases=row['times']; replay=row['stage']=='modules'
        check(set(cases)==set(CASES) and row['order']==order(j),'B1 interleaving')
        check(len({(m['input'],m['noise']) for m in cases.values()})==1,'unpaired B1 inputs')
        for c,m in cases.items():
            check(m['ms']==(m['stop_ns']-m['start_ns'])*1e-6>0,'B1 timer')
            check(m['output']['shape']==[1,32,29] and m['output']['dtype']=='torch.float32','full output')
            if replay:
                marks=m['modules']
                check({'T5','VAE','visual_condition_gpu','action_with_solver_gpu','other_transfer_sync_ms'}<=set(marks)
                      and all(math.isfinite(v) and v>=0 for v in marks.values()),'module coverage')
            else:check(not m['modules'],'plain run must be uninstrumented')
            ref=records[140+j]
            check(row['input_id']==ref['input_id'] and all(m[k]==ref['times'][c][k] for k in
                  ('input','noise','features','output','command','route')),'B1 input or output changed')
            if c=='R20':
                check(len(m['route'])==1 and m['route'][0] in range(21),'B1 route')
                if not replay:
                    check(m['changed_buffers'] in ([],m['route']),'B1 changed graph')

def summary(records):
    verify_records(records)
    arr=np.array([[r['times'][c]['ms'] for c in CASES] for r in records if r['stage']=='timing'])
    check(arr.shape==(120,5),'timing denominator')
    r=np.random.default_rng(42)
    ids=r.integers(0,5,size=(20000,24,5))+np.arange(24)[None,:,None]*5
    boot=np.zeros((20000,5))
    for i in range(0,len(ids),500):boot[i:i+500]=arr[ids[i:i+500]].mean((1,2))
    means=arr.mean(0);ci=lambda a:np.percentile(a,[2.5,97.5]).tolist()
    result={}
    for i,k in enumerate(CASES):
        modules=[v['times'][k]['modules'] for v in records if v['stage']=='modules']
        check(len(modules)==120,'paired module coverage')
        result[k]=dict(mean_ms=float(means[i]),p50_ms=float(np.median(arr[:,i])),p95_ms=float(np.percentile(arr[:,i],95)),
            speed=float(means[0]/means[i]),mean_ci=ci(boot[:,i]),speed_ci=ci(boot[:,0]/boot[:,i]),
            overhead={CASES[j]:[float(means[i]-means[j]),ci(boot[:,i]-boot[:,j])] for j in [2,3]},
            modules={m:float(np.mean([a[m] for a in modules])) for m in modules[0]})
    return result
def run(idx):
    seal=read('checks/seal.json')
    binding=dict(status='PASS',weight=sha('weights/router.pt'),deployment=sha('plans/deployment.json'),
                 protocol=sha('plans/protocol.json'))
    check(all(seal.get(k)==v for k,v in binding.items()),'model seal')
    dev=DEV[idx];uid=dev['uuid']
    check(uid==os.environ['CUDA_VISIBLE_DEVICES'],'B1 UUID')
    if not Path(f'checks/formal-{idx}.json').is_file():
        # Opening a new idle device after closure always starts with the independent engineering root.
        if '--admit' not in sys.argv:
            subprocess.run([sys.executable,'-Bu',__file__,str(idx),'--admit'],check=True)
        else:
            from fleet20 import Engine,admission
            import devices19
            check(not devices19.inventory()[idx]['jobs'],'new contention')
            admission(Engine('weights/router.pt',local=True),idx,'formal')
            return
    admission_doc=read('checks/formal-%d.json'%idx)
    check(admission_doc['uuid']==uid and all(admission_doc.get(k)==v for k,v in binding.items())
          and admission_doc['reload']==seal['reload']==sha('checks/reload_ref.json'),'admitted timing card')
    if '--admit' in sys.argv:return
    sys.path.extend([str(F/'latency'),str(F/'analysis19')])
    from exclusive19 import Exclusive
    import bench19
    from model20 import Engine,torch,paths,native,cmd,DEFAULT_PROMPT,p
    import copy
    work=D/'latency'/str(time.time_ns());work.mkdir(parents=True)
    xs,identity=bench19.inputs(G)
    check(len({x['task'] for x in xs})==24 and all(len({x['task'] for x in xs[j:j+5]})==1
          for j in range(0,120,5)),'task-major paired bootstrap')
    put(work/'inputs.json',identity,True)
    allrows=[]
    with Exclusive(uid,work) as ex:
        eng=Engine('weights/router.pt',local=True)
        eng.prepare(xs[0]['obs'],xs[0]['text'])
        ex.verify_context()
        fixed={k:native.Graph(eng.net,k,G) for k in CASES[:-1]}
        def dispatch(case,obs,text,*,timed):
            image,state=p.prepare('gr1',obs,text,eng.ep.device)
            policy=copy.copy(eng.base);policy.model=fixed[case];policy.action_loops=policy.model.outer
            def encode(prompt):
                try:return eng.local(prompt)
                finally:eng.local.memo.clear()
            policy.text=encode
            return p.package('gr1',policy(image,state,text))
        b1=native.harness.NativeB1(dispatch)
        def invoke(c,x):
            if c=='R20':return eng.predict(-1,x['obs'],x['text'],timed=True)[0]
            return b1.predict(c,x['obs'],x['text'],timed=True,session_id='B1',episode_id=x['input_id'])
        first={}
        for c in CASES:
            ex.check()
            # Build all graphs outside the timed and warm-up rounds.
            first[c]=paths.command(invoke(c,xs[0]))
        def host():
            torch.cuda.synchronize();return time.perf_counter_ns()
        from unittest.mock import patch
        def measure(c,x,replay):
            ex.check()
            n=eng.local.forward.calls;marks={};route=[];gpu={};detail={};executed=[]
            if c=='R20' and not replay:before=output_digests(eng,torch)
            def instrument(stack,o,k,label,slot=None):
                fn=getattr(o,k)
                def marked(*args,**kw):
                    if slot is not None:executed.append(slot)
                    events=None
                    if label in ('visual_condition','action'):
                        events=tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
                        gpu[label]=events
                    b=host()
                    if events:events[0].record()
                    out=fn(*args,**kw)
                    if events:events[1].record()
                    marks[label]=(host()-b)/1e6
                    if label=='router':route.append(int(out['route'].item()))
                    return out
                stack.enter_context(patch.object(o,k,marked))
            with contextlib.ExitStack() as stack:
                if replay:
                    # Python resolves special methods on the class.
                    instrument(stack,type(eng.local),'__call__','T5')
                    instrument(stack,eng.net.parent,'encode_image','VAE')
                    if c=='R20':
                        instrument(stack,eng.visual,'run','visual_condition')
                        instrument(stack,eng.router,'details','router')
                        for slot,graph in eng.graphs.items():instrument(stack,graph,'run','action',slot)
                    else:
                        instrument(stack,fixed[c],'rollout','visual_and_action')
                start=host();command=invoke(c,x);end=host()
            check(eng.local.forward.calls==n+1 and not eng.local.memo,'T5 calls')
            ms=(end-start)*1e-6
            if replay:
                # Only host spans enter the residual. CUDA spans below overlap these spans.
                marks['other_transfer_sync_ms']=ms-sum(marks.values())
                if c=='R20':
                    check(len(route)==1 and executed==route,'instrumented graph selection')
                    detail={name:a.elapsed_time(b) for name,(a,b) in gpu.items()}
                    vision,action=detail['visual_condition'],detail['action']
                else:
                    meter=bench19.Markers(torch)
                    meter.events.update(fixed[c].events)
                    detail=meter.segments(['start',*bench19.IN_GRAPH])
                    vision=detail['vision_condition']
                    action=sum(detail[name] for name in ('schedule','action_0','solver_0','action_1','solver_1'))
                marks.update(visual_condition_gpu=vision,action_with_solver_gpu=action)
            data=eng.s if c=='R20' else fixed[c].inputs
            z=eng.z if c=='R20' else data['noise']
            check(paths.describe(z)['sha256']==eng.noise,'noise')
            result=dict(ms=ms,start_ns=start,stop_ns=end,command=paths.command(command),modules=marks,
                        gpu_segments_ms=detail,features=paths.describe(eng.x) if c=='R20' else None,
                        input=sig([paths.describe(data[k]) for k in sorted(eng.s)]),route=route,t5=n+1,noise=eng.noise)
            if c=='R20' and not replay:
                after=output_digests(eng,torch)
                changed=[i for i,(a,b) in enumerate(zip(before,after)) if a!=b]
                check(len(changed)<=1,'more than one action graph changed')
                result.update(_buffers=after,changed_buffers=changed)
            else:
                out=eng.graphs[route[0]].out[-1] if c=='R20' else fixed[c].output
                result['output']=paths.describe(out)
                check(paths.command(cmd(eng.base,out)[1])==result['command'],'packaging changed')
            ex.check()
            return result
        for stage,total in [('warmup',20),('timing',120),('module_warmup',20),('modules',120)]:
            if stage=='module_warmup':
                # R19A records external CUDA events inside fresh graphs in its replay pass.
                # Neither graph capture nor script instrumentation enters the ordinary timer.
                for graph in fixed.values():graph.close()
                fixed={k:native.Graph(eng.net,k,G,profile=True) for k in CASES[:-1]}
                for c in CASES[:-1]:
                    ex.check()
                    check(paths.command(invoke(c,xs[0]))==first[c],'profile graph capture drift')
            for j in range(total):
                x=xs[j];names=order(j)
                rec=dict(stage=stage,index=j,input_id=x['input_id'],order=names,times={})
                for case in names:
                    m=measure(case,x,stage in ('modules','module_warmup'));rec['times'][case]=m
                check(len({v['input'] for v in rec['times'].values()})==1,'unpaired inputs')
                if stage=='module_warmup':
                    pair_replay(allrows[j],rec)
                    log(work/'module_warmup.jsonl',rec)
                else:
                    if stage=='modules':pair_replay(allrows[20+j],rec)
                    allrows.append(rec)
        for graph in fixed.values():graph.close()
        ex.verify_context()
    stats=summary(allrows)
    for row in allrows:log(work/'requests.jsonl',row)
    put('latency/result.json',dict(status='PASS',hardware=dev,model=sha('weights/router.pt'),metrics=stats,root=str(work),files={p.name:sha(p) for p in work.iterdir()}),True)
if __name__=='__main__':run(int(sys.argv[1]))
