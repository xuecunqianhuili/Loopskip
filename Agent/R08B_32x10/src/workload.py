import sys,time,subprocess as sp,os
from pathlib import Path
from guard import read,atomic,now,log,digest
from runner import permit
from journal import encode,hashobj,locked_asset,Journal
from paths import need,specs
def launch(d,stage,ident,base,signature=None,**kw):
    permit()
    time.sleep(1.5)
    base.mkdir(exist_ok=True,parents=True)
    out=base/f"worker-{d['worker']}.json"
    job=out.with_suffix('.job')
    atomic(job,dict(stage=stage,id=ident,output=str(out),worker=d['worker'],signature=signature,**kw))
    with job.with_suffix('.log').open('x') as f:
        p=sp.Popen([sys.executable,'-Bu','src/worker.py',str(job)],stdout=f,stderr=sp.STDOUT,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=d['uuid'],MUJOCO_EGL_DEVICE_ID=str(d['index'])),pass_fds=((kw['lockfd'],) if 'lockfd' in kw else ()),stdin=sp.DEVNULL)
    log('worker',dict(pid=p.pid,path=str(out),uuid=d['uuid'],stage=stage,ident=ident))
    return p,out
def execute(audit,topo,rows,mode):
    if mode=='smoke':
        p,out=launch(topo[-1],mode,'A4',Path('checks')/('service-'+str(time.time_ns())))
        need(p.wait()==0,('smoke',out));print(read(out));return
    from assembly import assemble
    manifests=assemble(audit) if mode!='gates' else {i:read('weights/'+i+'.json') for i in specs() if Path('weights/'+i+'.json').is_file()}
    if mode=='prepare':return
    run_all(audit,topo,rows,mode,manifests)

def stage_status(i,label,**extra):
    s=read('STATUS.json')
    s.update(updated=now(),next_check=now(time.time()+2),current=i,phase=label,**extra)
    atomic('STATUS.json',s)

def structural(topo,manifests,sigs,base):
    cases=list(manifests)
    good={};bad={}
    inp=Path('checks/b1_inputs.npz')
    if not inp.exists():
        stage_status('A4','collect four-suite real observations')
        p,out=launch(topo[-1],'inputs','A4',base/'examples',sigs['A4'])
        need(p.wait()==0,str(out))
        locked_asset('checks/b1_source.json',encode(read(out)))
    need(read('checks/b1_source.json')['archive']==digest(inp),'sample changed')
    for start in range(0,len(cases),len(topo)):
        run=cases[start:start+len(topo)]
        stage_status(','.join(run),'native comparison and hooks')
        jobs={i:launch(d,'structure',i,base/i,sigs[i]) for i,d in zip(run,topo)}
        for i,(p,out) in jobs.items():
            if p.wait()!=0:
                bad[i]=str(out.with_suffix('.log'));continue
            rec=read(out)
            rec.update(signature=sigs[i],observations=digest(inp))
            good[i]=rec
            path=Path('checks')/i
            path.mkdir(exist_ok=True)
            atomic(path/'structure.json',rec)
            print('G1/G2 OK',i,flush=True)
    atomic(base/'structure.json',dict(passed=list(good),errors=bad))
    return good,bad


def signature_set(audit,topo,plan,manifests):
    code={str(p):digest(p) for p in sorted(Path('src').rglob('*.py'))}
    code['reproduce_commands.sh']=digest('reproduce_commands.sh')
    smoke=read(next(Path('checks').glob('service-*/worker-6.json')))['environment']
    numeric={k:v for k,v in smoke.items() if k not in ('free_at_start','uuid')}
    conf=read('plans/protocol.spec.json')
    conf.pop('stage');conf.pop('lock_before_gates')
    common=read('plans/assets.common.json')
    env=common['environment']
    protocol=dict(spec=conf,numeric=numeric,environment={k:v for k,v in env.items() if k!='references'},
        constants={k:common[k] for k in ['stats','text','VAE']},
        devices=topo,reset='new WAMBenchmark, hard reset, env seed, set init, 30 steps [0,0,0,0,0,0,-1]',
        simulator='offscreen EGL samples=0, boundary camera capture only; 256x256 each, flip both axes, torchvision antialias bilinear 224 each',
        inputs='main left, wrist right, [0,1] to [-1,1], position axis-angle grip; official min/max',
        gripper='float32 sign(-(2*g-1)), threshold 0.5 -> 0',backend='torch SDPA, uncompiled, 1 intra/inter-op thread, autocast bf16, fp32 weights',
        placeholders='zero image, zero state, last official prompt',initial_state='simulation._snapshot and waves.bit_hash',
        environment_code={k:v for k,v in code.items() if 'adapter/' in k or k in ('src/simulation.py','src/waves.py')})
    locked_asset('plans/protocol.json',encode(protocol))
    locked_asset('plans/code.json',encode(code))
    return {i:dict(id=i,config=hashobj(specs()[i]),weights=hashobj(m),plan=hashobj(plan),topology=hashobj(topo),protocol=hashobj(protocol),code=hashobj(code)) for i,m in manifests.items()}

def parallel(topo,stage,i,base,sig,extra):
    running=[];failed=[];out=[]
    for d in topo:
        args=extra(d['worker'])
        if args is None:continue
        running.append(launch(d,stage,i,base,sig,**args))
    for p,path in running:
        if p.wait()!=0:failed.append(str(path.with_suffix('.log')))
        else:out.append(read(path))
    need(not failed,('workers',stage,failed))
    return out

def g3(topo,i,base,sig):
    import waves
    ck=Path('checks')/i
    stage_status(i,'G3 pass 1',gates=dict(G0='REAL_RESTART_PENDING',G1='PASS',G2='PASS',G3='RUNNING'))
    first=parallel(topo,'pass1',i,base/'pass1',sig,lambda w:dict(trial=str(base)))
    stage_status(i,'G3 pass 2, rebuilt model, simulators and random streams')
    second=parallel(topo,'pass2',i,base/'pass2',sig,lambda w:dict(trial=str(base)))
    a=[r for worker in first for r in worker['evidence']]
    b=[r for worker in second for r in worker['evidence']]
    res=waves.compare(a,b)
    need(len(a)==len(topo)*16 and len({(r['wave'],r['slot']) for r in a})==len(a),'G3 denominator')
    need(all(len(x['prior'])==1 and len(x['recovered'])==4 for x in second),'restart')
    res.update(signature=sig,trial=str(base),workers=len(topo),first=hashobj(a),second=hashobj(b),keys=[[x['wave'],x['slot']] for x in a])
    atomic(base/'determinism.json',res);atomic(ck/'determinism.json',res)
    need(res['mismatches']==0 and res['first']==res['second'],('G3',res['differences']))
    gates=dict.fromkeys(['G0','G1','G2','G3'],'PASS')
    atomic(ck/'gates.json',dict(**gates,signature=sig,trial=str(base)))
    stage_status(i,'G3 PASS',gates=gates)
    print('G3 PASS',i,len(a),flush=True)

class Progress:
    def __init__(self,plan,sigs):
        self.plan=plan;self.done={};self.start=time.time()
        for i,sig in sigs.items():
            with Journal('checkpoints/'+i,sig,plan).exclusive() as j:
                self.done[i]=j.recover()
        self.prior=sum(map(len,self.done.values()))
        self.update(None)
    def update(self,i):
        count=sum(map(len,self.done.values()))
        counts=dict.fromkeys(('spatial','object','goal','long'),0)
        for completed in self.done.values():
            for w in completed:
                counts[self.plan[w*4]['suite']]+=4
        rate=(count-self.prior)/max(time.time()-self.start,1)
        stage_status(i,'formal' if i else 'revalidated commits',valid=count*4,suites=counts,
            by_config={k:len(v)*4 for k,v in self.done.items()},
            eta_seconds=round((8500-count)/rate) if rate>0 else None,
            eta_scope='B4 including observed service and gate time this session, excludes resource waits and exclusive B1')
        if i:
            atomic('checkpoints/'+i+'/cursor.json',dict(validated=self.done[i],completed=len(self.done[i]),updated=now()))
    def formal(self,i,sig,topo,base):
        t=time.time()
        import datetime
        log('formal',dict(id=i,started=t,base=str(base)))
        prior=self.done[i]
        base.mkdir(parents=True,exist_ok=True)
        root=Path('checkpoints')/i
        self.update(i)
        with Journal(root,sig,self.plan).exclusive() as j:
            need(prior==j.recover(),'cursor')
            active=[]
            for d in topo:
                todo=[w for w in range(d['worker'],500,len(topo)) if w not in prior]
                if todo:active.append(launch(d,'formal',i,base,sig,todo=todo,lockfd=j.lock.fileno()))
            remaining=set(range(500))-set(prior)
            def collect():
                paths=sorted(root.glob('wave-*.json'))
                for p in paths:
                    w=int(p.stem.split('-')[1])
                    if w not in remaining:continue
                    prior[w]=j.checked(w,p)['sha256']
                    remaining.remove(w)
                    self.update(i)
            while any(p.poll() is None for p,_ in active):
                collect();time.sleep(.5)
            collect()
            failures=[str(path) for p,path in active if p.wait()!=0]
            need(not failures and not remaining and j.recover()==prior,('formal',failures,len(remaining)))
            results=[read(path) for p,path in active]
        end=time.time()
        need(len(prior)==500,'incomplete timing')
        sessions=[read_event for read_event in map(__import__('json').loads,Path('logs/formal.jsonl').read_text().splitlines()) if read_event['id']==i]
        start0=sessions[0]['started']
        all_results=[read(p) for row in sessions for p in sorted(Path(row['base']).glob('worker-*.json'))]
        starts=[x['started'] for x in sessions]
        marks=[__import__('json').loads(l) for l in Path('logs/state.jsonl').read_text().splitlines()]
        wait_s=sum(max(0,min(end,datetime.datetime.fromisoformat(b['ts']).timestamp())-max(start0,datetime.datetime.fromisoformat(a['ts']).timestamp())) for a,b in zip(marks,marks[1:]) if a['state']=='WAITING_RESOURCE')
        spans=[]
        for w in range(500):
            tick=root/f'clock-{w:04d}.json'
            if tick.exists():
                x=read(tick);need(x['hash']==prior[w],'wave timestamp')
                spans.append((x['started'],x['ended']))
            else:
                p=root/f'wave-{w:04d}.json';done=p.stat().st_mtime
                spans.append((done-max(r['wall_s'] for r in read(p)['body']['results']),done))
        total=0;last=0
        for start,finish in sorted(spans):
            total+=max(0.,finish-max(last,start));last=max(last,finish)
        retained=[read(p) for row in sessions for p in sorted(Path(row['base']).glob('memory-*.json'))]
        peak=max(x['peak_bytes'] for x in all_results+retained)
        startup=sum(max([0]+[x['ready']-s for x in all_results if s<=x['ready']<e]) for s,e in zip(starts,starts[1:]+[end]))
        record=dict(active_s=total,wall_s=end-start0,startup_s=startup,replay_s=0.,wait_s=wait_s,
            unallocated_s=max(0,end-start0-total-wait_s-startup),sessions=len(sessions),peak_bytes=peak,
            devices=[d['uuid'] for d in topo],workers=all_results,
            timing_note='Active is the union of committed wave intervals. Startup is time to last ready worker per service. Interrupted session overhead is in unallocated_s, not charged to effective throughput.')
        atomic('checks/'+i+'/b4.json',record)
        print('FORMAL COMPLETE',i,'hours',round(total/3600,3),flush=True)

def confirm_versions(sig):
    code=read('plans/code.json')
    need(hashobj(code)==sig['code'] and all(digest(p)==h for p,h in code.items()),'changed code')
    need(hashobj(read('plans/protocol.json'))==sig['protocol'],'changed protocol')
    need(hashobj(read('plans/topology.json'))==sig['topology'],'changed topology')
    need(hashobj(read('weights/'+sig['id']+'.json'))==sig['weights'],'changed manifest')
def finish(topo,rows,manifests,sigs,base):
    import report,verify
    if not Path('runtime/benchmark.pending').exists():
        atomic('runtime/benchmark.pending',dict(utc=now(),reason='exclusive B1, single GPU 7'))
    if not permit()['exclusive']:raise SystemExit(75)
    for i in manifests:
        confirm_versions(sigs[i])
        path=Path('checks')/i
        if (path/'timing.json').exists():continue
        stage_status(i,'B1 exclusive')
        p,out=launch(topo[-1],'benchmark',i,base/'b1'/i,sigs[i])
        need(p.wait()==0 and permit()['exclusive'],str(out))
        b=read(out);record=read(path/'b4.json')
        record.update(ms=b['ms'],warmup=b['warmup'],observations=b['observations'],b1_device=b['environment'],
            scope='含双相机预处理、文本缓存查表、状态归一化、CPU 噪声复制、VAE、视觉、动作、反归一化、夹爪转换与回传，CUDA 同步边界，不含仿真')
        locked_asset(path/'timing.json',encode(record))
    stage_status(None,'independent final validation')
    report.build(final=True)
    final=verify.validate()
    need(final['passed'] and final['status']=='PASS','validation failed')
    for i in manifests:confirm_versions(sigs[i])
    s=read('STATUS.json')
    need(s['valid']==34000,'status mismatch')
    s.update(state='COMPLETE',phase='complete',reasons=[],updated=now(),next_check=None,eta_seconds=0)
    atomic('STATUS.json',s);log('state',dict(state='COMPLETE'))
def run_all(audit,topo,rows,mode,manifests):
    import traceback
    base=Path('checks')/('test-'+str(time.time_ns()))
    base.mkdir()
    if mode=='gates':
        sigs={k:dict(id=k,weights=hashobj(m),plan=hashobj(rows),topology=hashobj(topo),config=hashobj(specs()[k]),
            protocol=hashobj(audit['environment']),code=hashobj({str(p):digest(p) for p in sorted(Path('src').rglob('*.py'))})) for k,m in manifests.items()}
        good,fail=structural(topo,manifests,sigs,base)
        need(len(good)==17,fail);return
    import prep,report
    prep.main(sys.argv[1])
    sigs=signature_set(audit,topo,rows,manifests)
    progress=Progress(rows,sigs)
    if all(len(progress.done.get(i,{}))==500 and (Path('checks')/i/'b4.json').exists() for i in specs()):
        finish(topo,rows,manifests,sigs,base);return
    good={};todo={}
    for i,m in manifests.items():
        p=Path('checks')/i/'structure.json'
        rec=read(p) if p.exists() else {}
        if rec.get('signature')==sigs[i] and rec.get('observations')==digest('checks/b1_inputs.npz'):good[i]=rec
        else:todo[i]=m
    new,failed=structural(topo,todo,sigs,base)
    good.update(new)
    atomic(base/'eligible.json',dict(ready=list(good),failed=failed))
    need({'A4','A0','A1'}<=good.keys(),('global reference failed',failed))
    for i,manifest in manifests.items():
        if i not in good or (i in ('M2','M3') and 'M1' not in good):continue
        confirm_versions(sigs[i])
        root=Path('checks')/i
        if len(progress.done[i])==500 and (root/'b4.json').exists():continue
        try:
            trial=base/'restart'/i
            g3(topo,i,trial,sigs[i])
            confirm_versions(sigs[i])
            progress.formal(i,sigs[i],topo,base/'formal'/i)
            report.build()
        except Exception:
            failure=traceback.format_exc()
            log('errors',dict(ident=i,error=failure))
            atomic(base/(i+'-blocked.json'),dict(error=failure))
            failed[i]=failure
            if i=='A4':raise
    if not failed and all(len(progress.done.get(i,{}))==500 for i in specs()):
        finish(topo,rows,manifests,sigs,base);return
    raise RuntimeError(('blocked',failed,set(specs())-set(manifests)))
