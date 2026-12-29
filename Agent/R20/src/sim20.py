"""GR1 B1 lane bridge and append-only, per-root R20 receipts."""
from simroots20 import (ROOT,A,P,FRESH,SRC,R19,private,SCRIPT,digest,read,load,save,
                        sig,sha,require,canon,COUNT,path,anchors,prepare)
import sys,time,os,json,subprocess,socket,tempfile,contextlib,functools,itertools,fcntl
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
C=ROOT/'collection'
G='robocasa_gr1'
STAGES=('mother','null','u','123','formal')
now=time.perf_counter

@functools.lru_cache(None)
def protocol():
    import episodes19 as e
    return e.sim(G).protocol()

@functools.lru_cache(None)
def cellroots(c):
    data=load(P/'sim_roots'/f'{c:03d}.json')
    for s in COUNT:require(digest(path(c,s))==data['sources'][s],'changed reset stream')
    return data['groups']

@functools.lru_cache(None)
def official(c):
    require((P/'deployment.json').exists(),'unsealed router')
    items=load(path(c,'official'))['items']
    return [dict(r,split='official',index=r['ordinal'],root_key=f"{c:03d}-{r['ordinal']:03d}") for r in items]

def roots(c,s):
    return official(c) if s=='official' else cellroots(c)[s]

def key(root):
    return f"{root['cell']:03d}-{root['index']:03d}" if root['split']=='official' else f"{root['cell']:03d}-{root['split']}-{root['index']:03d}"

def out(root,stage,j=-1):
    extra='' if stage in ('mother','formal') else f'-{j}'
    if root['split']=='engineering':return C/'engineering'/stage/(key(root)+extra+'.json')
    return C/stage/(key(root)+extra+'.json')

@contextlib.contextmanager
def stream(dev,rows,archive=False,sparse=False):
    require(dev in protocol()['approved_devices'],'renderer UUID outside R19A admission')
    first=rows[0];start=first['ordinal'];stop=rows[-1]['ordinal']+1
    ids=[r['ordinal'] for r in rows]
    require(ids==list(range(start,stop)) or (sparse and first['split']=='dev' and ids==sorted(set(ids))),'noncontiguous reset sequence')
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='sim-') as temp:
        env=private(temp,dev)
        env.update(SIM_SPARSE=str(int(sparse)),SIM_ARCHIVE=str(int(archive)),SIM_CELL=str(first['cell']),SIM_SEED=str(first['seed']))
        root=Path(temp)
        (root/'expected.json').write_text(canon({r['ordinal']:r for r in rows}))
        x,y=socket.socketpair()
        args=['bash','-c',SCRIPT,'r20sim',str(SRC/'simbridge20.py'),str(root/'src/bridge.py'),
              str(y.fileno()),'gr1',first['task'],'tabletop',str(stop),str(start),'full']
        proc=subprocess.Popen(args,env=env,cwd=temp,pass_fds=[y.fileno()])
        y.close();link=Connection(x.detach())
        try:yield link,root
        finally:
            link.close()
            try:rc=proc.wait(timeout=65)
            except subprocess.TimeoutExpired:
                proc.terminate();rc=proc.wait(timeout=30)
            if not sys.exc_info()[0]:require(rc==0,f'simulator exit {rc}')

def recv(link):
    if not link.poll(900):raise TimeoutError('simulator stalled')
    return link.recv()

def scene(root,obs,text,meta):
    from worker import describe
    require(root['initial_id']==meta['initial_id'] and meta['rng_sha256']==root['rng_sha256']
        and meta['scene_seed']==root['seed']*1000 and meta['ordinal']==root['ordinal'],'reset drift')
    s=dict(meta,instruction=text,initial_obs=describe('gr1',obs),fields=describe('gr1',obs,True))
    if root['split']=='official':
        import episodes19 as e
        require((P/'deployment.json').is_file(),'unsealed evaluation')
        k=key(root)
        require(e.sim(G).check_scene(k,s)==sig(s)==sig(load(e.scene_path(G,k))),'R19A first frame mismatch')
    return s

def probe(dev,cell=0):
    row=roots(cell,'engineering')[0]
    with stream(dev,[row],True) as (link,temp):
        tag,index,cmd,obs,text,meta=recv(link)
        require(tag=='plan' and index==row['ordinal'] and not cmd,'probe event')
        witness=meta.pop('witness')
        require(witness['remaining']==720 and not witness['prefix_success'],'bad reset')
        s=scene(row,obs,text,meta)
        link.send(None);require(recv(link)==('done',),'probe response')
    return obs,text,s

def progress():
    result={stage:sum(1 for _ in (C/stage).glob('*.json')) for stage in STAGES}
    result['reuse123']=sum(1 for _ in (C/'reuse123').glob('*.json'))
    result['roots']=64*sum(1 for _ in (P/'sim_roots').glob('???.json'))
    return result

def ready_null(c):
    return all(out(r,'null',r['null_j']).exists() for s in ('train','dev') for r in roots(c,s) if 'null_j' in r)

def ready(root,stage,j):
    if out(root,stage,j).exists():return False
    if stage in ('mother','formal'):return True
    if stage=='null' and root.get('null_j')!=j:return False
    if not out(root,'mother').exists():return False
    if stage=='123':
        return root['split']=='dev' and out(root,'u',j).is_file() and not out(root,'reuse123',j).exists()
    return True

def jobs(stage):
    require(stage in STAGES,'unknown sim stage')
    result=[]
    for c in range(24):
        if not (P/'sim_roots'/f'{c:03d}.json').exists():continue
        if stage=='formal' and not (ROOT/'checks/seal.json').is_file():continue
        if stage in ('123','u') and not (ready_null(c) and (ROOT/'checks/gate.json').exists()):continue
        splits=('official',) if stage=='formal' else ('dev',) if stage=='123' else ('train','dev')
        for split in splits:
            for j in ([-1] if stage in ('formal','mother') else range(3)):
                rows=roots(c,split)
                pending=[r for r in rows if ready(r,stage,j)]
                if not pending:continue
                if stage=='123':
                    result.append(dict(cell=c,stage=stage,split=split,start=pending[0]['index'],stop=pending[-1]['index']+1,j=j))
                    continue
                # Only consecutive resets share one child. Additional ranges can run on other devices.
                for _,g in itertools.groupby(enumerate(pending),key=lambda x:x[1]['ordinal']-x[0]):
                    a=list(g)
                    result.append(dict(cell=c,stage=stage,split=split,start=a[0][1]['index'],stop=a[-1][1]['index']+1,j=j))
    return result

def attestation(dev,stage,eng=False):
    require(dev in protocol()['approved_devices'],'unapproved renderer')
    p=digest(P/'protocol.json')
    data=dict(protocol=p,bridge=digest(SRC/'simbridge20.py'),worker=digest(SRC/'sim20.py'),
        raw=digest(A/'src/gr1_sim.py'),render=digest(FRESH/'src/simfast19.py'),schema=1)
    if eng:return data
    uid=dev['uuid'];idx=dev['id']
    gate=ROOT/'checks'/f'gpu-{idx}.json'
    def check_receipt(path,**fields):
        v=read(path)
        require(all(v.get(k)==w for k,w in dict(status='PASS',protocol=p,**fields).items()),'invalid receipt '+str(path))
    check_receipt(gate,uuid=uid)
    data.update(gate=digest(gate))
    if stage in ('123','u'):
        data['weight']=digest(ROOT/'weights/initial.pt')
    if stage=='formal':
        formal=ROOT/'checks'/f'formal-{idx}.json'
        seal=ROOT/'checks/seal.json'
        links=dict(weight=digest(ROOT/'weights/router.pt'),deployment=digest(P/'deployment.json'))
        check_receipt(seal,**links);check_receipt(formal,uuid=uid,**links)
        data.update(seal=digest(seal),formal_gate=digest(formal),**links)
    return data

def dump_arrays(store,items):
    store.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=store,delete=False) as f:
        np.savez_compressed(f,**items);f.flush();os.fsync(f.fileno())
    try:
        fid=digest(f.name);target=store/(fid+'.npz')
        try:os.link(f.name,target)
        except FileExistsError:require(digest(target)==fid,'damaged archive')
        return fid
    finally:Path(f.name).unlink(missing_ok=True)

def tracefile(h):return C/'traces'/(h+'.json')
def retrace(row):
    data=load(tracefile(row['sim_trace']))
    require(sig(data)==row['sim_trace'],'wrong trace path')
    return data

def model_io(plan):
    return {k:plan[k] for k in ('raw_sha256','action','chunk','image','noise','state','route','depths','t5_calls')}

def parse_output(cmd,m,route):
    actual=m['route']
    require(m['t5_calls']==1 and len(m['noise'])==64 and 0<=actual<=20 and m['seconds']>0,'B1 replay')
    require(m['depths']==([15,27] if actual else [12,30]),'route depths')
    if route>=0:require(route==actual,'wrong forced route')
    else:
        require(m['u'] in range(1,21) and len(m['h'])==64 and len(m['scores'])==20 and
                np.isfinite([m['gate'],m['score'],m['gap'],*m['scores'],*m['h']]).all(),'invalid router')
        require(actual==(m['u'] if route==-2 or m['gate']>0 else 0),'invalid router traversal')
        if route==-2:require(len(m['x'])==7197 and np.isfinite(m['x']).all(),'features')
    for k,v in cmd.items():
        require(np.isfinite(v).all() and v.dtype==np.float32 and sha(v.tobytes())==m['action'][k]['sha256'],'corrupt command')

class Episode:
    def __init__(self,row,stage,j,att,dev):
        self.row=row;self.stage=stage;self.j=j;self.proof=att;self.dev=dev
        self.mom=None;self.anchor=-1;self.sent=[];self.expected=None
        self.plans=[];self.obs=[];self.backups=[];self.commands=[];self.before=time.time()
        if stage in ('null','u','123'):
            self.anchor=row['anchors'][j]
            momfile=out(row,'mother')
            self.mom=mom=load(momfile)
            require(mom['root_key']==row['root_key'] and mom['anchors']==row['anchors'] and
                    mom['protocol']==att['protocol'] and mom['bridge']==att['bridge'],'mother provenance')
            p=C/'archive'/(mom['archive']+'.npz')
            require(digest(p)==mom['archive'],'damaged replay prefix')
            with np.load(p,allow_pickle=False) as archive:
                self.prefix={k[4:]:archive[k][:self.anchor] for k in archive.files if k.startswith('cmd/')}
            self.mother_digest=digest(momfile)
            if stage=='123':require(load(out(row,'u',j))['plans'][self.anchor]['u']!=1,'123 duplicated')
    def consumed(self,commands):
        if self.expected is None:require(not commands,'commands before prediction');return
        require(len(commands)==12,'incomplete control chunk')
        for a,(i,x) in enumerate(commands):
            require(i==self.row['ordinal'] and x.dtype==np.float64 and x.shape==(29,) and
                    x.tobytes()==self.expected[a].tobytes(),'controller command mismatch')
            self.sent.append(sha(x.tobytes()))
        self.expected=None
    def plan(self,obs,text,info,predict):
        from worker import describe,native
        n=len(self.plans);row=self.row;stage=self.stage
        witness=info.pop('witness')
        if stage=='mother':self.backups.append(witness.pop('backup'))
        require(0<=n<60 and n*12==len(self.sent)==witness['clock'][0] and witness['remaining']==720-12*n,'plan clock')
        if n==0:
            self.s=scene(row,obs,text,info)
            require(not witness['prefix_success'],'reset already succeeded')
            if self.mom:require(sig(self.s)==self.mom['scene_digest'],'different branch root')
        require(info['initial_id']==self.s['initial_id'] and text==self.s['instruction'],'changed episode')
        raw=describe('gr1',obs)
        if self.mom and (n<=self.anchor or stage=='null'):
            ref=self.mom['plans'][n]
            require(raw==ref['raw_sha256'],f'input mismatch at {n}')
            require(witness==ref['witness'],('state mismatch',n,[k for k in witness if witness[k]!=ref['witness'][k]]))
            require(self.sent[-12:]==self.mom['commands'][max(0,12*n-12):12*n],'prefix commands drift')
        if n<self.anchor:
            cmd={k:v[n] for k,v in self.prefix.items()}
            metadata=dict(model_io(ref),seconds=0.,replay=True)
        else:
            request=(-1 if stage=='formal' else -2 if n==self.anchor and stage=='u' else
                     1 if n==self.anchor and stage=='123' else 0)
            cmd,metadata=predict(request,obs,text)
            parse_output(cmd,metadata,request)
            metadata=dict(metadata,replay=False)
        plan=dict(metadata,raw_sha256=raw,witness=witness,step=n*12,executed=12)
        if self.mom:
            require(plan['noise']==self.mom['plans'][n]['noise'],'different initial noise')
            if stage=='null' or n<self.anchor:require(model_io(ref)==model_io(plan),'P42 replay drift')
            elif n==self.anchor:require(all(ref[k]==plan[k] for k in ('image','state','noise')),'changed intervention inputs')
        self.expected=native('gr1',cmd,self.s)
        self.plans.append(plan)
        if stage=='mother':
            self.obs.append(obs);self.commands.append(cmd)
        return cmd

    def commit(self,trace,result,setup,elapsed):
        row=self.row;stage=self.stage;s=self.s;j=self.j;plans=self.plans
        success,steps,term=result
        require(type(success) is bool and steps==720 and term=='horizon' and len(plans)==60 and len(self.sent)==720,'incomplete episode')
        require(all(trace[k]==v for k,v in dict(mode='fast',cell=row['cell'],trial=row['ordinal'],
                success=success,steps=720,termination=term).items()),'invalid trace')
        controls=trace['controls']
        require(len(trace['plans'])==60 and [a['command'] for a in controls]==self.sent and
                trace['counts']['real']>=60 and trace['counts']['deferred']>0,'incomplete rendering or control')
        prefix=False
        for i,pl in enumerate(plans):
            require(prefix==pl['witness']['prefix_success'] and pl['noise']==plans[0]['noise'],'cumulative reward/noise drift')
            prefix |= any(float.fromhex(v['reward_hex'])>0 for v in controls[12*i:12*i+12])
        require(prefix==success,'non-native score')
        proof={}
        if self.mom:
            reference=retrace(self.mom)
            end=720 if stage=='null' else 12*self.anchor
            require(controls[:end]==reference['controls'][:end],'per-control replay mismatch')
            if stage=='null':
                require(success==self.mom['success'] and self.sent==self.mom['commands'] and
                        trace['plans']==reference['plans'],'null suffix drift')
            else:
                if plans[self.anchor]['witness']['prefix_success']:require(success and self.mom['success'],'lost success')
                require(all(p['route']==0 for k,p in enumerate(plans) if k!=self.anchor),'multiple interventions')
            proof.update(mother_digest=self.mother_digest,anchor=self.anchor,prefix_steps=12*self.anchor,
                         suffix_steps=720-12*self.anchor,verified_controls=end,prefix_success=plans[self.anchor]['witness']['prefix_success'])
        if stage=='mother':
            archive={'obs/'+k:np.stack([np.asarray(obs[k]) for obs in self.obs]) for k in self.obs[0]}
            archive.update({'cmd/'+k:np.stack([cmd[k] for cmd in self.commands]) for k in self.commands[0]})
            archive['rebuild']=np.frombuffer(canon(self.backups).encode(),dtype=np.uint8)
            proof.update(archive=dump_arrays(C/'archive',archive),anchors=row['anchors'],initial=s)
        if stage=='formal':
            import episodes19 as e
            rec=e.layout(G)[50*row['cell']+row['index']]
            require(rec['task']==row['task'] and rec['noise_seed']==42 and rec['env_seed']==0,'official layout mismatch')
            proof.update(pairing_key=e.pair(rec,s),trial=e.trial(rec,s))
        tracehash=sig(trace);save(tracefile(tracehash),trace)
        record=dict(self.proof,**proof,domain=G,route='R20' if stage=='formal' else stage,stage=stage,
            mode='tabletop',split=row['split'],task=row['task'],cell=row['cell'],root_key=row['root_key'],
            id=key(row),trial_index=row['index'],ordinal=row['ordinal'],j=j,scene_digest=sig(s),
            steps=steps,success=success,termination=term,plans=plans,queries=sum(not p['replay'] for p in plans),
            commands=self.sent,sim_trace=tracehash,hardware=self.dev,producer_pid=os.getpid(),setup_s=setup,
            planning_s=sum(p['seconds'] for p in plans),episode_s=elapsed,finished_s=time.time(),render_mode='fast')
        record['graph_replays']=record['queries']
        p=out(row,stage,j)
        save(p,record)
        if stage=='u' and row['split']=='dev' and plans[self.anchor]['u']==1:reuse123(row,j)
        print('R20 commit',stage,key(row),j,steps,round(setup+elapsed,2),'s',flush=True)

def reuse123(row,j):
    f=out(row,'u',j)
    save(out(row,'reuse123',j),dict(root_key=row['root_key'],j=j,u=1,source=digest(f)))

def run(job,dev,predict):
    from service19 import harness
    stage=job['stage'];c=job['cell'];split=job['split'];j=job.get('j',-1)
    eng=split=='engineering'
    require(c in harness.shard(list(range(24)),16,c%16),'harness shard')
    require(stage in STAGES and (split=='official')==(stage=='formal') and
       (stage!='123' or split=='dev') and (not eng or stage in ('mother','null')),'outside campaign')
    require(j in ([-1] if stage in ('mother','formal') else range(3)),'bad anchor')
    if stage in ('u','123'):require(ready_null(c),'null replay incomplete')
    att=attestation(dev,stage,eng)
    allrows=roots(c,split)
    lo=job['start'];hi=job['stop']
    require(0<=lo<hi<=len(allrows),'invalid root range')
    # Claim every key before opening the native renderer. Never recompute a committed failure.
    with contextlib.ExitStack() as stack:
        todo=[]
        for row in allrows[lo:hi]:
            lock=stack.enter_context((ROOT/'state'/('sim-'+out(row,stage,j).stem+'-'+stage+'.lock')).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            p=out(row,stage,j)
            if p.is_file():
                check=load(p)
                require(check['root_key']==row['root_key'] and all(check[k]==att[k] for k in ('protocol','bridge')),'existing signature')
                if 'weight' in att:require(check['weight']==att['weight'],'changed weights')
                continue
            if stage=='123':
                if out(row,'reuse123',j).exists():continue
                u=load(out(row,'u',j))['plans'][row['anchors'][j]]['u']
                if u==1:
                    # Recover an interruption between the durable u receipt and its reuse index.
                    reuse123(row,j);continue
            require(eng or ready(row,stage,j),'unready intervention')
            todo.append(row)
        for _,group in itertools.groupby(enumerate(todo),key=lambda x:0 if stage=='123' else x[1]['ordinal']-x[0]):
            batch=[x for _,x in group]
            before=now()
            with stream(dev,batch,stage=='mother',stage=='123') as (link,temp):
                for row in batch:
                    ep=Episode(row,stage,j,att,dev)
                    while True:
                        tag,n,commands,*payload=recv(link)
                        require(n==row['ordinal'],'wrong reset ordinal')
                        ep.consumed(commands)
                        if tag=='commit':
                            elapsed=now()-start
                            trace=read(temp/'checks'/f'trace-{n}.json')
                            ep.commit(trace,payload,setup,elapsed)
                            link.send('ack');before=now();break
                        require(tag=='plan','unexpected bridge event')
                        if not ep.plans:
                            start=now();setup=start-before
                        cmd=ep.plan(*payload,predict)
                        link.send(cmd)
                require(recv(link)==('done',),'extra simulator trial')
    return len(todo)

def engineering(dev,predict,cell=0):
    job=dict(cell=cell,split='engineering',start=0,stop=1)
    run(dict(job,stage='mother'),dev,predict)
    for j in range(3):run(dict(job,stage='null',j=j),dev,predict)
    row=roots(cell,'engineering')[0]
    docs=[load(out(row,'null',j)) for j in range(3)]
    require(all(d['verified_controls']==720 for d in docs),'null suffix')
    proof=dict(status='PASS',root_key=row['root_key'],anchors=row['anchors'],protocol=digest(P/'protocol.json'),
               mother=digest(out(row,'mother')),nulls=[digest(out(row,'null',j)) for j in range(3)])
    save(ROOT/'checks'/f'sim_engineering-{cell:03d}.json',proof)
    return proof

def audit_trial(row,stage,j,source_hashes,base=None):
    f=out(row,stage,j)
    data=load(f);source_hashes[str(f.relative_to(ROOT))]=digest(f)
    require(data['root_key']==row['root_key'] and (data['cell'],data['split'],data['stage'],data['j'])==
            (row['cell'],row['split'],stage,j),'trial key drift')
    require(data['steps']==720 and data['termination']=='horizon' and len(data['plans'])==60 and
            data['protocol']==digest(P/'protocol.json') and data['bridge']==digest(SRC/'simbridge20.py'),'trial protocol')
    dev=data['hardware'];receipt=ROOT/'checks'/f"gpu-{dev['id']}.json"
    if row['split']!='engineering':
        gate=read(receipt)
        require(data['gate']==digest(receipt) and gate['uuid']==dev['uuid'] and gate['status']=='PASS' and
                gate['protocol']==data['protocol'],'admission')
    trace=retrace(data)
    require(trace['mode']=='fast' and trace['cell']==row['cell'] and trace['trial']==row['ordinal'] and
            trace['poses']['0']['initial_id']==row['initial_id'],'trace identity')
    controls=trace['controls']
    require(len(controls)==720 and [p['command'] for p in controls]==data['commands'],'control count')
    a=row['anchors'][j] if j>=0 else 0
    if base is not None:
        mom,t=base
        require(data['mother_digest']==source_hashes[str(out(row,'mother').relative_to(ROOT))] and
                data['scene_digest']==mom['scene_digest'] and data['anchor']==a and
                data['prefix_steps']==12*a and data['suffix_steps']==720-12*a,'wrong branch origin')
        n=720 if stage=='null' else 12*a
        require(data['verified_controls']==n and t['controls'][:n]==controls[:n],'bad replay prefix')
    elif stage=='mother':
        require(row['anchors']==data['anchors']==anchors(row['root_key']),'anchor changed')
        archive=C/'archive'/(data['archive']+'.npz')
        require(digest(archive)==data['archive'],'archive signature')
    if stage in ('u','123'):require(data['weight']==digest(ROOT/'weights/initial.pt'),'initial gate identity')
    success=False
    for n,plan in enumerate(data['plans']):
        w=plan['witness']
        require(w['clock'][0]==12*n and w['remaining']==720-12*n and w['prefix_success']==success and
                plan['noise']==data['plans'][0]['noise'] and plan['executed']==12,'boundary proof')
        require(plan['replay']==(n<a) and plan['t5_calls']==1 and plan['depths']==([15,27] if plan['route'] else [12,30]),'request identity')
        if base is not None:
            ref=mom['plans'][n]
            if n<=a or stage=='null':
                require(w==ref['witness'] and all(plan[k]==ref[k] for k in ('raw_sha256','state','image','noise')),'prefix mismatch')
            if n<a or stage=='null':require(model_io(plan)==model_io(ref),'command replay drift')
        route=plan['u'] if stage=='u' and n==a else 1 if stage=='123' and n==a else 0
        require(route==plan['route'] and (stage!='u' or n!=a or route in range(1,21)),'incorrect intervention')
        success|=any(float.fromhex(x['reward_hex'])>0 for x in controls[n*12:(n+1)*12])
    require(success==data['success']==trace['success'],'native score mismatch')
    return data,trace

def pack(readonly=False):
    from common20 import put
    from collections import Counter
    proof=load(ROOT/'checks/sim_disjoint.json')
    require(proof['status']=='PASS' and proof['roots']==digest(P/'sim_roots.json'),'disjoint roots')
    stats=progress()
    require(stats['roots']==stats['mother']==1536 and stats['u']==4608 and
          stats['123']+stats['reuse123']==1152 and stats['null']==proof['nulls'],'incomplete branches')
    rows=load(P/'sim_roots.json')
    archive={};records=[];counts=Counter()
    for row in rows:
        if row['split']=='engineering':continue
        require(roots(row['cell'],row['split'])[row['index']]==row,'changed root')
        base=audit_trial(row,'mother',-1,archive)
        m,_=base
        if 'null_j' in row:
            audit_trial(row,'null',row['null_j'],archive,base)
            counts['null']+=1
        for j,a in enumerate(row['anchors']):
            v,_=audit_trial(row,'u',j,archive,base);anchor=v['plans'][a]
            split=row['split'];R123=-1
            if split=='dev':
                if anchor['u']==1:
                    marker=load(out(row,'reuse123',j))
                    require(not out(row,'123',j).exists() and marker['source']==digest(out(row,'u',j)),'reused branch')
                    R123=int(v['success']);counts['reuse123']+=1
                else:
                    fixed,_=audit_trial(row,'123',j,archive,base)
                    require(not out(row,'reuse123',j).exists(),'spurious reuse')
                    R123=int(fixed['success']);counts['123']+=1
            if v['prefix_success']:
                require(v['success'] and m['success'] and (split=='train' or R123==1),'prefix success lost')
                counts[split+'_prefix_success']+=1
            records.append(dict(split=split,task=row['cell'],root=row['root_key'],anchor=a,
                R0=int(m['success']),R=int(v['success']),R123=R123,
                **{k:anchor[k] for k in ('x','u','gate','h','score','scores','gap')}))
        if len(records)%192==0:print('R20 verified anchors',len(records),flush=True)
    require(len(records)==4608 and len({(r['root'],r['anchor']) for r in records})==4608,'wrong label count')
    d={k:np.asarray([r[k] for r in records],dtype=np.float32 if k in ('x','gate','h','score','scores','gap') else None)
        for k in records[0]}
    dest=ROOT/'labels/sim.npz'
    if not readonly:put(dest,lambda f:np.savez(f,**d),True)
    with np.load(dest,allow_pickle=False) as arrays:
        require(set(arrays.files)==set(d) and all(arrays[k].tobytes()==v.tobytes() for k,v in d.items()),'packed labels drift')
    detail=dict(status='PASS',labels=digest(dest),roots=proof['roots'],counts=dict(counts),sources=archive,
                initial=digest(ROOT/'weights/initial.pt'),N=len(records))
    for split in ('train','dev'):
        mask=d['split']==split;y=(d['R']-d['R0'])[mask]
        detail[split]=dict(n=int(mask.sum()),positive=int((y>0).sum()),negative=int((y<0).sum()),
            nonzero_roots=len(set(d['root'][mask][y!=0])),double_success=int(((d['R']+d['R0'])[mask]==2).sum()),
            double_failure=int(((d['R']+d['R0'])[mask]==0).sum()))
    done=ROOT/'checks/sim_pack.json'
    if not readonly:save(done,detail)
    require(load(done)==detail,'pack certificate')
    print('PASS',len(records),detail['train'],detail['dev'],flush=True)
    return detail

if __name__=='__main__':
    actions={'prepare':prepare,'progress':lambda:print(progress()),'pack':pack,'verify':lambda:pack(True)}
    actions[sys.argv[1]]()
