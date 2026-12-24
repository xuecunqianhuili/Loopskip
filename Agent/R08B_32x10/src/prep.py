"""CPU-only subset of G0. Launch from guard after pressure clears."""
from pathlib import Path as P
import json,os,sys,math,fcntl,subprocess as sp,time
from guard import atomic,digest,read,ROOT,require
import paths, traversal, journal
from paths import need
from journal import locked_asset,encode,hashobj,Journal,dispatch
import paired
def rejects(fn,*args):
    try:fn(*args)
    except (ValueError,KeyError):return
    raise AssertionError(('negative test accepted',fn))
def inputs():
    return paths.plan()[:8]
def fake(w):
    rows=[]
    for r in inputs()[w*4:w*4+4]:
        n=1+10*r['slot'];q=(n+9)//10
        rows.append(dict(**r,id='SYNTHETIC',protocol_hash='fixture',success=True,steps=n,requests=q,
            planning_hashes=[hashobj((r,i)) for i in range(q)],batches=[4]*q,terminal='success',
            stabilized_state_hash=hashobj(r),first_frame_hash=hashobj([r]),actions_hash=hashobj([n,r])))
    batches=[dict(size=4,latency_ms=1.,requests_ms=[None]*i+[1.]*(4-i),active=[False]*i+[True]*(4-i),padding=i) for i in range(4)]
    return rows,batches
def fixture(path):
    return Journal(path,dict(id='SYNTHETIC',config='fixture',protocol='fixture',topology='fixture',
                     weights='fixture',code='fixture',plan=hashobj(inputs())),inputs())
def crash(path,where):
    with fixture(path).exclusive() as j:
        j.commit(0,*fake(0))
        rows,batches=fake(1)
        j.partial(1,0,rows[0])
        if where=='half':os._exit(83)
        def inject(point):
            if point==where:os._exit(83)
        j.commit(1,rows,batches,inject)
    raise AssertionError('fault not hit')
def recovery(base):
    summary={}
    for scenario in ['control','half','written','before','after']:
        path=base/scenario
        if scenario!='control':
            # Parent waits, one active test process. Child exits itself at an explicit fault point.
            result=sp.run([sys.executable,'-B',__file__,'fault',str(path),scenario],timeout=90)
            need(result.returncode==83,'failure injection')
        with fixture(path).exclusive() as j:
            commits=j.recover()
            need(list(commits)==([] if scenario=='control' else [0,1] if scenario=='after' else [0]),('recovery',scenario))
            if scenario in ('half','written','before'):
                rows,batches=fake(1)
                rows[0]['actions_hash']='a'*64
                rejects(j.commit,1,rows,batches)
            for w in range(2):
                if w not in commits:j.commit(w,*fake(w))
            rejects(j.commit,0,*fake(0))
            final=j.recover()
            need(len(final)==2,'missing')
            summary[scenario]=hashobj(final)
            need(summary[scenario]==summary['control'],'replay differs')
    return summary
def stat_tests():
    names={(s,t):s+str(t) for s,t,_ in paths.KEYS}
    rows=[dict(suite=s,task_id=t,task_name=names[s,t],init_state=i,id='test',protocol_hash='protocol',success=False,
               stabilized_state_hash=hashobj((s,t,i))) for s,t,i in paths.KEYS]
    def index(a):return paired.index(a,'protocol',names,'test')
    def alter(**kw):return [dict(rows[0],**kw)]+rows[1:]
    a=index(alter(success=True));b=index(rows)
    rejects(index,rows[1:]);rejects(index,rows+[rows[0]]);rejects(index,alter(protocol_hash='other'))
    rejects(paired.paired,a,index(alter(stabilized_state_hash='f'*64)),paths.KEYS,2000)
    rejects(paired.paired,a,b,paths.KEYS[:-1],2000)
    r=paired.paired(a,b,paths.KEYS,2000)
    need(r['net']==r['W']==1 and r['L']==0 and r['p']==1,'direction')
    rejects(paired.check_counts,dict(r,W=0,L=1))
    for keys,n in ((paths.KEYS,2000),(paths.KEYS[-500:],500)):
        zero=paired.paired(b,b,keys,n)
        need(zero['p']==1 and zero['both_failure']==n and zero['W']==zero['L']==0,'zero')
    three=index([dict(r,success=i<3) for i,r in enumerate(rows)])
    need(paired.paired(three,b,paths.KEYS,2000)['p']==.25,'binomtest')
    tests=[dict(pair=p,scope=s,p=.01) for p in paired.PRIMARY for s in ('all','long')]
    rejects(paired.holm,tests[1:]);paired.holm(tests)
    need(all(r['holm_p']==.08 for r in tests),'holm adjustment')
    need(set(paired.interval([1]*50).values())=={100.},'CI')
    return dict(full=2000,long=500,family=8,p0=1.,p3=.25)
def wiring(base):
    xs=paths.specs()
    expected={k:paths.expected(x) for k,x in xs.items()}
    locked_asset('plans/expected_paths.json',encode(expected))
    traces={}
    for k,x in xs.items():
        y,trace=traversal.forward(x,traversal.Synthetic(x),1,2.)
        need(math.isfinite(y) and trace==expected[k],k)
        traces[k]=trace
        rejects(paths.require_grid,x,[1]*x['n'],[-x['d']]*x['n'],[1.]*x['n'])
    atomic(base/'synthetic_hooks.json',traces)
    rejects(traversal.route,4,[1,2,3,4],-1)
    rejects(traversal.route,4,[1,2,3,5],21)
    a=traversal.Synthetic(xs['A4'])
    tr=traversal.Trace(a.vision,a.action);tr.step()
    tr.write(a.vision[0],[],[]);tr.write(a.vision[1],[],[])
    rejects(tr.read,a.action[0],tr.cache[0][0],tr.cache[1][1])
    for mask in range(1,16):
        active=[bool(mask&(1<<i)) for i in range(4)]
        real=[i if b else None for i,b in enumerate(active)]
        need(dispatch(active,real,lambda i:99,lambda batch:batch)==real,'padding leakage')
    rejects(dispatch,[True]*4,[None]*4,lambda i:99,lambda b:b)
    bad,batches=fake(0)
    batches[0]['latency_ms']=float('inf')
    rejects(journal.validate_batches,bad,batches)
    return hashobj(traces)
def slot_tests():
    import numpy as np
    import waves
    h=waves.bit_hash
    a=np.array([0.,1.],dtype='<f8')
    need(len({h(a),h(a.astype('>f8')),h(a.reshape(1,2)),h(a.astype('<f4')),
        h(np.array([-0.,1.])),h(np.array([0.,np.nextafter(1.,2.)]))})==6,'bit encoding')
    need(h(dict(y=a,x=3))==h(dict(x=3,y=a)),'dict ordering')
    class Worker:
        def reset(self,r):
            self.i=0;self.slot=r['slot'];return dict(x=a.copy(),slot=self.slot),self.slot
        def step(self,cmd):
            need(cmd[0]==self.slot,'wrong slot output')
            self.i+=1
            return self.slot,self.i==[1,10,11,401][self.slot]
    spec=paths.specs()['A4']
    def model(batch):
        raw=np.repeat(np.array(batch,dtype=np.float32)[:,None,None],32,axis=1).repeat(7,axis=2)
        return raw,raw.copy(),dict(vision=4,action=[4]*5),'synthetic'
    def trial():
        rows,batches=waves.run_wave(spec,inputs()[:4],[Worker() for _ in range(4)],model,lambda i:100+i,
                             lambda:None,dict(protocol='synthetic'))
        journal.validate_slots(0,rows,inputs());journal.validate_batches(rows,batches)
        need([r['steps'] for r in rows]==[1,10,11,400] and [r['success'] for r in rows]==[True,True,True,False],'caps')
        need([r['requests'] for r in rows]==[1,1,2,40] and batches[-1]['active']==[False,False,False,True],'masks')
        return rows
    one,two=trial(),trial()
    need(not waves.compare(one,two)['mismatches'],'synthetic repeat')
    two[1]['planning_hashes'][0]='a'*64
    need(waves.compare(one,two)['mismatches']==1,'output mismatch')
    return dict(steps=[1,10,11,400],requests=[1,1,2,40],mismatch_detected=True)
def main(fd):
    require(P.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['PYTHONHASHSEED']=='42')
    require(P('/proc/self/fd/'+fd).resolve()==ROOT/'run.lock')
    fcntl.flock(int(fd),fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(digest('plans/matrix.json')==P('plans/matrix.sha256').read_text().split()[0])
    base=P('checks')/('synthetic-'+str(time.time_ns()));base.mkdir()
    rows=paths.plan()
    paths.check_plan(rows);rejects(paths.check_plan,rows[:-1]);rejects(paths.check_plan,[rows[1]]+rows[1:])
    locked_asset('plans/episode_keys.jsonl',b''.join(encode(r)+b'\n' for r in rows))
    locked_asset('plans/contrasts.json',encode(dict(pairs=paired.PAIRS,primary=paired.PRIMARY,scopes=['all','long'],
        adjustment='Holm',bootstrap_repetitions=10000,seed=42,interaction='M1-M2-M3+A4')))
    checks=dict(directory=str(base),episodes=len(rows),waves=len(rows)//4,configs=len(paths.specs()),wiring=wiring(base),
                recovery=recovery(base),statistics=stat_tests(),slots=slot_tests(),kind='CPU_SYNTHETIC_ONLY',G0='PENDING_REAL_HOOKS_AND_RESTART')
    checks['hashes']={str(p):digest(p) for p in [*P('src').glob('*.py'),*P('plans').glob('*')] if p.is_file()}
    atomic(base/'passed.json',checks)
    atomic('checks/prep.json',checks)
if __name__=='__main__':
    if sys.argv[1]=='fault':
        p=P(sys.argv[2]).resolve()
        require(p.is_relative_to(ROOT/'checks') and p.parent.name.startswith('synthetic-'))
        crash(p,sys.argv[3])
    else:main(sys.argv[1])
