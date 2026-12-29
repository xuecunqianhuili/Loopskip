"""A verified B1 ledger. Start a fresh native simulator and verify every command it consumes."""
from base19 import *
from rollup import complete,protocol,dest
import recovery19 as recovery, dev200
import contextlib,functools,sys,importlib.util,socket,io,fcntl
from multiprocessing.connection import Connection
import numpy as np
from worker import describe as raw,native
G='robocasa_gr1';T='robotwin'
B={G:'gr1',T:'twin'}
N={G:50,T:2}
PAIR='benchmark task condition trial env_seed noise_seed limit valid_ordinal slot B scene_seed instruction initial_id initial_obs'.split()
@functools.lru_cache(None)
def sim(d):
    path=(V1/'gr1_render/v1' if d==G else A/'robotwin')/'simulator.py'
    s=importlib.util.spec_from_file_location('r19a_'+d,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    m.protocol()
    return m
@functools.lru_cache(None)
def layout(d):
    r=sim(d).protocol()['layout']
    check(sha(r['path'])==r['sha256'],'scene layout')
    a=signed(r['path']);check(len(a)==TOTAL[d],'layout size')
    check(all((r['cell'],r['trial'])==divmod(i,N[d]) and r['noise_seed']==42 and r['B']==1 and r['slot']==0 for i,r in enumerate(a)),'layout order')
    return a
def key(row):return f"{row['cell']:03}-{row['trial']:03}"
def trial(row,s):
    return dict(row,**{k:s[k] for k in ('scene_seed','instruction','initial_id','initial_obs')})
def pair(row,s):
    t=trial(row,s)
    return sig(dict(scene=sig(s),trial={k:t[k] for k in PAIR}))
def binding(d,c):
    return dict(split=dev200.lock_split() if d==T else None,original=recovery.source() if recovery.resumed(d,c) else None,domain=d,case=c,route='E-'+c,weight=model(d),protocol=sha(protocol(d)),N=2,H=32,B=1,d=.5,
                code={k:sha(A/'src'/k) for k in ('paths19.py','service19.py','episodes19.py')})
def scene_path(d,k):return A/'results'/d/'scenes'/(k+'.json')
def row_path(d,c,k):return dest(d,c)/'rows'/(k+'.json')
def freeze(p,x):write(p,dict(sha256=sig(x),data=x),seal=True)
def check_first(d,row,obs,text,meta):
    k=key(row);b=B[d]
    s=dict(meta,instruction=text,initial_obs=raw(b,obs),fields=raw(b,obs,True))
    check(s['initial_id'] and text and s['scene_seed'] is not None,'scene identity')
    try:
        check(sim(d).check_scene(k,s)==sig(s),'scene digest')
        freeze(scene_path(d,k),s)
    except Exception:
        write(A/'checks'/d/'drift'/f'{k}-{time.time_ns()}.json',s)
        raise
    return s
def inputs_path(d,k):return A/'latency'/d/'inputs'/(k+'.npz')
def archive(d,row,obs):
    if row['trial']>=(5 if d==G else 1):return
    p=inputs_path(d,key(row));buf=io.BytesIO()
    def flat(v,prefix=''):
        if isinstance(v,dict):
            for a in sorted(v):yield from flat(v[a],prefix+'/'+a)
        else:
            a=np.asarray(v);check(a.dtype.kind!='O','input dtype')
            yield prefix[1:],a
    np.savez_compressed(buf,**dict(flat(obs)))
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(buf.getvalue());f.flush();os.fsync(f.fileno())
    try:
        try:os.link(f.name,p)
        except FileExistsError:check(sha(p)==sha(f.name),'different archived input')
    finally:Path(f.name).unlink()
    write(p.with_suffix('.json'),dict(sha256=sha(p),scene=sha(scene_path(d,key(row))),identity=row),seal=True)
def b1_inputs(domain):
    d=domain;out=[]
    for r in layout(d):
        if r['trial']>=(5 if d==G else 1):continue
        k=key(r);p=inputs_path(d,k);s=signed(scene_path(d,k))
        check(read(p.with_suffix('.json'))==dict(sha256=sha(p),scene=sha(scene_path(d,k)),identity=r),'archive')
        obs={}
        with np.load(p,allow_pickle=False) as z:
            for name in z:
                v=obs;*dirs,last=name.split('/')
                for a in dirs:v=v.setdefault(a,{})
                v[last]=z[name]
        check(raw(B[d],obs)==s['initial_obs'] and sim(d).check_scene(k,s)==sig(s),'B1 input')
        out.append(dict(input_id=pair(r,s),task=r['task'],mode=r['condition'],obs=obs,text=s['instruction']))
    check(len(out)==len({x['input_id'] for x in out})==(120 if d==G else 100),'B1 coverage')
    return out

@contextlib.contextmanager
def stream(d,dev,cell,start,end,gate=False):
    b=B[d];r=layout(d)[cell*N[d]+start]
    check(0<=start<end<=N[d],'range')
    with tempfile.TemporaryDirectory(dir=A/'tmp',prefix=d+'-') as temp:
        env=sim(d).prepare(Path(temp),dev)
        x,y=socket.socketpair()
        script='set -eu; source "$OUT/src/'+b+'_env.sh"; exec "$OUT/env/'+b+'/bin/python" -u "$OUT/src/bridge.py" "$@"'
        proc=subprocess.Popen(['bash','-c',script,'R19A-sim',str(y.fileno()),b,r['task'],r['condition'],str(end),str(start),'step0' if gate else 'full'],
                cwd=temp,env=env,pass_fds=[y.fileno()])
        y.close();link=Connection(x.detach())
        try:yield link
        finally:
            link.close()
            try:code=proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.terminate();code=proc.wait()
            check(code==0,f'simulator exited {code}')
def get_input(d,dev,cell,i=0):
    with stream(d,dev,cell,i,i+1,True) as link:
        tag,n,cmd,obs,text,meta=link.recv()
        check(tag=='plan' and n==i and not cmd,'first event')
        link.send(None);check(link.recv()==('done',),'unexpected simulation')
    r=layout(d)[cell*N[d]+i]
    s=check_first(d,r,obs,text,meta)
    archive(d,r,obs)
    return dict(obs=obs,text=text,k=key(r),scene_sha256=sig(s))
def gate(d,dev,engine):
    proofs=[]
    if d==G:
        for _ in range(2):
            with tempfile.TemporaryDirectory(dir=A/'tmp',prefix='cold-') as temp:
                proofs.append(sim(d).replay(temp,dev))
        check(proofs[0]==proofs[1],'003-001 cold replay')
    if d==T:
        rows=layout(d)
        cells=[next(r['cell'] for r in rows if r['condition']==mode) for mode in ('clean','randomized')]
        targets=[(cells[0],0),(cells[1],0),(cells[1],1)]
    else:targets=[(0,0),(3,1)]
    tests=[]
    for cell,i in targets:
        item=get_input(d,dev,cell,i)
        test=engine.gate(item['obs'],item['text'])
        kind='cold reset'
        if d==T:
            # Reconstruct the exact same trial in a fresh process, including ordinal 1 after a restart.
            replay=get_input(d,dev,cell,i)
            check(item['scene_sha256']==replay['scene_sha256'] and replay['text']==item['text'],'Dev200 repeated reset')
            second=engine.gate(replay['obs'],replay['text'])
            check(sig(second)==sig(test),'Dev200 repeated control')
            kind='Dev200 independent reset and first command, unscored'
            proofs.append(dict(cell=cell,trial=i,digest=sig(test),repeat=sig(second),resume=i>0))
        tests.append(dict(test=test,id=item['k'],scene=item['scene_sha256'],source=kind,scored=False))
    check(tests[0]['test']['noise']==tests[1]['test']['noise'],'fixed noise')
    doc=dict(status='PASS',weight=model(d),time=now(),protocol_sha256=sha(protocol(d)),domain=d,device=dev,tests=tests,
             bad_scene_replay=proofs,code=binding(d,'F60')['code'],backend=engine.key,noise=tests[0]['test']['noise']['sha256'])
    folder=A/'checks'/d
    write(folder/'gates'/(dev['uuid']+'.json'),doc,seal=True)
    if not (folder/'gate.json').exists():write(folder/'gate.json',doc,seal=True)
def validate(d,c,r,manifest):
    k=key(r);s=signed(scene_path(d,k));t=trial(r,s)
    check(sim(d).check_scene(k,s)==sig(s),'prior scene')
    p=row_path(d,c,k)
    a=signed(p)
    check(a['sig']==sig(manifest) and a['id']==k and a['trial']==t and a['pairing_key']==pair(r,s) and a['route']=='E-'+c and a['scene_digest']==sig(s),'signed identity')
    g=read(A/'checks'/d/'gates'/(a['hardware']['uuid']+'.json'))
    check(g['status']=='PASS' and g['code']==manifest['code'] and a['gate']==sig(g) and g['device']==a['hardware'] and g['protocol_sha256']==manifest['protocol'],'gate identity')
    plans=a['plans'];q=len(plans);steps=a['steps'];e=12 if d==G else 24
    check(type(a['success']) is bool and 0<steps<=t['limit'] and q==a['queries']==a['graph_replays'] and q>0,'counts')
    check(steps==len(a['commands'])==sum(j['executed'] for j in plans) and all(j['executed']==e for j in plans[:-1]) and 0<plans[-1]['executed']<=e,'commands')
    check(plans[0]['raw_sha256']==t['initial_obs'] and all(j['noise']==g['noise'] and j['action'] and j['seconds']>0 for j in plans),'request')
    check(a['planning_s']==sum(j['seconds'] for j in plans) and 0<a['planning_s']<=a['episode_s'],'time')
    if d==G:check(a['termination'] in ('horizon','terminated','truncated'),'gr1 stop')
    else:check((a['success'] and a['termination']=='success') or (not a['success'] and a['termination']=='step_limit' and steps==t['limit']),'twin stop')
    return a
def collect(d,c):
    manifest=read(dest(d,c)/'signature.json');check(manifest==binding(d,c),'binding')
    rows=[]
    old=recovery.frozen() if recovery.resumed(d,c) else {}
    for r in layout(d):
        if key(r) in old:
            check(not row_path(d,c,key(r)).exists(),'overlap with sealed R13 ledger')
            rows.append(recovery.check_original(r))
            continue
        a=validate(d,c,r,manifest)
        path=row_path(d,c,key(r))
        rows.append(dict({k:v for k,v in a.items() if k not in ('plans','commands')},file=str(path),file_sha256=sha(path)))
    out=dest(d,c)/'episodes.jsonl'
    write(out,''.join(canon(x)+'\n' for x in rows),seal=True)
    complete(d,c,out,sha(out),len(old))
def run(j,dev,engine):
    import torch
    from paths19 import describe
    d=j['domain'];c=j['case'];cell=j['cell'];start=j['start'];stop=j['stop']
    check(c in CASES and 0<=start<stop<=N[d],'unapproved route')
    old=recovery.frozen() if recovery.resumed(d,c) else {}
    check(cell in __import__('service19').harness.shard(list(range(TOTAL[d]//N[d])),16,cell%16),'cell assignment')
    m=binding(d,c)
    write(dest(d,c)/'signature.json',m,seal=True)
    gate=read(A/'checks'/d/'gates'/(dev['uuid']+'.json'))
    check(gate['status']=='PASS' and gate['weight']==model(d) and gate['protocol_sha256']==m['protocol'] and gate['device']==dev and gate['code']==m['code'] and gate['backend']==engine.key,'gate binding')
    rows=layout(d)[cell*N[d]:(cell+1)*N[d]]
    for r in rows[:start]:
        if key(r) in old:recovery.check_original(r)
        else:validate(d,c,r,m)
    check(not any(row_path(d,c,key(r)).exists() or key(r) in old for r in rows[start:]),'gap or duplicate')
    i=start;plans=[];sent=[];expected=None
    begin_setup=time.perf_counter()
    with stream(d,dev,cell,start,stop) as link:
        while True:
            t_wait=time.perf_counter()
            event=link.recv()
            t_recv=time.perf_counter()
            if plans:simulation+=t_recv-t_wait
            if event[0]=='done':
                check(i==stop and not plans,'short stream')
                break
            tag,n,commands,*payload=event
            check(n==i and i<stop,'ordinal')
            r=rows[i];k=key(r)
            if expected is None:check(not commands,'unexpected control')
            else:
                check(0<len(commands)<=len(expected) and (tag=='commit' or len(commands)==len(expected)),'command count')
                for q,(trial_id,x) in enumerate(commands):
                    check(trial_id==i and x.dtype==expected.dtype and x.shape==expected[q].shape and x.tobytes()==expected[q].tobytes(),'actual controller command')
                    sent.append(describe(x)['sha256'])
                plans[-1]['executed']=len(commands);expected=None
            if tag=='commit':
                success,steps,termination=payload
                value=dict(sig=sig(m),domain=d,route='E-'+c,id=k,cell=cell,task=r['task'],mode=r['condition'],trial_index=i,trial=trial(r,s),
                           pairing_key=pair(r,s),scene_digest=sig(s),commands=sent,plans=plans,steps=steps,queries=len(plans),success=success,
                           termination=termination,planning_s=sum(x['seconds'] for x in plans),episode_s=time.perf_counter()-begin,
                           finished=now(),finished_s=time.time(),setup_s=setup,simulation_wait_s=simulation,hardware=dev,producer_pid=os.getpid(),gate=sig(gate),graph_replays=engine.graphs[c].count-before)
                check(steps==len(sent) and 0<steps<=r['limit'] and type(success) is bool and value['queries']==value['graph_replays'],'commit')
                freeze(row_path(d,c,k),value);validate(d,c,r,m)
                print(now(),'committed',d,c,k,steps,flush=True)
                i+=1;plans=[];sent=[];begin_setup=time.perf_counter();link.send('ack');continue
            check(tag=='plan','event')
            obs,text,meta=payload
            if not plans:
                setup=t_recv-begin_setup
                simulation=0.
                s=check_first(d,r,obs,text,meta)
                archive(d,r,obs)
                engine.episode=k
                before=engine.graphs[c].count if c in engine.graphs else 0
                begin=time.perf_counter()
            check(meta['initial_id']==s['initial_id'] and text==s['instruction'] and meta['scene_seed']==s['scene_seed'],'identity')
            rawsha=raw(B[d],obs)
            torch.cuda.synchronize();ts=time.perf_counter()
            cmd,meta=engine.predict(c,obs,text)
            torch.cuda.synchronize()
            plans.append(dict(raw_sha256=rawsha,seconds=time.perf_counter()-ts,**meta))
            expected=native(B[d],cmd,s)
            link.send(cmd)

def main(j):
    import torch
    from service19 import Engine
    d=j['domain'];uuid=os.environ['CUDA_VISIBLE_DEVICES']
    check(os.getenv('R19A_LEASE') and torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uuid,'lease')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==uuid)
    check(d in TOTAL and j['stage'] in ('score','gate'),'bad scope')
    if d==T:dev200.envelope(j)
    sim(d).protocol()
    eng=Engine(d)
    try:
        if j['stage']=='gate':gate(d,dev,eng)
        elif d==T:
            for task in j['items']:
                check(dev200.lock_split()==j['dev200'],'split changed')
                check(task==dev200.batch()[0],'out-of-order pair')
                run(dict(j,**task),dev,eng)
        else:run(j,dev,eng)
    finally:eng.close()
if __name__=='__main__':main(json.loads(sys.argv[1]))
