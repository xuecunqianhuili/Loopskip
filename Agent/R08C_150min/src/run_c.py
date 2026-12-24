"""Four independent C jobs. B policy, immutable wave and G3 protocol."""
import time,os,sys,subprocess as sp,traceback,json,fcntl
from pathlib import Path as P
from guard import ROOT,B,read,atomic,log,digest,now
from paths import need,expected,specs,check_plan
from runner import elapsed,permit,group_allowed
from journal import encode,hashobj,decode,locked_asset,Journal,same_outcome
import waves
from worker import subset
plan=[decode(l) for l in P('plans/episodes.jsonl').read_bytes().splitlines()]
topo=read('plans/topology.json')
matrix=read('plans/diagnostic.json')['queue']
noise=read('plans/noise.json')
base=P('checks')/('session-'+str(time.time_ns()))
base.mkdir()
def phase(current,phase,**extra):
    r=dict(current=current,phase=phase,session=str(base),phase_since=now(),**extra)
    atomic('runtime/progress.json',r);log('phases',r);print(now(),r,flush=True)
def signature(x):
    s=read(B/'checkpoints'/x['base']/'signature.json')
    return dict(s,id=x['id'],config=hashobj(x),source_code=s['code'],code=hashobj(read('plans/ready.json')),base=x['base'],noise=noise[str(x['noise_seed'])]['sha256'])
def verify():
    permit();check_plan(plan)
    need(read('checks/history.json')['passed'] and read('checks/preflight.json')['status']=='PASS' and read('checks/g0.json')['masks']['mismatch_detected'],'audits')
    for f,h in read('plans/ready.json').items():need(digest(f)==h,('changed',f))
    for j,x in enumerate(matrix):
        orig='A'+str(j%2)
        need(x==dict(specs()[orig],id='D'+str(j),base=orig,noise_seed=42+j//2,env_seed=42),'spec')
        s=signature(x)
        need(s['plan']==hashobj(plan) and s['protocol']==hashobj(read('plans/protocol.json')) and s['topology']==hashobj(topo),'pairing signature')
        need(s['weights']==hashobj(read('weights/'+orig+'.json')) and expected(x)==read('plans/expected_paths.json')[orig],'weights/path')
        P('checks',x['id']).mkdir(exist_ok=True)
def launch(x,d,st,trial,**kw):
    permit()
    dst=trial/st
    dst.mkdir(exist_ok=True,parents=True)
    path=dst/('worker-'+str(d['worker'])+'.json')
    job=path.with_suffix('.job')
    atomic(job,dict(output=str(path),spec=x,id=x['id'],signature=signature(x),worker=d['worker'],stage=st,trial=str(trial),**kw))
    with path.with_suffix('.log').open('x') as f:
        p=sp.Popen([sys.executable,'-Bu','src/worker.py',str(job)],stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,pass_fds=(kw['lockfd'],) if 'lockfd' in kw else (),
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=d['uuid'],MUJOCO_EGL_DEVICE_ID=str(d['index'])))
    log('workers',dict(pid=p.pid,job=str(job),id=x['id'],worker=d['worker'],uuid=d['uuid'],stage=st))
    return p,path
def collect(active):
    while any(p.poll() is None for p,path in active):
        permit();time.sleep(.35)
    failed=[str(path.with_suffix('.log')) for p,path in active if p.wait()!=0]
    need(not failed,('workers',failed))
    return [read(path) for p,path in active]
def structure():
    phase('D0,D1,D2,D3','Step-0 real native reference')
    workers=[launch(x,topo[2+j],'structure',base/x['id']) for j,x in enumerate(matrix)]
    for x,r in zip(matrix,collect(workers),strict=True):
        i=x['id'];assertion=noise[str(x['noise_seed'])]['reference']
        for example,old in zip(r['examples'],read(B/'checks'/x['base']/'structure.json')['examples'],strict=True):
            need(example['reference']['noise']==[assertion,assertion,0.],'noise')
            need(example['trace']==expected(x) and example['hook']==old['hook'] and example['d']==[.5,.5],'hooks')
            if x['noise_seed']==42:
                need(example['output']==old['output'] and example['reference']==old['reference'],('historical G1',i))
        atomic('checks/'+i+'/structure.json',dict(r,signature=signature(x),historical_input=digest('checks/b1_inputs.npz')))
def g3(x):
    i=x['id'];sig=signature(x)
    trial=base/i
    phase(i,'G3 pass 1')
    a=collect([launch(x,d,'pass1',trial) for d in topo])
    phase(i,'G3 pass 2')
    b=collect([launch(x,d,'pass2',trial) for d in topo])
    first=sum([r['evidence'] for r in a],[])
    second=sum([r['evidence'] for r in b],[])
    check=waves.compare(first,second)
    keys=[[r['wave'],r['slot']] for r in first]
    need(keys==read(B/'checks'/x['base']/'determinism.json')['keys'] and len(first)==112,'G3 keys')
    need(all(len(r['prior'])==1 and len(r['recovered'])==4 for r in b),'G3 restart')
    need(all(r['noise_hash']==sig['noise'] and r['first_action_hash']==r['command_hashes'][0] and len(r['command_hashes'])==r['steps'] for r in first+second),'G3 commands')
    padwaves=sum(len(set(r['requests'] for r in first[j:j+4]))>1 for j in range(0,112,4))
    need(padwaves>0,'G3 missing padding')
    check.update(keys=keys,signature=sig,first=hashobj(first),second=hashobj(second),workers=7,trial=str(trial),padding_waves=padwaves)
    atomic(trial/'determinism.json',check);atomic('checks/'+i+'/determinism.json',check)
    need(not check['mismatches'] and check['first']==check['second'],'G3 mismatch')
    atomic('checks/'+i+'/gates.json',dict(G0='PASS',G1='PASS',G2='PASS',G3='PASS',trial=str(trial),signature=sig))
def formal(x):
    i=x['id'];sig=signature(x);dst=P('checkpoints')/i
    group_allowed();verify()
    with Journal(dst,sig,plan).exclusive() as journal:
        known=journal.recover()
        phase(i,'formal',formal_start=time.monotonic(),prior=4*len(known))
        active=[]
        for d in topo:
            todo=[w for w in range(d['worker'],500,7) if w not in known]
            if todo:active.append(launch(x,d,'formal',base/i,todo=todo,lockfd=journal.lock.fileno()))
        collect(active)
        records=[];count=0;pad=0;trace=hashobj(expected(x))
        for w in range(500):
            rec=journal.checked(w,dst/f'wave-{w:04d}.json')
            for r in rec['body']['results']:
                need(r['noise_hash']==sig['noise'] and r['noise_seed']==x['noise_seed'] and r['first_action_hash']==r['command_hashes'][0] and len(r['command_hashes'])==r['steps'],'commands')
                records.append(dict(r,signature=sig,commit_hash=rec['sha256']))
            for r in rec['body']['batches']:
                need(r['noise_hash']==sig['noise'] and r['trace_hash']==trace and r['measured_shapes']==dict(vision=4,action=[4,4]),'request proof')
                count+=1;pad+=r['padding']
        need(len(records)==2000 and count*4==sum(r['requests'] for r in records)+pad and len(list(dst.glob('wave-*.json')))==500,'count')
        path=P('results')/i;path.mkdir(exist_ok=True)
        locked_asset(path/'episodes.jsonl',b''.join(encode(r)+b'\n' for r in records))
        hist=[decode(l) for l in (B/'results'/x['base']/'episodes.jsonl').read_bytes().splitlines()]
        fields=['stabilized_state_hash','first_frame_hash']
        if x['noise_seed']==42:fields+=['planning_hashes','actions_hash','steps','terminal','success']
        differences=[]
        for r,t in zip(records,hist,strict=True):
            need(all(r[k]==t[k] for k in ('suite','task_id','init_state','slot','wave','worker','uuid','egl','protocol_hash')),'pair keys')
            diff=[k for k in fields if r[k]!=t[k]]
            if diff:differences.append(dict(wave=r['wave'],slot=r['slot'],fields=diff))
        atomic('checks/'+i+'/formal.json',dict(utc=now(),batches=count,pad=pad,rows=len(records),hash=digest(path/'episodes.jsonl'),differences=differences))
        phase(i,'finished',differences=len(differences))
        return bool(differences)
def main():
    verify();group_allowed();structure()
    drift=False
    for x in matrix:
        i=x['id']
        if drift and i in ('D2','D3'):sys.exit(42)
        if P('checks',i,'formal.json').exists():
            known=read('checks/'+i+'/formal.json')
            need(known['hash']==digest('results/'+i+'/episodes.jsonl'),'completed signature')
            drift|=bool(known['differences']);continue
        group_allowed();g3(x);drift|=formal(x)
        rc=sp.run([sys.executable,'-Bu','src/stats_c.py']).returncode
        if rc:print('diagnosis incomplete',rc,flush=True)
    if drift:sys.exit(42)
    phase('D3','finished')
if __name__=='__main__':main()
