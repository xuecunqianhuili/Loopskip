"""Seed/anchor manifests and isolation fence for GR1. Writes are confined to R20."""
import tempfile, subprocess, os, json, pathlib, sys, time, fcntl, concurrent.futures
from simfinger20 import ROOT,A,R19,SRC,FRESH,RESET,sig,sha,canon,require
from pathlib import Path
B=ROOT.parent/'R13B/robocasa_gr1/official_e_fp32/eval'
OFF=ROOT.parents[1]/'third_git/LoopedWAM'
P=ROOT/'plans'
def private(temp,dev=None):
    root=Path(temp).resolve()
    require(root.is_relative_to(ROOT/'tmp') and not any(root.iterdir()),'private runtime')
    for d in ('src','env','eval','home','cache','run','checks','tmp'):
        (root/d).mkdir(mode=0o700)
    (root/'env/gr1').symlink_to(A/'env/gr1',target_is_directory=True)
    for dst,src in [('src/gr1_env.sh','sim_env.sh'),('src/bridge.py','sim_entry.py'),('eval/precision.py','precision.py')]:
        (root/dst).symlink_to(B/src)
    env=dict(os.environ,OUT=str(root),D=str(root),A=str(A),OFF=str(OFF),BENCH='robocasa_gr1',
             CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
    env.pop('R13_RENDER_AUDIT',None)
    env.pop('MUJOCO_EGL_DEVICE_ID',None)
    if dev is not None:
        (root/'checks/devices.json').write_text(json.dumps([dev]))
        env.update(CUDA_VISIBLE_DEVICES=dev['uuid'],MUJOCO_EGL_DEVICE_ID=str(dev['egl']),
                   R13_GPU=str(dev['id']),R13_VK=str(dev['vk']))
    return env

SCRIPT='set -eu; source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"'
def stream(cell,seed,n):
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='simreset-') as t:
        args=['bash','-c',SCRIPT,'r20reset',str(SRC/'simfinger20.py'),str(cell),str(seed),str(n)]
        r=subprocess.run(args,env=private(t),cwd=t,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if r.returncode:
            print(r.stdout[-4000:]);r.check_returncode()
        items=[json.loads(s[12:]) for s in r.stdout.splitlines() if s.startswith('fingerprint ')]
        require(len(items)==n,'short reset stream')
        return items


COUNT={'official':50,'engineering':1,'train':48,'dev':16}
FINGER=('initial_id','layout','movable')
def read(p):return json.loads(Path(p).read_bytes())
def load(p):
    obj=read(p)
    require(sig(obj['data'])==obj['sha256'],f'bad seal {p}')
    return obj['data']
def digest(p):return sha(Path(p).read_bytes())
def save(p,value):
    p=Path(p).resolve()
    require(p.is_relative_to(ROOT),'write boundary')
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    data=(canon(dict(data=value,sha256=sig(value)))+'\n').encode()
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    try:
        try:os.link(f.name,p)
        except FileExistsError:require(p.read_bytes()==data,f'signature collision {p}')
        fd=os.open(p.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:Path(f.name).unlink(missing_ok=True)
def seed_for(cell,split):return 0 if split=='official' else 1+int(sig([20042,'robocasa_gr1',split,cell])[:10],16)%4_000_000
def anchors(key):return [20*j+int(sig([17043,key,j]),16)%20 for j in range(3)]
def path(cell,split):
    return P/'sim_fingerprints_v2'/f'{cell:03d}-{split}.json'
def prepare_one(cell,split):
    start=time.time()
    p=path(cell,split);seed=seed_for(cell,split);n=COUNT[split]
    bind=dict(worker=digest(SRC/'simfinger20.py'),official=digest(RESET),cell=cell,split=split,seed=seed,n=n)
    if not p.exists():
        data=stream(cell,seed,n)
        save(p,dict(bind=bind,items=data))
    result=load(p)
    require(result['bind']==bind and len(result['items'])==n,'reset signature')
    print(time.ctime(),cell,split,n,round(time.time()-start,1),flush=True)
    return result['items']
def merge(cell):
    seen={k:set() for k in FINGER}
    groups={}
    rejected=[]
    for split,n in COUNT.items():
        group=groups[split]=[]
        items=load(path(cell,split))['items']
        index=0
        while len(group)<n:
            if index>=len(items):items=stream(cell,seed_for(cell,split),index+1)
            row=items[index];index+=1
            require(row['cell']==cell and row['ordinal']==index-1 and row['seed']==seed_for(cell,split),'bad identity')
            duplicate=[k for k in FINGER if row[k] in seen[k]]
            if duplicate and split!='official':
                rejected.append(dict(split=split,fields=duplicate,row=row))
                continue
            for k in FINGER:seen[k].add(row[k])
            key=sig([20042,split,cell,row['seed'],row['ordinal']])
            group.append(dict(row,root_key=key,split=split,index=len(group),anchors=anchors(key)))
    # R17 hash sampling with at least one null per task. Additional engineering replay checks all thirds.
    all_train=groups['train']+groups['dev']
    candidates=[(int(sig([17044,r['root_key']]),16),r) for r in all_train]
    for _,r in [v for v in candidates if v[0]%100==0] or [min(candidates,key=lambda pair:pair[0])]:
        r['null_j']=int(sig([17045,r['root_key']]),16)%3
    result=dict(groups={k:v for k,v in groups.items() if k!='official'},rejected=rejected,
                sources={split:digest(path(cell,split)) for split in COUNT})
    save(P/'sim_roots'/f'{cell:03d}.json',result)
    return result
def prepare():
    with (ROOT/'state/sim_prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        seeds=[seed_for(c,s) for c in range(24) for s in COUNT if s!='official']
        require(len(set(seeds))==len(seeds),'seed collision')
        # One native constructor per stream, running at reduced priority. Parallelism based on available CPU.
        threads=len(os.sched_getaffinity(0))
        workers=max(1,int(threads*.5))
        print('cpu',threads,'workers',workers,flush=True)
        todo=[(c,s) for c in range(24) for s in COUNT]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            pending={ex.submit(prepare_one,c,s):(c,s) for c,s in todo}
            done=[0]*24
            for f in concurrent.futures.as_completed(pending):
                c,s=pending[f];f.result();done[c]+=1
                if done[c]==len(COUNT):
                    merge(c);print('cell ready',c,flush=True)
        cells=[merge(c) for c in range(24)]
        rows=[row for split in ('train','dev','engineering') for cell in cells for row in cell['groups'][split]]
        require(len(rows)==len(set(x['root_key'] for x in rows))==1560,'root count')
        save(P/'sim_roots.json',rows)
        save(ROOT/'checks/sim_disjoint.json',dict(status='PASS',roots=digest(P/'sim_roots.json'),
             fields=FINGER,per_task=COUNT,cells=[digest(P/'sim_roots'/f'{c:03d}.json') for c in range(24)],
             nulls=sum('null_j' in row for row in rows),rejected=sum(len(c['rejected']) for c in cells)))
if __name__=='__main__':prepare()
