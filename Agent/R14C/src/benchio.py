"""Lossless, durable timing logs and reading of immutable first planning inputs."""
import csv, fcntl, hashlib, io, json, os, uuid
from contextlib import contextmanager
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]
if D.name!='R14C' or not __debug__: raise RuntimeError("R14C timing requires assertions")
RES=D/'results/bench'
HIST=D.parent/'R14B'
HIST_SHA='66c9c05d3bcb88b5e7bb6cc7fa4c8ab9a744650493d8439ae804186f867515b7'
CHECK=D/'checks'
PLAN=D/'plans'
F5='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def canonical(obj):return sha(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
def read(path):return json.loads(Path(path).read_bytes())
def store(path,obj,*,replace=False):
    path=Path(path).resolve()
    assert path.is_relative_to(D)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.suffix=='.csv':
        f=io.StringIO(newline='')
        w=csv.DictWriter(f,list(obj[0]),lineterminator='\n');w.writeheader();w.writerows(obj)
        b=f.getvalue().encode()
    elif isinstance(obj,str):b=obj.encode()
    else:b=(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    tmp=path.parent/f'.{path.name}.{uuid.uuid4().hex}.part'
    with tmp.open('xb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    assert tmp.read_bytes()==b
    if path.exists() and not replace:
        assert path.read_bytes()==b,f'conflicting bench artifact {path}'
        tmp.unlink()
    else:
        os.replace(tmp,path)
        d=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    return sha(b)
@contextmanager
def hold(name):
    with (D/'runtime'/f'{name}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def raw_sha(a):
    return sha(np.asarray(a,dtype='<f4').tobytes())
def source_wave(w):
    return HIST/'checks/first'/f'wave_{w:03}.npz',HIST/'recordings'/'F60'/f'wave_{w:03}.json'
def sample(w,protocol):
    path,formal=source_wave(w)
    with np.load(path,allow_pickle=False) as z:
        assert {'agentview','wrist','states','tasks'}<=set(z.files)
        data=list(zip(z['agentview'],z['wrist'],z['states'],map(str,z['tasks']),strict=True))
    wave=read(formal)
    assert canonical(wave['rows'])==wave['sha256']
    assert wave['execution']['stage']=='formal'
    slots=protocol['waves'][w]['slots']
    assert len(data)==len(slots)==len(wave['rows'])==4
    samples=[]
    for (a,b,s,t),r,slot in zip(data,wave['rows'],slots,strict=True):
        assert r['wave']==w and all(r[k]==v for k,v in slot.items())
        assert r['model_sha256']==F5 and r['noise_sha256']==NOISE and r['case']=='F60'
        assert a.shape==b.shape==(256,256,3) and a.dtype==b.dtype==np.uint8 and s.shape==(8,) and np.isfinite(s).all()
        rgb=sha(a.tobytes()+b.tobytes())
        assert rgb==r['first_frame_sha256']==r['rgb_sha256'][0]
        assert raw_sha(s)==r['proprio_sha256'][0]
        assert r['input_sha256'][0]==canonical([rgb,raw_sha(s),t,0,0.0])
        samples.append(dict(**slot,wave=w,first_frame=rgb,input_sha256=r['input_sha256'][0],raw_plan=r['raw_plan_sha256'][0],command=r['plan_sha256'][0],normalized=r['normalized_sha256'][0]))
    return data,dict(samples=samples,wave=w,inputs=digest(path),formal=digest(formal))
CASES=('BS5-90','P90-B','F150','BS2-42','P42','F60')
PHASES=('b1','profile1','profile4')
TASKS=D.parent/'R10F/checks/eval_tasks.json'
MANIFEST=CHECK/'bench/b1_inputs.json'
RAW=RES/'bench_raw'
def sealed(path):
    assert digest(path)==path.with_suffix('.sha256').read_text().split()[0]
    return read(path)
def save_seal(path,data):
    h=store(path,data)
    store(path.with_suffix('.sha256'),f'{h}  {path.relative_to(D)}\n')
    return h
def rotation(j):
    shift=(j//2)%len(CASES)
    order=CASES[shift:]+CASES[:shift]
    return list(reversed(order) if j%2 else order)
def catalog():
    protocol=read(HIST/'plans/waves.json')['protocol']
    assert digest(TASKS)==protocol['tasks_sha256']
    assert canonical(protocol)==read(HIST/'checks/protocol.json')['spec']['protocol_sha256']
    tasks=read(TASKS)['tasks']
    b4=[]; lookup={}
    for w in protocol['waves']:
        selected=[s for s in w['slots'] if s['episode'] in (0,17,34)]
        if selected:b4.append(w['wave'])
        for s in selected:lookup[s['suite'],s['task_id'],s['episode']]=(w['wave'],s['slot'])
    b1=[]
    for ep in (0,17,34):
        for t in tasks:
            w,i=lookup[t['suite'],t['task'],ep]
            b1.append((w,i,t['language']))
    assert len(b1)==len(lookup)==120 and len(set(b4))==len(b4)==48
    return protocol,b1,b4
def prepare():
    protocol,b1,b4=catalog()
    waves={w:sample(w,protocol) for w in b4}
    singles=[];main=[]
    for j,(w,i,t) in enumerate(b1):
        data,evidence=waves[w]
        assert data[i][3]==t
        singles.append([data[i]])
        main.append(dict(round=j,**evidence['samples'][i],task=t,order=rotation(j)))
    batches=[waves[w][0] for w in b4]
    groups=[dict(round=j,order=rotation(j),**waves[w][1]) for j,w in enumerate(b4)]
    assert len({r['input_sha256'] for r in main})>0
    assert len(set(q['suite'] for batch in groups for q in batch['samples']))==4
    prior=HIST/'plans/b1_inputs.json'
    assert digest(prior)==HIST_SHA==read(HIST/'checks/bench.json')['manifest_sha256']
    archive=sealed(prior)
    original={(r['suite'],r['task_id'],r['episode']):r for r in archive['b1']}
    assert len(original)==len(main)==120
    for r in main:
        q=original[r['suite'],r['task_id'],r['episode']]
        assert dict(q,order=r['order'],round=r['round'])==r
    for r,q in zip(groups,archive['b4'],strict=True):assert dict(q,order=r['order'])==r
    d=dict(tasks_sha256=digest(TASKS),archive_manifest=HIST_SHA,protocol_sha256=canonical(protocol),
        model_sha256=F5,noise_sha256=NOISE,b1=main,b4=groups)
    return d,dict(b1=singles,profile1=singles,profile4=batches)
def dataset():
    d,x=prepare()
    assert d==sealed(CHECK/'bench/observations.json')
    assert canonical(read(PLAN/'waves.json')['protocol'])==d['protocol_sha256']
    src=['bench.py','benchio.py','benchprofile.py','paths14b.py']
    d.update(waves_sha256=digest(PLAN/'waves.json'),paths=digest(PLAN/'paths.json'),
        step0=digest(CHECK/'step0.json'),code={name:digest(D/'src'/name) for name in src})
    return d,x
def target(phase,j):
    return RAW/phase/f'round_{j:03}.json'
def nr(phase):
    assert phase in PHASES
    return 48 if phase=='profile4' else 120
def verified_round(phase,j,signature):
    path=target(phase,j)
    a=read(path)
    assert canonical(a['record'])==a['sha256']
    r=a['record']
    assert r['phase']==phase and r['round']==j and r['manifest']==signature
    assert [s['case'] for s in r['samples']]==rotation(j)
    assert all(a['end_ns']>a['start_ns'] for a in r['samples'])
    return r

if __name__=='__main__':
    with hold('bench'):
        d,_=prepare()
        print('Verified first inputs',len(d['b1']),len(d['b4']),save_seal(CHECK/'bench/observations.json',d))
