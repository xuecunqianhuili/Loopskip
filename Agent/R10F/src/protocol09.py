"""Frozen fixed waves. Each of the eight logical R08 assignments owns 250 starts."""
from common import (COMMIT,HARNESS,UP,BASE,BASE_SHA,STATS,OFFICIAL_STATS_SHA,OUT,DATA,R08,STORE,C,
                    ROOT,VAE,SUITES,canonical,read,digest,save)
from devices import MAP, IDS, check_proc, egl_id
from adapter.eval_libero import MAX_STEPS,SETTLING_STEPS
from history09 import HIST,key
import hashlib, importlib.metadata as im, json, os, subprocess, sys, time
from pathlib import Path

CASES=tuple(f"{model}_{seed}" for seed in (42,43) for model in ("B0","C","F"))
PLAN=OUT/"plans/waves.json"
REC=OUT/"recordings"
RESULTS=OUT/"results"


def atomic(path, data, raw=False):
    """No replacement of committed results, including normal failures."""
    value=data if raw else (json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==value if raw else read(path)==data, path
        return
    tmp=path.with_suffix(f".{time.time_ns()}.{os.getpid()}.tmp")
    with tmp.open('xb') as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_bytes()==value if raw else read(tmp)==data
    os.link(tmp,path)
    tmp.unlink()
    fd=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def harness():
    git=["git",f"--git-dir={HARNESS}/.git",f"--work-tree={HARNESS}"]
    assert subprocess.check_output(git+["rev-parse","HEAD"],cwd=HARNESS,text=True).strip()==COMMIT
    subprocess.run(git+["diff","--quiet","HEAD","--","src"],cwd=HARNESS,check=True)
    import vla_eval
    assert Path(vla_eval.__file__).resolve().is_relative_to(HARNESS/'src')
    return vla_eval.__version__


def build(gpus):
    assert len(set(gpus))==len(gpus)>0 and set(gpus)<=set(IDS)
    hist=read(R08/f"plans/{HIST}.json")
    assert digest(R08/f"plans/{HIST}.json")==read(C/'r08_eval_audit.json')['plan_sha256']
    topology=[dict(gpu=g,worker=w,uuid=MAP[g]['visible'],egl=MAP[g]['egl'],pci=MAP[g]['pci'])
              for w,g in enumerate(gpus)]
    # Keep each historical card when available. Feed remaining logical workers to the least loaded one.
    dispatch={g:gpus.index(g) for g in gpus}
    for logical in IDS:
        if logical not in dispatch:
            dispatch[logical]=min(range(len(gpus)),key=lambda w:list(dispatch.values()).count(w))
    waves=[]
    def append(logical,rows):
        worker=dispatch[logical]
        slots=[dict(slot=i,suite=j['suite'],task_id=j['task'],episode=e) for i,(j,e) in enumerate(rows)]
        assert len(slots)==4
        waves.append(dict(wave=len(waves),worker=worker,gpu=gpus[worker],slots=slots))
    extras=[]
    for logical in IDS:
        jobs=[j for j in hist["jobs"] if j["gpu"]==logical]
        by_slot=[[j for j in jobs if j['slot']==i] for i in range(4)]
        assert list(map(len,by_slot))==[1,1,2,1]
        for e in range(50): append(logical, [(group[0],e) for group in by_slot])
        spare=by_slot[2][1]
        for e in range(12): append(logical,[(spare,12*i+e) for i in range(4)])
        extras.extend([(spare,48),(spare,49)])
    for i in range(4): append(2*i,extras[4*i:4*i+4])
    assert len(waves)==500
    assert {key(s) for w in waves for s in w['slots']}=={(s,t,e) for s in SUITES for t in range(10) for e in range(50)}
    # Eight real four-slot waves exercise the complete original placement and all participating GPUs.
    repeat=[i*62 for i in IDS]
    assert {waves[i]['gpu'] for i in repeat}==set(gpus)
    assert {s['suite'] for i in repeat for s in waves[i]['slots']}==set(SUITES)
    return topology, waves, repeat


def noise_hash(seed):
    from inference import initial_noise
    import torch
    state=torch.get_rng_state()
    noise=initial_noise(4,'cpu',8,seed)
    assert torch.equal(torch.get_rng_state(),state) and noise.dtype==torch.float32
    assert all(torch.equal(x,noise[0]) for x in noise)
    return hashlib.sha256(noise[0].numpy().tobytes()).hexdigest()


def plan(gpus):
    from task_inputs09 import task_inputs
    import torch
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    topology,waves,repeat=build(gpus)
    for g in gpus:
        check_proc(g)
        assert egl_id(g)==MAP[g]['visible']
    assert task_inputs()==read(C/'eval_tasks.json')
    assert digest(STATS)==OFFICIAL_STATS_SHA and SETTLING_STEPS==30
    assert [MAX_STEPS[s] for s in SUITES]==[400,400,400,700]
    assert noise_hash(42)==read(R08/f'plans/{HIST}.json')['config']['noise_sha256']!=noise_hash(43)
    assert all(os.environ[k]==v for k,v in dict(WAM_REUSE_ASSETS='1', WAM_FAST_RENDER='1',
               WAM_MAX_BATCH='4', WAM_ENVS_PER_GPU='4', WAM_EVAL_GRAPHS='0', MUJOCO_GL='egl',
               PYOPENGL_PLATFORM='egl', CUDA_DEVICE_ORDER='PCI_BUS_ID').items())
    src=['common','devices','eval09','worker09','history09','protocol09','task_inputs09','fullbench',
         'inference','adapter/eval_libero','adapter/harness','adapter/rendering']
    code={name:digest(OUT/f'src/{name}.py') for name in src}
    for name in ('fullbench','adapter/eval_libero','adapter/harness','adapter/rendering'):
        assert digest(R08/f'src/{name}.py')==code[name]
    src_hash={}
    for path in (UP/'src/loopedwam',HARNESS/'src/vla_eval',ROOT/'simulator/LIBERO/libero'):
        src_hash[str(path)]=canonical({str(p.relative_to(path)):digest(p) for p in sorted(path.rglob('*.py'))})
    ver={k:im.version(k) for k in ('torch','torchvision','numpy','mujoco','robosuite')}
    ver['vla_eval']=harness()
    ver['python']=sys.version
    ver['executable']=sys.executable
    ver['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()
    text=canonical({str(p.relative_to(DATA)):digest(p) for p in sorted((DATA/'text').rglob('*')) if p.is_file()})
    protocol=dict(topology=topology,waves=waves,repeat=repeat,H=8,E=8,N=5,K=4,d=.2,batch=4,
        env_seed=42,normalization='min/max',stats=OFFICIAL_STATS_SHA,gpu_graph=False,amp='bf16',
        weights='fp32',mujoco_offsamples=0,horizon_limits=MAX_STEPS,settling=30,commit=COMMIT,
        version=ver,code=code,dependencies=src_hash,vae=digest(VAE),text=text,
        tasks_sha256=digest(C/'eval_tasks.json'),visual=30,action=150,action_dim=7,
        noise='isolated CPU generator reset per planning batch; single [1,8,7] float32 draw copied over four slots',
        padding='static zero image and state with final prompt, copied into independent rows',
        environment='ResumeBenchmark + SyncEpisodeRunner, raw arrays over four dedicated pipes, one B4 barrier',
        camera='agentview and wrist, both rotated 180 degrees, 256 to 224 antialias, concat width',
        trials=50,actions='8 sequential commands per plan, stop at success or control limit',
        sdpa=dict(flash=torch.backends.cuda.flash_sdp_enabled(),mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                  math=torch.backends.cuda.math_sdp_enabled(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_tf32=torch.backends.cudnn.allow_tf32,workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG')))
    assert protocol['vae']==read(R08/'checks/cache_hashes.json')[str(VAE)]
    return dict(protocol=protocol,topology_sha256=canonical(topology),protocol_sha256=canonical(protocol))


def verified():
    pl=read(PLAN)
    assert pl==plan([t['gpu'] for t in pl['protocol']['topology']]), 'protocol drift'
    return pl


def model_path(model):
    assert model in ('B0','C','F')
    return BASE if model=='B0' else STORE/f'{model}_ep3_merged.pt'


def spec(case,pl):
    assert case in CASES
    model,seed=case.split('_')
    sha=digest(model_path(model))
    if model=='B0':
        assert sha==BASE_SHA
    else:
        gate=read(C/f'merge_{model}.json')
        assert gate['status']=='PASS' and gate['sha256']==sha
    return dict(case=case,model=model,model_sha256=sha,env_seed=42,noise_seed=int(seed),
                noise_sha256=noise_hash(int(seed)),protocol_sha256=pl['protocol_sha256'],
                topology_sha256=pl['topology_sha256'])


def wave_path(case,stage,w):
    folder=REC/case if stage=='formal' else C/'repeat'/case/stage
    return folder/f"wave_{w:03d}.json"


def raw_sha(array,dtype='<f4'):
    import numpy as np
    return hashlib.sha256(np.asarray(array,dtype=dtype).tobytes()).hexdigest()


def validate(rows,meta,wave,top):
    import numpy as np
    assert len(rows)==4
    for row,s in zip(rows,wave['slots'],strict=True):
        expect={**meta,**s,**top,'wave':wave['wave']}
        assert all(row[k]==v for k,v in expect.items()) and wave['gpu']==row['gpu']
        n=row['steps']
        assert 0<n<=MAX_STEPS[s['suite']]
        assert type(row['success'])==bool and row['terminal']==('success' if row['success'] else 'timeout')
        assert row['success'] or n==MAX_STEPS[s['suite']]
        assert row['initial_state_sha256']==raw_sha(row['initial_state'],'<f8')
        assert row['requests']==(n+7)//8 and row['first_frame_sha256']==row['rgb_sha256'][0]
        assert all(len(row[k])==row['requests'] for k in ['plans','plan_sha256','rgb_sha256',
                    'raw_plan_sha256','request_ms','batch_ms','active_slots'])
        assert row['plan_sha256']==[raw_sha(a) for a in row['plans']]
        a=np.asarray(row['plans'],dtype='<f4')
        assert a.shape==(row['requests'],8,7) and np.isfinite(a).all()
        assert np.isin(a[...,6],[-1.,0.,1.]).all()
        assert row['action_sha256']==raw_sha(row['commands'])==raw_sha(a.reshape(-1,7)[:n])
        assert len(row['commands'])==n
        for j,active in enumerate(row['active_slots']):
            assert active==[i for i,r in enumerate(rows) if r['requests']>j]
            assert len({rows[i]['batch_ms'][j] for i in active})==1


def committed(case,stage,meta,pl,w):
    path=wave_path(case,stage,w)
    x=read(path)
    assert canonical(x['rows'])==x['sha256']
    wave=pl['protocol']['waves'][w]
    validate(x['rows'],meta,wave,pl['protocol']['topology'][wave['worker']])
    return x['rows']
