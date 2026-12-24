"""Independent CPU verification with explicit original slot lists and raw B4 traces."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np

D=Path(__file__).resolve().parents[1]
C=D/'checks'
PLAN=D/'plans/paths.json'
ANCHOR=C/'step0.json'
SAMPLE=C/'step0.npz'
TABLE={12:[0,1,2,*range(21,30)],
       15:[0,1,2,*range(18,30)],
       18:[0,1,2,*range(15,30)],
       24:[0,1,2,*range(9,30)],
       30:list(range(30)),
       'S':[0,1,2,5,6,7,8,9,10,13,14,15,16,17,18,21,22,23,24,25,26,27,28,29]}
PATHS={'F150':[30]*5,'U90':[18]*5,'P90':[12,12,18,18,30],'P90-B':[12,12,12,24,30],
       'P75':[12,12,12,15,24],'U60':[12]*5,'F60':[30]*2,'P48':[18,30],'P42':[12,30],
       'F36':[18,18],'P36':[12,24],'S36':[12,'S'],'L30':[12,18]}
DEPTHS={p:[len(TABLE[m]) for m in plan] for p,plan in PATHS.items()}
PHYSICAL=[0,1,2,3,4,5,6,7,8,3,4,5,6,7,8,3,4,5,6,7,8,3,4,5,6,7,8,9,10,11]
ROUNDS=['pre']*3+[1]*6+[2]*6+[3]*6+[4]*6+['coda']*3


def sha(data):return hashlib.sha256(data).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(p):return sha(p.read_bytes())
def frozen(path,buf):
    if path.exists():
        assert path.read_bytes()==buf,path
        return
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('xb') as f:
        f.write(buf); f.flush(); os.fsync(f.fileno())
    assert tmp.read_bytes()==buf
    tmp.chmod(0o400)
    os.replace(tmp,path)
    d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
def seal(path,data):
    frozen(path,(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
    frozen(path.with_suffix('.sha256'),f'{digest(path)}  {path.relative_to(D)}\n'.encode())
def sealed(path):
    assert digest(path)==path.with_suffix('.sha256').read_text().split()[0]
    return read(path)


def slots(case):return [TABLE[s] for s in PATHS[case]]
def inspect(case,p,trace=None):
    n=len(PATHS[case])
    exp=slots(case)
    assert p['N']==n and p['d']==1/n and len(p['schedule'])==n
    assert p['steps_slots']==exp and p['depths']==DEPTHS[case] and p['action_blocks']==sum(DEPTHS[case])
    assert p['modes']==['S24' if x=='S' else f'D{x}' for x in PATHS[case]]
    used=[]
    for s,masks,schedule in zip(exp,p['masks'],p['schedule'],strict=True):
        assert masks==[''.join(str(PHYSICAL[i]-2) for i in s if ROUNDS[i]==r) for r in range(1,5)]
        assert masks[-1]=='123456' and schedule['d']==p['d']
        used.append(sum(bool(t) for t in masks))
    assert p['K']==(used[0] if len(set(used))==1 else used)
    if trace is None:return
    assert trace['video_attn']==trace['video_ffn']==PHYSICAL and trace['prefills']==1
    assert len(trace['steps'])==n
    ids=[]
    for i,(step,target) in enumerate(zip(trace['steps'],exp,strict=True)):
        assert step['read_k']==step['read_v']==target
        assert step['slot']==target and step['round']==[ROUNDS[s] for s in target]
        assert step['ffn']==step['attn']==step['physical']==[PHYSICAL[s] for s in target]
        ids+=step['attn']
        assert step['d']==float(np.float32(1/n))
        assert step['t']==p['schedule'][i]['t']==1000-i*1000/n
        assert step['dt']==p['schedule'][i]['dt'] and abs(step['dt']+1/n)<1.e-7
    if case in ('P36','S36','U90','P90','P90-B'):
        assert [ids.count(i) for i in range(3,9)]==[4 if n==2 else 10]*6


def bf16_rne(value):
    """Round finite FP32 to nearest even BF16, then expand back into FP32."""
    u=np.asarray(value,dtype=np.float32).view(np.uint32)
    return ((u+np.uint32(0x7fff)+((u>>np.uint32(16))&np.uint32(1)))&np.uint32(0xffff0000)).view(np.float32)


def check():
    anchor=sealed(ANCHOR)
    plan=sealed(PLAN)
    assert set(plan)==set(PATHS)
    assert anchor['status']=='PASS' and anchor['samples']==digest(SAMPLE)
    assert anchor['plans']==digest(PLAN)
    for file,h in anchor['code'].items():assert digest(Path(file))==h,file
    assert anchor['model']==read(C/'protocol.json')['spec']['model_sha256']
    suite='1234'
    with np.load(SAMPLE,allow_pickle=False) as src:
        ar={k:src[k] for k in src.files}
    for active in suite:
        for case,spec in plan.items():
            entry=anchor['traces'][active][case]
            inspect(case,spec,entry)
            z=ar[active+'_noise']
            assert z.shape==(4,8,7) and all(sha(x.tobytes())==anchor['noise'] for x in z)
            for i,step in enumerate(entry['steps']):
                pred=ar[f'{active}_{case}_v{i}']
                update=ar[f'{active}_{case}_z{i}']
                assert pred.shape==update.shape==z.shape and pred.dtype==update.dtype==np.float32
                assert sha(z.tobytes())==step['input'] and sha(pred.tobytes())==step['v']
                assert sha(update.tobytes())==step['z']
                # CUDA scalar multiplication converts the scalar operand to v.dtype.
                assert step['v_dtype']=='torch.bfloat16' and bf16_rne(pred).tobytes()==pred.tobytes()
                assert sha((pred.view(np.uint32)>>16).astype('<u2').tobytes())==step['v_native']
                change=bf16_rne(pred*bf16_rne(step['dt']))
                assert (z+change).tobytes()==update.tobytes()
                z=update
            raw=ar[f'{active}_{case}_physical']
            cmd=raw.copy()
            cmd[...,6]=np.sign(-(2*cmd[...,6]-1))
            assert sha(raw.tobytes())==entry['physical'] and sha(cmd.tobytes())==entry['command']
            assert cmd.tobytes()==ar[f'{active}_{case}_command'].tobytes()
            assert [sha(x.tobytes()) for x in z]==entry['normalized_sha256']
        for suffix in ('v0','z0'):
            assert len({ar[f'{active}_{c}_{suffix}'].tobytes() for c in ('P42','P36','S36','L30')})==1
        assert anchor['traces'][active]['P36']['steps'][1]['input']==anchor['traces'][active]['S36']['steps'][1]['input']
    for path in C.glob('path_gpu*.json'):
        rec=sealed(path)
        assert rec['status']=='PASS' and rec['anchor']==digest(ANCHOR)
        assert rec['traces']==anchor['traces']
    print('PASS',len(plan),'routes',len(suite),'B4 occupancy patterns',len(list(C.glob('path_gpu*.json'))),'GPU receipts')


if __name__=='__main__':check()
