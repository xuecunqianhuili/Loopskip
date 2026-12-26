from common import digest,read,STATS,HARNESS,COMMIT,OUT,RAW,save
import pyarrow.parquet as pq,os,subprocess,itertools,collections
from pathlib import Path
C=OUT.parent/'R14C'
A=OUT.parent/'R12A'
assert Path.cwd()==OUT.parent/'R17'
def check():
    f=read(C/'plans/frozen.json')
    assert digest(C/'plans/frozen.json')==(C/'plans/frozen.sha256').read_text().split()[0]
    for k,h in f['versions'].items(): assert digest(C/k)==h,k
    for item in read(C/'checks/step0.json')['loaded'].values():assert digest(item['file'])==item['sha256'],item
    t=read(C/'checks/actual_trace.json')['BS2-42']
    assert t['status']=='PASS' and t['observed']['depths']==[15,27] and t['observed']['calls_by_block']==[5]*6
    for k,h in t['code'].items():assert digest(k)==h,k
    m=read(OUT/'weights/F5_ep5_merged.json')
    assert Path(m['path'])==OUT/'weights/F5_ep5_merged.pt' and m['step']==f['step']==10850
    assert m['bytes']==os.stat(m['path']).st_size
    print('hashing',m)
    assert digest(m['path'])==m['sha256']==t['model']==read(C/'checks/protocol.json')['spec']['model_sha256']=='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
    assert digest(STATS)==f['stats_sha256']==t['stats']
    git=['git',f'--git-dir={HARNESS}/.git',f'--work-tree={HARNESS}']
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==COMMIT==f['harness']
    assert not subprocess.check_output(git+['status','--porcelain'],text=True).strip()
    for k in ['plans/waves.json','checks/protocol.json']:
        if Path(k).exists():assert digest(k)==digest(C/k)
        else:
            p=Path(k+'.new');p.write_bytes((C/k).read_bytes());p.replace(k)
    paths=read(C/'plans/paths.json')
    assert paths['BS2-42']['schedule']==paths['P42']['schedule'] and paths['BS2-42']['d']==0.5
    B=range(1,7)
    for u in [()]+list(itertools.combinations(B,3)):
        a=[0,1,2]+[b+2 for b in u]+list(range(21,30))
        b=[0,1,2]+[b+2 for b in B if b not in u]+list(range(9,30))
        assert len(b)>=27 and sorted(a+b)==sorted(sum(paths['P42']['steps_slots'],[]))
        if u==(1,2,3): assert [a,b]==paths['BS2-42']['steps_slots']
    print('F5, Min-Max, harness and original slots PASS')
    import torch
    from evalproto import P,LOGICAL,canonical,atomic
    from model16 import load_router
    b=OUT.parent/'R16'
    manifest={k:h for h,k in (line.split(maxsplit=1) for line in (b/'DONE').read_text().splitlines())}
    files=['plans/deployment.json','weights/router.pt','weights/router.json','plans/eval.json','src/model16.py','src/dynamic16.py','src/eval16.py','src/check16.py','src/latency16.py','src/fleet16.py','env.sh','launch.sh','run_all.sh','plans/waves.json','checks/acceptance.json']
    for k in files:assert digest(b/k)==manifest[k],k
    d=read(b/files[0]);p=d['protocol'];ev=read(b/files[3])
    assert d['signature']==read(b/'checks/acceptance.json')['deployment']=='c1c825d3ed53305292e5b31790538826dc7629d99ca4ab3af60d44c4d6454019'
    assert d['router_sha256']==ev['router_sha256']==digest(b/files[1])=='cc5651a998282b05a33106ab4e7798aac88555bd2ca1b9b9da22f6afce8de342'
    assert d['pair'] and d['gate_epoch']==14 and p['noise_seed']==p['env_seed']==42
    assert p['model_sha256']==m['sha256'] and p['stats_sha256']==digest(STATS) and p['harness_commit']==COMMIT
    assert p['protocol_sha256']==ev['protocol_sha256']==canonical(P) and p['slots_sha256']==canonical(LOGICAL)
    assert canonical(P['topology'])==p['topology_sha256'] and P['mujoco_offsamples']==0
    assert len(P['waves'])==500 and P['settling']==30
    gen=torch.Generator(device='cpu').manual_seed(42)
    import hashlib
    assert hashlib.sha256(torch.randn(1,8,7,generator=gen,dtype=torch.float32).numpy().tobytes()).hexdigest()==p['noise_sha256']
    assert torch.backends.cudnn.version()==91900
    model=load_router(b/files[1],'cpu')
    assert not any(z.requires_grad for z in model.parameters())
    assert model.gate[-1].in_features==64
    feat=OUT.parent/'R15/src/labels_features.py'
    assert digest(feat)==d['source']['../R15/src/labels_features.py']
    result=dict(status='PASS',model=m,stats=str(STATS),stats_sha256=digest(STATS),trace=digest(C/'checks/actual_trace.json'),frozen=digest(C/'plans/frozen.json'),harness=COMMIT,protocol=digest('plans/waves.json'),r16={k:manifest[k] for k in files},noise=p['noise_sha256'],features=digest(feat),torch=str(torch.__version__),cudnn=torch.backends.cudnn.version(),stack=t['stack'])
    atomic(Path('checks/assets.json'),result)
    print('R16 signature, F5, protocol, B4 slots, CPU noise, native statistics PASS')
if __name__=='__main__':check()
