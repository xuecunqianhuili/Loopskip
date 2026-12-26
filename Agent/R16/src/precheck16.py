from common import digest,read,STATS,HARNESS,COMMIT,OUT,RAW,save
import pyarrow.parquet as pq,os,subprocess,itertools,collections
from pathlib import Path
C=OUT.parent/'R14C'
A=OUT.parent/'R12A'
assert Path.cwd()==OUT.parent/'R16'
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
    for line in (A/'plans/SHA256SUMS').read_text().splitlines():
        h,k=line.split();assert digest(A/k)==h,k
    e=pq.read_table(A/'plans/episodes.parquet').to_pylist()
    w=pq.read_table(A/'plans/windows.parquet').to_pylist()
    assert RAW.is_dir() and len(e)==1712 and len(w)==33970 and len({(z['suite'],z['task_id']) for z in e})==40
    assert len({z['window_key'] for z in w})==33970
    for field in ['trajectory_sha256','episode_key']:
        assert not {z[field] for z in e if z['split']=='train'} & {z[field] for z in e if z['split']=='dev'},field
    assert collections.Counter(z['split'] for z in e)==dict(train=1542,dev=170)
    assert collections.Counter(z['split'] for z in w)==dict(train=30598,dev=3372)
    result=dict(status='PASS',model=m,stats=str(STATS),stats_sha256=digest(STATS),trace=digest(C/'checks/actual_trace.json'),frozen=digest(C/'plans/frozen.json'),harness=COMMIT,raw=str(RAW),windows=33970,episodes=1712,split_sha=digest(A/'plans/SHA256SUMS'),protocol=digest('plans/waves.json'))
    if Path('checks/assets.json').exists():assert result==read('checks/assets.json')
    save('checks/assets.json',result);print(result)
if __name__=='__main__':check()
