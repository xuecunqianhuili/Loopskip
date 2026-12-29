from common24 import *
import subprocess
from base19 import GR
sys.path.insert(0,str(GR.parents[1]/'shared/accel/harness'))
import native_harness as h
g=FRESH/'robocasa_gr1/protocol.json'
p=read(g)
check([p[k] for k in ('B','H','E','Kv','N','d','action_dim','noise_seed','max_steps')]==[1,32,12,4,2,.5,29,42,720],'GR1')
ref=read(D.parent/'R22/plans/protocol.json')
check(sha(g)==ref['extra'][str(g)],'R19A protocol')
check(h.provenance()['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8','harness')
shards=[h.shard(list(range(24)),16,i) for i in range(16)]
check(sorted(sum(shards,[]))==list(range(24)),'shards')
put('plans/shards.json',shards,True)
a=list(range(3))+list(range(21,30))
b=list(range(6))+list(range(21,30))
c=list(range(9))+list(range(21,30))
full=list(range(30))
part=[0,1,2]+list(range(6,30))
paths=dict(P=[a,full],B=[b,part],S=[b,full],F=[a,part],D=[c,full])
for k,v in paths.items():
    check([sum(3<=i<=26 and (i-3)%6==j for i in sum(v,[])) for j in range(6)]==dict(P=[5]*6,B=[5]*6,S=[6]*3+[5]*3,F=[4]*3+[5]*3,D=[6]*6)[k],k)
for k in ['checkpoint','stats']:check(E[k+'_sha256']==ref['assets'][E[k]] and E[k+'_sha256']+'  '+E[k] in Path('checks/weights.sha256').read_text(),k)
data=dict(run_id=RUNID,created_bjt='2026-12-29T14:24:33+08:00',shared_protocol=p,shared_sha256=sha(g),assets=ref['assets'],weight=E,
        harness=h.provenance(),shards=sha('plans/shards.json'),slots=paths,selector=False,gate=False,budget_head=False,
        new=['S','F','D'],reuse={'P':'P42','B':'BS2-42'},baseline=str(FRESH/'results/robocasa_gr1'),
        reset='native seed 0 sequential reset 000-049 per cell, verify against signed layout and scenes',cells=list(range(24)),trials=list(range(50)),
        planning=dict(H=32,E=12,B=1,N=2,Kv=4,d=.5,times=[1000,500],seed=42,noise='fresh CPU Generator FP32 [1,32,29]',per_request='GPU T5, full BF16 vision once, selected original KV only, Euler recompute step 2'),
        score='any(native_reward>0), 720 steps, 60 plans, native horizon including all failures. Incomplete quarantined. First positive 1-based.', 
        primary='B-S',contrasts=['B-S','F-P','S-P','B-F','D-S','B-P'],interaction='(B-S)-(F-P)=(B-F)-(S-P)', 
        stats=dict(keys='five-way complete pairing_key',test='exact two-sided McNemar except I',boot='R19A stratified by task, same indices across paths, percentile 95%',seed=42,reps=20000,exploratory='all except overall B-S'))
put('plans/protocol.json',data,True)
print(protocol(),h.provenance()['source'],shards)
if '--assets' in sys.argv:
    for f,digest in ref['assets'].items():check(sha(f)==digest,f)
    put('checks/assets.json',dict(signature=ident(),verified=ref['assets']),True)
