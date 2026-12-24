"""Exercise full comparisons in memory only. No formal inputs or outputs."""
import json
from pathlib import Path
from journal import hashobj
import paired,verify
from guard import atomic
from paths import ORDER,KEYS,need
assert Path.cwd()==Path(__file__).resolve().parents[1]
data={};ok={}
names={(s,t):'synthetic_'+s+str(t) for s,t,_ in KEYS}
for i,ident in enumerate(ORDER):
    rows=[]
    for j,(s,t,r) in enumerate(KEYS):
        rows.append(dict(suite=s,task_id=t,init_state=r,wave=j//4,slot=j%4,protocol_hash='synthetic',
            task_name=names[s,t],stabilized_state_hash=hashobj(j),id=ident,actions_hash=hashobj([j,i]),success=bool((j+i*13)%23>i%4)))
    data[ident]=rows;ok[ident]=[int(r['success']) for r in rows]
a=paired.analyze(data,'synthetic',names);b=verify.paired_outputs(data,ok)
need(a==b,'synthetic independent statistics do not reproduce')
proof=dict(synthetic=True,paired_rows=len(a[0]),interaction_rows=len(a[1]),holm_size=sum(r['holm_p'] is not None for r in a[0]),
           independent_match=hashobj(a)==hashobj(b),digest=hashobj(a))
atomic('checks/synthetic_stats.json',proof)
print(proof)
