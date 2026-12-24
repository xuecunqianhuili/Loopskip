"""Precommitted round-robin cohorts. 05 used 0-4; original partial records excluded."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
suites=('libero_spatial','libero_object','libero_goal','libero_10')
def row(p,s,t,i):return dict(policy=p,suite=s,task=t,init=i)
def publish(name,rows):
    v=json.dumps(rows,indent=1)+'\n';p=R/'cohorts'/f'{name}.json'
    if p.exists():assert p.read_text()==v
    else:
        with p.open('x') as f:f.write(v)
    print(name,len(rows),hashlib.sha256(v.encode()).hexdigest())
publish('cal',[row('A',s,0,0) for s in (suites[0],suites[3])])
# First eight paired contrasts, then Joint on the identical eight.
pairs=[(s,0,i) for i in (20,21) for s in suites]
publish('seed',[row(p,*k) for k in pairs for p in ('A','G6')]+[row('Joint',*k) for k in pairs])
for i in range(20,26):
    for t in range(1,10):
        publish('r%02dt%02d'%(i,t),[row(p,s,t,i) for s in suites for p in ('A','G6','Joint')])
