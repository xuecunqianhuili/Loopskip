"""Exploratory progress only. Do not publish an incomplete Holm family."""
from paths import KEYS,ORDER,need
import paired
from pathlib import Path as P
from guard import read,atomic
from journal import hashobj,decode
plan=[decode(l) for l in P('plans/episodes.jsonl').read_bytes().splitlines()]
names={(r['suite'],r['task_id']):r['task_name'] for r in plan}
protocol=hashobj(read('plans/protocol.json'))
ds={}
for k in ORDER:
    source=P('results')/k/'episodes.jsonl'
    if not source.exists():continue
    proof=read('checks/'+k+'/gates.json')
    need(all(proof[k]=='PASS' for k in ['G0','G1','G2','G3']),'gates')
    rows=[decode(l) for l in source.read_bytes().splitlines()]
    ds[k]=paired.index(rows,protocol,names,k)
out=[]
for label in paired.PAIRS:
    x,y=label.split('-')
    if x not in ds or y not in ds:continue
    for scope,keys,n in [('all',KEYS,2000),('long',KEYS[-500:],500)]:
        r=paired.paired(ds[x],ds[y],keys,n)
        r.update(pair=label,scope=scope,holm_p=None)
        out.append(r)
if {r['pair'] for r in out}.issuperset(paired.PRIMARY):paired.holm(out)
atomic('review/pair_snapshot.json',dict(complete_configs=list(ds),protocol=protocol,comparisons=out))
for r in out:
    if r['pair'] in paired.PRIMARY or r['pair'] in ('M1-A4','VC-A4'): print(r)
