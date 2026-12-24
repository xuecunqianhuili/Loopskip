"""Rebuild live coverage and throughput from immutable commits. Does not score partial groups."""
import sys,json,hashlib,time,statistics
from pathlib import Path as P
from journal import Journal,hashobj,decode
from paths import specs,expected,need
from guard import read,atomic
name=sys.argv[1];x=specs()[name]
root=P('checkpoints')/name
sig=read(root/'signature.json')
plan=[decode(l) for l in P('plans/episodes.jsonl').read_bytes().splitlines()]
need(hashobj(plan)==sig['plan'] and hashobj(x)==sig['config'],'plan')
need(all(hashobj(read(p))==sig[k] for k,p in [('protocol','plans/protocol.json'),('topology','plans/topology.json'),('weights','weights/'+name+'.json'),('code','plans/code.json')]),'lock hashes')
for path,h in read('plans/code.json').items():need(hashlib.sha256(P(path).read_bytes()).hexdigest()==h,'code drift')
trace=hashobj(expected(x));j=Journal(root,sig,plan)
keys=set();seen=set();clocks=[];dur=[];pad=0;req=0;workers=set()
for p in sorted(root.glob('wave-*.json')):
    w=int(p.stem.split('-')[1]);need(w not in seen,'duplicate wave');seen.add(w)
    c=j.checked(w,p);r=c['body']
    for row in r['results']:
        k=row['suite'],row['task_id'],row['init_state']
        need(k not in keys,'duplicate episode')
        keys.add(k);workers.add(row['worker']);req+=row['requests']
    for b in r['batches']:
        need(b['trace_hash']==trace and b['measured_shapes']=={'vision':4,'action':[4]*x['n']},'hook')
        dur.append(b['latency_ms']);pad+=b['padding']
    tick=root/f'clock-{w:04d}.json'
    if tick.exists():
        a=read(tick);need(a['hash']==c['sha256'],'clock')
        clocks.append((a['started'],a['ended']))
need(len(keys)==4*len(seen) and pad+req==4*len(dur),'coverage')
elapsed=max(b for a,b in clocks)-min(a for a,b in clocks)
out=dict(timestamp=time.time(),id=name,waves=len(seen),unique=len(keys),workers=sorted(workers),batches=len(dur),padding=pad,requests=req,
         batch_size_set=[4],b4_median_ms=statistics.median(dur),measured_span_s=elapsed,episodes_h=len(keys)*3600/elapsed)
print(out)
atomic('review/coverage-'+name+'.json',out)
