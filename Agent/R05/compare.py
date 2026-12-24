import json,collections,sys
from pathlib import Path
R=Path(__file__).resolve().parent
def load(n):return json.loads((R/f"raw/verified_{n}.json").read_text())
def scores(n):return {(s,t,i):x['success'] for s,t,i,x in load(n)['episodes']}
def triples(ids):
    cols=[scores(n) for n in ids]
    out={}
    for key in cols[0]:
        k=''.join(str(int(row[key])) for row in cols)
        out.setdefault(k,collections.Counter())[key[:2]]+=1
    report={k:{'episodes':sum(d.values()),'suites':{s:sum(v for (a,t),v in d.items() if s==a) for s in sorted(set(a for a,b in d))},'tasks':{'%s/%s'%i:j for i,j in d.items()}} for k,d in out.items()}
    print(ids,{k:(v['episodes'],v['suites'],sorted(v['tasks'].items(),key=lambda x:-x[1])[:4]) for k,v in report.items() if k not in ['111','110','101','011']})
    (R/f'raw/overlap_{"_".join(ids)}.json').write_text(json.dumps(report,indent=2))
def stalls(n,base):
    pv=scores(base)
    logs={(r['s'],r['t'],r['i']):r['hits'] for r in json.load(open(R/f'raw/stalls_{n}.json'))['episodes']}
    parent={(r['s'],r['t'],r['i']):r['hits'] for r in json.load(open(R/f'raw/stalls_{base}.json'))['episodes']}
    results=collections.defaultdict(collections.Counter)
    for entry in load(n)['entries']:
        s,t=entry['suite'],entry['task']
        for ep in json.load(open(R/f'results/{n}/{s}/task{t:02d}.json'))['episodes']:
            k=s,t,ep['episode']
            tr=ep['trace']
            hits=[q['physical_step'] for q in tr if q['escape']]
            assert hits==logs[k]
            row=results[str(pv[k])+str(int(ep['success']))]
            row.update(episodes=1,plans=len(tr),triggers=len(hits),triggered=int(bool(hits)),triggered_both=int(bool(hits and parent[k])),parent_hit=int(bool(parent[k])),dormant_both=int(not(hits or parent[k])),still_at_end=int(tr[-1]['escape']),detector_ms=sum(q['detect_ms'] for q in tr))
    print(n,dict(results))
    (R/f'raw/trigger_{n}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    for ids in sys.argv[1:]:triples(ids.split(','))
