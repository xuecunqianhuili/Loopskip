"""Read-only independent verification. No observation store or outcome files are opened."""
import json,hashlib,sys
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parents[1]
P=D/'plans'
def sha(b):return hashlib.sha256(b).hexdigest()
def sig(obj):return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def fd(p):return sha(p.read_bytes())
def check(b,msg):
    if not b:raise ValueError(msg)
def verify(p):
    source=json.loads(p.read_bytes())
    check(sig(source['data'])==source['sha256'],f'signature {p}')
    return source['data']
def main(partial=False):
    allrows={s:[] for s in ('train','dev','engineering')};totals=Counter();seeds=set();nulls=Counter()
    for c in range(24):
        cp=P/'sim_roots'/f'{c:03d}.json'
        if partial and not cp.exists():continue
        cell=verify(cp);seen={k:set() for k in ('initial_id','layout','movable')}
        for split,size in [('official',50),('engineering',1),('train',48),('dev',16)]:
            src=P/'sim_fingerprints_v2'/f'{c:03d}-{split}.json'
            raw=verify(src)
            check(fd(src)==cell['sources'][split],'fingerprint references')
            check(raw['bind']['worker']==fd(D/'src/simfinger20.py'),'reset worker changed')
            check(raw['bind']['official']=='136dce2d5b9d0bbc95171dd27d673dfc316f984c314bd3044efa7aecb0409ec0','index pin')
            seed=0 if split=='official' else 1+int(sig([20042,'robocasa_gr1',split,c])[:10],16)%4_000_000
            if seed:
                check(seed not in seeds,'duplicate stream seed');seeds.add(seed)
            rows=cell['groups'][split] if seed else raw['items']
            check(len(rows)==size,'unexpected root count')
            for i,row in enumerate(rows):
                check(row['cell']==c and row['seed']==seed and len(row['rng_sha256'])==64,'task/seed mismatch')
                n=row['ordinal']
                if seed:
                    check(row['index']==i and row['split']==split and n>=i,'incorrect split')
                    if n<len(raw['items']):check(all(row[k]==v for k,v in raw['items'][n].items()),'altered reset')
                    k=sig([20042,split,c,seed,n])
                    check(row['root_key']==k,'root key')
                    check(row['anchors']==[j*20+int(sig([17043,k,j]),16)%20 for j in range(3)],'anchor drift')
                    allrows[split].append(row)
                for k in seen:
                    if seed:check(row[k] not in seen[k],f'duplicate {c} {n} {split} {k}')
                    seen[k].add(row[k])
            totals[split]+=size
        candidates=cell['groups']['train']+cell['groups']['dev']
        hashes={row['root_key']:int(sig([17044,row['root_key']]),16) for row in candidates}
        selected={k for k,n in hashes.items() if n%100==0} or {min(hashes,key=hashes.get)}
        check(selected=={row['root_key'] for row in candidates if 'null_j' in row},'null root selection')
        for r in candidates:
            if 'null_j' in r:
                check(r['null_j']==int(sig([17045,r['root_key']]),16)%3,'null anchor')
                nulls[r['null_j']]+=1
        totals['cells']+=1
        totals['rejected']+=len(cell['rejected'])
    if not partial:
        check(totals['cells']==24,'missing cell')
        cp=D/'checks/sim_disjoint.json';proof=verify(cp)
        merged=P/'sim_roots.json'
        check(proof['roots']==fd(merged) and proof['status']=='PASS' and proof['nulls']==sum(nulls.values()),'disjoint certificate')
        check(verify(merged)==sum(allrows.values(),[]),'merged roots drift')
    print('PARTIAL' if partial else 'PASS',dict(totals),'null strata',dict(nulls))
if __name__=='__main__':main('--partial' in sys.argv)
