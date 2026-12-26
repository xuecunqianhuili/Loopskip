"""Read-only audit. Independently reconstruct non-robot placement keys and seeds.

Consumes the signed hash-only quarantine output, root plans and raw CPU
checkpoints. Does not import the production sampler or simulator.
"""
import argparse
import collections
import hashlib
import json
import math
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']

def digest(b):
    return hashlib.sha256(b).hexdigest()

def canonical(x):
    return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))

def checked(p,field):
    obj=json.loads(p.read_bytes())
    assert obj[field]==canonical({k:v for k,v in obj.items() if k!=field}),str(p)
    return obj

def placement(x,sch):
    assert len(x)==1+sch['nq']+sch['nv']+sch['na'] and all(map(math.isfinite,x))
    h=digest(struct.pack('<%dd'%len(x),*x))
    # All robot/gripper joints are the first nine coordinates in this native
    # Panda model. Compare integer microunits in simulator joint order.
    offset=9
    values=[]
    for j in sch['joints']:
        n=j['size']
        assert j['adr']==offset and n in (7,4,1)
        assert not j['name'].startswith(('robot','gripper'))
        vals=x[1+offset:1+offset+n]
        if n in (4,7):
            q=vals[-4:]
            z=math.sqrt(math.fsum(v*v for v in q))
            assert abs(z-1)<.0001
            denom=math.copysign(z,max(q,key=abs))
            vals=vals[:-4]+[v/denom for v in q]
        values.extend(round(v*1_000_000) for v in vals)
        offset+=n
    assert offset==sch['nq']
    return h,canonical(values)

def recheck(smoke=False):
    assert __debug__
    offpath=ROOT/'checks/official_fingerprints.json'
    official=checked(offpath,'signature')
    assert official['status']=='PASS' and official['count']==2000 and official['precision']==1e-6
    assert all(digest((ROOT/'src'/k).read_bytes())==v for k,v in official['code'].items())
    table={(x['suite'],x['task_id']):x for x in official['tasks']}
    assert len(table)==len(official['tasks'])==40
    used=collections.defaultdict(set)
    for pair,t in table.items():
        assert len(t['hashes'])==50
        for r in t['hashes']:
            for phase in ['raw','stable']:
                for k in ['sha256','layout']:
                    h=r[phase][k]
                    assert len(bytes.fromhex(h))==32
                    used[pair].add(h)
    paths=[('checks/smoke_roots.jsonl',1,{'smoke':4})]
    if not smoke:
        paths.insert(0,('plans/roots.jsonl',10,{'train':48,'dev':16}))
        spec=json.loads((ROOT/'plans/root_protocol.json').read_bytes())
        assert digest(offpath.read_bytes())==spec['official_fingerprints_sha256']
        assert all(digest((ROOT/'src'/k).read_bytes())==v for k,v in spec['code'].items())
    keys=set()
    split=collections.defaultdict(list)
    rejection=collections.Counter()
    checkpoints=[]
    for path,tasks,quotas in paths:
        rows=(ROOT/path).read_bytes().splitlines()
        expected=[(s,i,f,k) for s in SUITES for i in range(tasks)
                  for f,n in quotas.items() for k in range(n)]
        for line,(s,i,f,k) in zip(rows,expected,strict=True):
            r=json.loads(line)
            assert (r['suite'],r['task_id'],r['split'],r['root_index'])==(s,i,f,k)
            assert r['slot']==k%4 and r['limit']==(700 if s=='libero_10' else 400)
            if not smoke:assert r['signature']==canonical(spec)
            assert r['checkpoint']==f'checkpoints/roots/{f}/{s}_{i:02}_{k:02}.json'
            cp=ROOT/r['checkpoint']
            data=checked(cp,'sha256')
            assert data['root']==r and r['attempt']==len(data['rejections'])
            for attempt,q in enumerate(data['rejections']+[r]):
                expected_key=canonical([17042,f,s,i,k,attempt])
                assert q['root_key']==expected_key and q['attempt']==attempt
                assert q['seed']==int.from_bytes(bytes.fromhex(expected_key)[:4],'big')
                assert q['constructor_seed']==int(canonical(['R17-native-construction',s,i])[:8],16)
                if q is not r:
                    rejection[q['reason']]+=1
                    assert q['reason'] in ('IllegalReset','RandomizationError','duplicate')
                    if q['reason']=='duplicate':
                        assert q[q['detail']['field']] in used[s,i]
            assert r['root_key'] not in keys
            keys.add(r['root_key']);split[f].append(r)
            checkpoints.append([r['root_key'],digest(cp.read_bytes())])
            t=table[s,i]
            assert r['schema_sha256']==canonical(t['schema']) and r['bddl_sha256']==t['bddl_sha256']
            assert len(bytes.fromhex(r['placement_sha256']))==32
            assert abs(data['stable'][0]-data['raw'][0]-1.5)<1e-10
            fields=set()
            for phase in ['raw','stable']:
                state_hash,layout_hash=placement(data[phase],t['schema'])
                assert r[f'{phase}_sha256']==state_hash and r[f'{phase}_layout']==layout_hash
                fields.update((state_hash,layout_hash))
            assert not fields.intersection(used[s,i]),(s,i,f,k)
            used[s,i].update(fields)
    counts={k:len(v) for k,v in split.items()}
    if smoke:
        assert counts==dict(smoke=16)
    else:
        assert counts==dict(smoke=16,train=1920,dev=640)
        proof=checked(ROOT/'checks/disjoint.json','signature')
        assert proof['counts']==counts and proof['rejections']==dict(rejection)
        assert proof['protocol']==canonical(spec)
        assert proof['checkpoints_sha256']==canonical(checkpoints)
        assert proof['split_signatures']=={k:canonical(v) for k,v in split.items()}
        assert proof['official_fingerprints_sha256']==digest(offpath.read_bytes())
        assert proof['roots_sha256']==digest((ROOT/'plans/roots.jsonl').read_bytes())
        assert proof['smoke_sha256']==digest((ROOT/'checks/smoke_roots.jsonl').read_bytes())
    return dict(status='PASS',counts=counts,official=2000,collisions=0,rejections=dict(rejection),
                checkpoints_sha256=canonical(checkpoints))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    print(json.dumps(recheck(p.parse_args().smoke),sort_keys=True))
