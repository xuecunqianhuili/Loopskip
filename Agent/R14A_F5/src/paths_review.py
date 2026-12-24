"""Reconstruct the F5 training depth and step sizes from metadata, audit observed step0 traces."""
import csv, itertools, json, math
from pathlib import Path
from common import read, digest, save
import torch

D=Path(__file__).resolve().parents[1]
R=D.parent/'R10F'
F=D.parent/'R09'
C=D/'checks'
POLICY='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'


def training():
    manifest=read(R/'plans/manifest.json')
    code={k:digest(R/k) for k in ('src/policy09.py','src/model08.py','src/coref.py','src/streamf.py','src/deployf.py')}
    assert all(manifest['sources'][k]==v for k,v in code.items())
    assert digest(R/'src/policy09.py')==digest(F/'src/policy09.py')
    assert manifest['identity']['start']==6510 and manifest['identity']['end']==10850
    stream=read(R/'plans/stream.json')
    result={'code':code}
    for root,log,plan,k,span,first in [
        (F,'train_F','sampler','prefix',6510,1),(R,'train','stream','stream',4340,6511)]:
        src=root/f'plans/{plan}.pt'
        assert digest(src)==stream[k]
        # Read sample IDs and discrete choices only. No targets, model states or predictions.
        m=torch.load(src,map_location='cpu',weights_only=True)
        ids=m['ids'][:span]
        choice=m['choice'][:span]
        assert ids.shape==(span,8,16) and choice.shape==(span,8,4)
        with (root/f'logs/{log}.csv').open() as f:
            logs=list(csv.DictReader(f))
        assert len(logs)==span and [int(r['step']) for r in logs]==list(range(first,first+span))
        assert [r['sample_sha256'] for r in logs]==read(src.with_suffix('.json'))['step_sha256'][:span]
        fm=(ids[:,:,4:]>=0).sum((1,2))
        sc=(ids[:,:,:4]>=0)
        assert (fm+sc.sum((1,2))).tolist()==[int(r['valid']) for r in logs]
        if root==R:
            assert fm.tolist()==[int(r['n_fm']) for r in logs]
            assert sc.sum((1,2)).tolist()==[int(r['n_sc']) for r in logs]
        counts=torch.bincount(choice[sc],minlength=4)
        assert len(counts)==4 and all(counts>0)
        result[root.name]=dict(first=first,last=first+span-1,fm_d0=int(fm.sum()),
                               sc_d={f'1/{q}':int(counts[i]) for i,q in enumerate((8,5,4,2))},
                               target_half_d={f'1/{2*q}':2*int(counts[i]) for i,q in enumerate((8,5,4,2))},
                               sampler_sha256=stream[k],log_sha256=digest(root/f'logs/{log}.csv'))
    return result


def traces():
    a=read(C/'step0.json')
    h=read(R/'checks/merge_F5.json')
    p=read(C/'protocol.json')
    assert a['status']==p['status']==h['status']=='PASS'
    assert a['model']==h['sha256']==p['spec']['model_sha256']==POLICY
    assert a['noise_sha256']==p['spec']['noise_sha256'] and a['statistics']==p['stats_sha256']
    assert a['fixture']==digest(R/'checks/four_suites.pt') and a['historical']==h['hashes']
    assert a['paths_sha256']==digest(D/'src/paths14.py') and a['native_sha256']==digest(R/'src/inference.py')
    assert a['audit_sha256']==digest(D/'src/step0.py') and a['reference']==digest(R/'checks/merge_F5.json')
    assert a['elastic_sha256']==digest(D.parents[1]/'third_git/LoopedWAM/src/loopedwam/models/elastic.py')
    assert a['tf32_matmul']==p['sdpa']['matmul_tf32'] and a['tf32_cudnn']==p['sdpa']['cudnn_tf32']
    assert a['sdp']==[p['sdpa'][x] for x in ('flash','mem_efficient','math')]
    catalog=a['traces']
    choices=[''.join(z) for z in itertools.combinations('123456',3)]
    fixed=['F36','E30','L30','K11','B30','F150','empty5']
    assert set(catalog)==set(fixed+[f'{f}_{u}' for f in ('X30','R30','X138','R138') for u in choices])
    keys=set()
    for path,row in catalog.items():
        stem=path.split('_')[0]
        n=5 if stem in ('F150','X138','R138','empty5') else 2
        assert len(row['steps'])==len(row['details'])==len(row['d'])==n
        slots=sum(row['steps'],[])
        assert slots==row['read_k']==row['read_v']
        phys=[i if i<3 else (i-3)%6+3 if i<=26 else i-18 for i in slots]
        assert phys==row['attn']==row['ffn']
        assert all(abs(x-1/n)<1e-7 for x in row['d'])
        assert all(t['t']==1000-i*1000/n and abs(t['dt']+1/n)<1e-7 for i,t in enumerate(row['details']))
        per_step=[]
        for i,step in enumerate(row['steps']):
            assert step==sorted(set(step))
            if path!='empty5':keys.add((n,tuple(map(tuple,row['steps'][:i+1]))))
            assert [j for j in step if j<15]==list(range(3 if n==2 else 15))
            assert [j for j in step if j>20]==([22,24,26,27,28,29] if path=='B30' else list(range(21,30)))
            mask=''.join(str(j-14) for j in step if 15<=j<=20)
            per_step.append(mask)
        J='123456'
        if path in fixed:
            assert per_step==dict(F36=[J,J],E30=[J,''],L30=['',J],K11=['',''],B30=[J,J],F150=[J]*5,empty5=['']*5)[path]
        else:
            u=path.split('_')[1]
            v=u if path.startswith('R') else ''.join(b for b in J if b not in u)
            assert per_step==([u,v] if n==2 else [u,u,J,v,v])
            if stem.startswith('X'):
                assert [phys.count(i) for i in range(3,9)]==[3 if n==2 else 18]*6
        if path=='F150':
            assert row['physical']==h['hashes']['4/physical'] and row['command']==h['hashes']['4/command']
            for i,t in enumerate(row['details']):
                # Historical v is cast to FP32 for hashing in both R10F and step0.historical.
                # The implementation trace keeps the emitted dtype. Euler states are already FP32.
                assert t['z']==h['hashes'][f'4/z{i}'] and a['historical'][f'4/v{i}']==h['hashes'][f'4/v{i}']
    assert len(keys)==a['offline_calls']
    return dict(paths=len(catalog)-1,endpoint_checks=['empty5'],prefix_evaluations=len(keys),raw=digest(C/'step0.json'))


if __name__=='__main__':
    result=dict(status='PASS',history=training(),step0=traces(),audit=digest(__file__))
    out=C/'paths_review.json'
    if out.exists():assert read(out)==result
    else:save(out,result)
    print(json.dumps(result,indent=2))
