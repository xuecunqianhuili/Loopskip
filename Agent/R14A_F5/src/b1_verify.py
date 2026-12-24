"""CPU-only B1 reconstruction from raw timestamps and locked plans."""
import csv, io, hashlib, json, os
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[1]
RAW=D/'results/b1_raw.json'
ROUTER=D/'results/b1_router_raw.json'
ORDER=['F36','X30','R30','E30','L30','K11','B30','F150','X138','R138']


def read(file):
    return json.loads(file.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def publish(name,rows):
    out=D/name
    if isinstance(rows,list):
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        content=buf.getvalue()
    else:
        content=json.dumps(rows,indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    if out.exists() and out.read_text()==content:return
    tmp=out.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('x') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_text()==content
    os.replace(tmp,out)


def verify():
    raw=read(RAW)
    protocol=read(D/'checks/protocol.json')
    step=read(D/'checks/step0.json')
    assert raw['status']=='PASS' and raw['model']==protocol['spec']['model_sha256']==step['model']
    assert raw['source']==sha(D/'src/b1.py') and raw['paths']==sha(D/'src/paths14.py')==step['paths_sha256']
    assert raw['graph'] is False and raw['action_noise']==42 and raw['order']==ORDER
    assert raw['torch']==step['torch']
    obs=D/'checks/b1_inputs.npz'
    assert sha(obs)==raw['observations_sha256']
    wave=read(D.parent/'R10F/recordings/F5_42/wave_000.json')['rows']
    with np.load(obs,allow_pickle=False) as ar:
        assert len(ar['agentview'])==4
        for i,r in enumerate(wave):
            assert hashlib.sha256(ar['agentview'][i].tobytes()+ar['wrist'][i].tobytes()).hexdigest()==r['first_frame_sha256']
    routes={c:c for c in ORDER}
    for n in (2,5):
        plan=D/f'plans/locked_N{n}.json'
        assert sha(plan)==raw['locks'][plan.name]==plan.with_suffix('.sha256').read_text().split()[0]
        for c,u in read(plan)['winner'].items():
            assert c in (('X30','R30') if n==2 else ('X138','R138'))
            assert len(u)==3 and u==''.join(x for x in '123456' if x in u)
            routes[c]+='_'+u
    assert len([x for x in routes.values() if '_' in x])==4 and routes==raw['routes']
    assert len(raw['samples'])==1200
    sign={}
    times={c:[] for c in ORDER}
    prev=0
    for idx,s in enumerate(raw['samples']):
        j=idx//10-20
        c=ORDER[idx%10 if j%2==0 else 9-idx%10]
        assert s['case']==c and s['round']==j and s['input']==j%4
        assert len(s['command'])==64 and sign.setdefault((c,j%4),s['command'])==s['command']
        h0,h1,h2,h3=s['host_ns']
        v,vt,va,vb=s['cuda_ms']
        assert prev<h0<h1<h2<h3 and 0<v<=vt<=va<=vb and np.isfinite(vb)
        prev=h3
        if j<0:continue
        total=(h3-h0)*1e-6
        action=vb-vt
        assert 0<action<total
        times[c].append([total,action,total-action,v,vt-v,(h1-h0)*1e-6,(h3-h2)*1e-6,(h2-h1)*1e-6])
    assert len(sign)==40
    evidence=raw['loads']
    assert len(evidence)>=3
    assert all(e['visible']==raw['uuid'] and e['id']==raw['gpu'] and e['egl']==raw['egl'] for e in evidence)
    peers=[sorted(set(e.get('pids',[]))-{raw['pid']}) for e in evidence]
    shared=any(peers)
    rows=[]
    for c in ORDER:
        ref='F150' if c in ('F150','X138','R138') else 'F36'
        base=np.array(times[ref])[:,0]
        total,action,other,vae,vision,pre,post,model=np.array(times[c]).T
        assert len(total)==100
        delta=base.mean()-total.mean()
        rows.append(dict(case=c,route=routes[c],n=len(total),mean_ms=total.mean(),p50_ms=np.median(total),
                         p95_ms=np.percentile(total,95),action_ms=action.mean(),non_action_ms=other.mean(),
                         delta_ms=delta,delta_pct=100*delta/base.mean(),reference=ref,vae_ms=vae.mean(),
                         vision_text_ms=vision.mean(),preprocess_ms=pre.mean(),postprocess_ms=post.mean(),
                         model_ms=model.mean(),action_p50_ms=np.median(action),action_p95_ms=np.percentile(action,95),
                         non_action_p50_ms=np.median(other),non_action_p95_ms=np.percentile(other,95),
                         gpu=raw['gpu'],uuid=raw['uuid'],shared=shared))
    publish('results/b1.csv',rows)
    info=dict(status='PASS',device=raw['device'],gpu=raw['gpu'],uuid=raw['uuid'],shared=shared,
              other_pids=peers,measurements=100,warmup=20,inputs=4,static_routes=len(routes),
              gpu_util_percent=[e.get('util_percent') for e in evidence],
              available_MiB=[e.get('available_mib') for e in evidence],static_sha256=sha(RAW),
              delta='same N unskipped reference minus case, percent relative to reference',
              total='synchronous wall from preprocessing through command conversion',
              action='CUDA event from text and video completion through final inverse normalization',
              non_action='wall total minus action CUDA time, including CPU and synchronization',
              summary_sha256=sha(D/'results/b1.csv'))
    if ROUTER.exists():
        r=read(ROUTER)
        assert r['static_sha256']==sha(RAW) and r['trained'] is False and r['uuid']==raw['uuid']
        assert r['layers']==[7176,256,128,6] and len(r['samples'])==120
        ms=[]
        outputs={}
        for j,s in enumerate(r['samples'],-20):
            assert j==s['round'] and s['input']==j%4 and s['mask']==outputs.setdefault(j%4,s['mask'])
            a,b=s['host_ns']
            assert a<b and len(set(s['mask']))==3
            if j>=0:ms.append((b-a)*1e-6)
        info['router']=dict(mean_ms=np.mean(ms),p50_ms=np.median(ms),p95_ms=np.percentile(ms,95),n=len(ms),raw_sha256=sha(ROUTER))
    publish('checks/b1.json',info)
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':verify()
