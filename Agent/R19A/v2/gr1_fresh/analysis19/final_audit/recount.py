"""CPU-only GR1 report. Use sealed raw rows, control traces and signed scene records."""
from pathlib import Path
import csv, hashlib, json, re, os, math, sys, itertools, tempfile, statistics
from collections import defaultdict, Counter
from functools import lru_cache
import numpy as np

D = Path(__file__).resolve().parent
A = D.parents[1]
G = 'robocasa_gr1'
R = A/'results'/G
C = ('F60','U36','P42','BS2-42')
S = list(range(30))
slots = {'F60':[S,S], 'U36':[S[:3]+S[15:]]*2, 'P42':[S[:3]+S[21:],S],
         'BS2-42':[S[:6]+S[21:],S[:3]+S[6:]]}
physical = list(range(3))+list(range(3,9))*4+list(range(9,12))
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
sig=lambda x:hashlib.sha256(json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def signed(f):
    v=read(f)
    assert v['sha256']==sig(v['data']),f
    return v['data']

@lru_cache(None)
def gate(uid):
    f=A/'checks'/G/'gates'/(uid+'.json')
    a=read(f)
    assert a['status']=='PASS' and a['device']['uuid']==uid and len(a['tests'])==2
    for q in a['tests']:
        for c in C:
            m=q['test']['paths'][c];ev=m['evidence']
            assert m['byte_equal'] and ev['prefills']==1 and ev['visual_physical']==physical
            assert ev['schedule']==dict(times=[1000.,500.],deltas=[-.5,-.5])
            assert ev['real_reads']==[[[s,physical[s]] for s in step] for step in slots[c]]
    return sig(a)
def write(name,raw):
    with tempfile.NamedTemporaryFile(dir=D,delete=False) as f:
        f.write(raw); f.flush();os.fsync(f.fileno())
    os.replace(f.name,D/name)
def dump(name,doc):
    write(name,(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def scan():
    cfg=read(A/G/'protocol.json')
    release=signed(A/'control/RELEASE.json')
    assert release['carry_scores']==0 and release['protocol']==sha(A/G/'protocol.json')
    layout=signed(Path(cfg['layout']['path']))
    assert len(layout)==1200 and sha(Path(cfg['layout']['path']))==cfg['layout']['sha256']
    expected={f"{q['cell']:03}-{q['trial']:03}":q for q in layout}
    assert set(expected)=={f"{k:03}-{i:03}" for k in range(24) for i in range(50)}
    scenes={k:signed(R/'scenes'/(k+'.json')) for k in expected}
    for item in cfg['approved_devices']:gate(item['uuid'])
    save={}
    for log in (A/'logs').glob('robocasa_gr1-score-*.log'):
        for c,k,sec in re.findall(r'committed robocasa_gr1 (\S+) (\d+-\d+) \d+ .*? save ([\d.]+)',log.read_text(errors='replace')):
            assert (c,k) not in save,(log,k)
            save[c,k]=float(sec)
    print('save log records',len(save),flush=True)
    ledger={};ident={};requests=set();deltas=Counter();timing=defaultdict(Counter)
    for c in C:
        b=read(R/c/'signature.json')
        assert b['protocol']==release['protocol'] and b['original'] is None and b['case']==c
        assert b['weight']['checkpoint_sha256']==cfg['model']['checkpoint_sha256']
        assert b['weight']['stats_sha256']==cfg['model']['stats_sha256']
        rows={};ledger[c]=rows
        for p in sorted((R/c/'rows').glob('*.json')):
            k=p.stem; x=signed(p); tr=x['trial'];sc=scenes[k]
            assert x['id']==k and k not in rows and x['sig']==sig(b)
            assert (x['domain'],x['route'],x['round'],x['render_mode'])==(G,'E-'+c,'gr1_fresh','fast')
            assert x['gate']==gate(x['hardware']['uuid']) and x['hardware']['id']!=2
            assert x['finished_s']>=release['unix'] and x['mode']=='tabletop'
            assert tr==dict(expected[k],**{s:sc[s] for s in ('instruction','initial_obs','initial_id','scene_seed')})
            assert x['scene_digest']==sig(sc) and tr['task']==x['task']
            assert (tr['env_seed'],tr['noise_seed'],tr['limit'],tr['B'],tr['slot'])==(0,42,720,1,0)
            pair=sig(dict(scene=sig(sc),trial={s:tr[s] for s in cfg['pairing_fields']}))
            assert x['pairing_key']==pair
            plans=x['plans'];first=plans[0]
            assert first['raw_sha256']==tr['initial_obs']
            key=(pair,tr['initial_id'],x['scene_digest'],first['raw_sha256'],first['image']['sha256'],first['state']['sha256'],tr['instruction'])
            assert ident.setdefault(k,key)==key
            assert len(plans)==x['queries']==x['graph_replays']==60 and x['termination']=='horizon'
            z=signed(R/c/'traces'/(x['sim_trace']+'.json'))
            assert sig(z)==x['sim_trace'] and z['poses']['0']['initial_id']==tr['initial_id']
            assert all(z['poses']['0'][f] for f in ['initial_id_match','rng_match','scene_seed_match'])
            assert z['counts']=={'deferred':660,'real':60} and len(z['plans'])==len(plans)
            assert [u['command'] for u in z['controls']]==x['commands'] and len(x['commands'])==x['steps']==720
            reward=[i for i,u in enumerate(z['controls'],1) if float.fromhex(u['reward_hex'])>0]
            assert bool(reward)==x['success']==z['success']
            sums=Counter()
            for a in plans:
                assert a['executed']==12 and a['noise']==cfg['noise']['sha256'] and a['t5_calls']==1
                rt=a['remote_text'];tx=rt['instance'],rt['request_id']
                assert tx not in requests
                requests.add(tx)
                sums.update(text=rt['encode_s'],textrest=a['prepare_text_s']-rt['encode_s'],queue=a['queue_s'],service=a['service_s'],planning=a['seconds'])
            assert abs(sums['planning']-x['planning_s'])<1e-5
            for m,(n,ms) in z['timing'].items():
                timing[c][m]+=ms/1000
                timing[c][m+'#']+=n
            rows[k]=dict(task=x['task'],cell=x['cell'],trial=tr['trial'],pair=pair,initial_id=tr['initial_id'],scene=x['scene_digest'],
                success=int(bool(reward)),first_reward=reward[0] if reward else None,last_reward=reward[-1] if reward else None,
                steps=x['steps'],plans=x['queries'],blocks=sum(map(len,slots[c]))*x['graph_replays'],
                gpu=x['hardware']['id'],elapsed=x['setup_s']+x['episode_s'],episode=x['episode_s'],setup=x['setup_s'],
                simulation=x['simulation_wait_s'],save=save.get((c,k)),finish=x['finished_s'],**sums)
        assert set(rows)==set(expected)
        for name in ('initial_id','pair','scene'):
            assert len({x[name] for x in rows.values()})==1200,(c,name)
        assert sorted(Counter(r['task'] for r in rows.values()).values())==[50]*24
        print(c,len(rows),sum(x['success'] for x in rows.values()),flush=True)
    assert len(requests)==288000
    dump('ledger.json',dict(raw=ledger,timing=timing,release_unix=release['unix'],protocol=release['protocol'],t5_requests=len(requests)))
    return ledger

def compare(rows):
    rng=np.random.default_rng(42)
    groups=defaultdict(list); result={}
    for k,a in rows['F60'].items():groups[a['task']].append(k)
    for task,ids in sorted(groups.items()):
        ids=sorted(ids)
        z=np.array([[rows[c][k]['success'] for c in C] for k in ids],dtype=np.int8)
        resamp=rng.integers(50,size=(20000,50),dtype=np.int32)
        draws=z[resamp].sum(axis=1,dtype=np.int16)
        for name in ('overall','Novel' if 'PosttrainPnPNovel' in task else 'Close',task):
            result.setdefault(name,[]).append((z,draws))
    ret={}
    for name,v in result.items():
        z=np.concatenate([x for x,_ in v]);draw=sum(a.astype(np.int32) for _,a in v)
        t=ret[name]={'n':len(z),'totals':dict(zip(C,z.sum(axis=0).tolist())),'comparisons':{}}
        for i,c in enumerate(C[:-1]):
            diff=z[:,-1]-z[:,i];w=int((diff>0).sum());l=int((diff<0).sum())
            prob=min(1,2*sum(math.comb(w+l,a) for a in range(min(w,l)+1))/2**(w+l))
            ci=np.percentile((draw[:,-1]-draw[:,i])*100./len(z),[2.5,97.5])
            t['comparisons'][c]=dict(W=w,L=l,net=w-l,delta_pp=(w-l)*100/len(z),ci95_pp=ci.tolist(),p_exact=prob)
    dump('paired_recount.json',ret)
    prior=read(R/'summary.json')
    for name,t in ret.items():
        ref=prior['groups'][name] if name in prior['groups'] else next(a for a in prior['tasks'] if a['task']==name)
        for c,n in t['totals'].items():assert ref['paths'][c]['successes']==n
        for c,v in t['comparisons'].items():
            for key,number in v.items():
                assert np.allclose(ref['comparisons'][c][key],number,rtol=1e-10,atol=1e-10),(name,c,key)
    print('cross-check OK',ret['overall'])

if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    compare(scan() if len(sys.argv)==1 else read(D/'ledger.json')['raw'])
