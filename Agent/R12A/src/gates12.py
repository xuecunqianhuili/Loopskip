"""Offline-only numerical gates. Never run the R11 evaluation driver."""
from base12 import *
from protocol12 import get_spec,state11
from pair12 import *
import gates11, sys
from unittest.mock import patch
def synthetic():
    zero=np.zeros((4,8,7),np.float32)
    ref=dict(u=zero,physical=zero,cmd=np.ones((4,8),np.int8))
    slow=zero.copy();fast=zero.copy()
    slow[0,:,:6]=1;fast[1,:,:6]=1;fast[3,5,6]=1
    def err(x):return errors(x,x,np.sign(1-2*x[:,:,6]).astype('i1'),ref)
    y=advantage(err(fast),err(slow))['y']
    same(y,np.array([-1,1,0,.0125],np.float32))
    return y.tolist()
def fingerprints(out):
    def flat(prefix,d):
        for k,v in sorted(d.items()):
            name=prefix+'/'+k
            if isinstance(v,dict):yield from flat(name,v)
            else:yield [name,str(v.dtype),list(v.shape),sha(v.tobytes())]
    return list(flat('',{k:v for k,v in out.items() if k not in ('trace','audit_trace','timing')}))
def gate_dir(spec,routes,phase):
    return OUT/'checks'/spec['version']/phase/routes
@torch.inference_mode()
def g1(runner,rows,routes,final=False,audit=False):
    p=runner.p;obs=runner.obs
    rng=torch.random.get_rng_state()
    independent=obs.args(p,rows)
    assert torch.equal(rng,torch.random.get_rng_state())
    visual=p.net.parent.mot
    post=visual._post;video=[];tap={};vid={id(b):i for i,b in enumerate(p.net.parent.video_expert.blocks)}
    def watch(block,*a,**kw):
        x=post(block,*a,**kw)
        j=len(video);video.append(vid[id(block)])
        if j in (20,26):tap[j]=x.clone()
        return x
    with patch.object(visual,'_post',watch):
        shared=runner.batch(rows,routes,details=True,additional=audit)
    assert video==SCHEDULE
    # Check taps against the unmodified native prefill without extraction.
    visible=rows>=0
    v3,v4=tap[20],tap[26]
    f=shared['features']
    same(f['V4'],v4.float().mean(1).cpu().numpy()[visible])
    same(f['V4_minus_V3'],(v4.float()-v3.float()).mean(1).cpu().numpy()[visible])
    assert np.allclose(f['text'],np.stack([v[m].double().mean(0).float().cpu().numpy() for v,m in zip(independent[2],independent[3])])[visible],atol=1.e-5,rtol=1e-6)
    same(f['state'],p.state.forward(independent[1]).cpu().numpy()[visible])
    video.clear();tap.clear()
    with patch.object(visual,'_post',watch):
        reverse=runner.batch(rows,routes[::-1],features=False,details=True)
    assert video==SCHEDULE
    same(v3,tap[20]);same(v4,tap[26])
    logs={}
    for r in routes:
        ref=gates11.reference(p,independent,r)
        a=shared['trace'][r]
        assert ref.keys()==a.keys()
        for name,t in ref.items():
            for src,target in [('shared',a[name]),('rev',reverse['trace'][r][name])]:
                try:same(t,target)
                except AssertionError:
                    print('mismatch',src,r,name,t.dtype,target.dtype,t.shape,target.shape,(t-target.to(t.device)).abs().max(),(t!=target.to(t.device)).sum(),gates11.signature(t),gates11.signature(target),flush=True)
                    raise
        record=dict(step_hashes={k:gates11.signature(v) for k,v in a.items()},times=([1000,800,600,400,200] if r=='S' else [1000,500]),
             d=paths11.PLANS[r]['d'],calls=len(SLOTS[r])*paths11.PLANS[r]['N'],slots=SLOTS[r],physical=[SCHEDULE[t] for t in SLOTS[r]])
        if final or audit:
            native,tr=gates11.deployment(p,independent,r)
            for k,t in native.items():same(t,a[k])
            record.update(FFN=tr['ffn_ids'],K=tr['k_reads'],V=tr['v_reads'])
        logs[r]=record
    if audit:
        args=obs.args(p,rows,True,True)
        same(args[-1],noise(None,True).to(p.device))
        for r in routes:
            p.set_route(r)
            same(p.plan(args).cpu().numpy()[visible],shared['audit_predictions'][r]['physical'])
            assert [s for s,_ in p.calls]==SLOTS[r]*paths11.PLANS[r]['N']
    return dict(traces=logs,raw_taps=[gates11.signature(v3),gates11.signature(v4)],visual=video,initial=hashes(independent[-1]).astype('U').tolist(),
                data=fingerprints(shared),uniform42=audit)
@torch.inference_mode()
def g2(runner,routes):
    obs=runner.obs;rows=obs.batches['train'][0].copy()
    rows[1:]=-1
    current=int(rows[0])
    a=runner.batch(rows,routes)
    # Substitute all later images in this test observation reader. Only o_t may be touched.
    orig=obs.image;reads=[]
    def replace(row,v):
        reads.append(int(row))
        return orig(row,v) if row<=current else np.zeros_like(orig(row,v))
    copies={k:x[current].copy() for k,x in runner.gt.items() if k!='key'}
    try:
        for k,x in copies.items():runner.gt[k][current]=x[::-1]
        with patch.object(obs,'image',replace):
            b=runner.batch(rows,routes)
    finally:
        for k,x in copies.items():runner.gt[k][current]=x
    assert reads==[current,current]
    c=runner.batch(rows,routes,audit=True)
    for k,x in a['features'].items():
        same(x,b['features'][k]);same(x,c['features'][k])
    for r in routes:
        for k in ('physical','u','cmd','initial'):same(a['predictions'][r][k],b['predictions'][r][k])
        assert a['predictions'][r]['E'][0]!=b['predictions'][r]['E'][0]
        assert a['predictions'][r]['initial'][0]!=c['predictions'][r]['initial'][0]
    return dict(status='PASS',current=current,reads=reads,GT_reversed='error changed on every path',future='all later images replaced',X_bitwise=True,
                predictions_bitwise=True,noise_invariance_X=True,synthetic_y=synthetic())
def check_control(i,spec,routes):
    check(i)
    s=state11()
    if s.get('stop') or s.get('pending') or s['model']!=spec['model'] or not set(routes)<=set(s['routes']):raise SystemExit(76)
def worker(version,routes,i,phase):
    spec=get_spec(version);d=gate_dir(spec,routes,phase)
    todo=read('plans/gate_batches.json')
    runner=Runner(make_policy(spec,i),Input())
    print(now(),i,'loaded',phase)
    if not (d/'G2.json').exists():
        try:
            with lock(d/'G2.lock'):
                if not (d/'G2.json').exists():
                    check_control(i,spec,routes)
                    save(d/'G2.json',g2(runner,routes))
        except BlockingIOError:pass
    for n,(s,j,k) in enumerate(todo):
        f=d/f'g1-{n:03d}.json'
        if f.exists():continue
        try:
            with lock(f.with_suffix('.lock')):
                if f.exists():continue
                check_control(i,spec,routes)
                rows=runner.obs.batches[s][j].copy();rows[k:]=-1
                t=time.time()
                results=g1(runner,rows,routes,phase!='initial',audit=(phase!='initial' or n in (0,1,80,81)))
                save(f,dict(status='PASS',gpu=i,uuid=os.environ['CUDA_VISIBLE_DEVICES'],spec=spec['signature'],routes=routes,split=s,batch=j,
                            active=k,rows=rows.tolist(),duration_s=time.time()-t,at=now(),**results))
                print(now(),i,n,s,j,k,'PASS',time.time()-t)
        except BlockingIOError:continue
if __name__=='__main__':worker(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
