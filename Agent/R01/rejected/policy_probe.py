"""Run only the selected two-step trajectory, including B=1 observation to action."""
from r01 import *
from route import score
from loopskip.wam.eval_libero import to_libero_actions
from loopskip.wam.batched import groups
from time import perf_counter_ns
def select(state,weights):
    return np.where(score(state,weights)>0,'C','A').tolist()
def run_selected(m,cache,cond,state,weights):
    before=perf_counter_ns()
    labels=select(state,weights)
    lookup=list(groups(labels))
    routed=perf_counter_ns()
    predictions=np.empty((len(labels),8,7),dtype=np.float32)
    paths=[];copies=0
    for name,ids in lookup:
        start=perf_counter_ns()
        if len(ids)==len(labels):sub,conditions=cache,cond
        else:
            k,v,a=cache
            use=set(j for s in PLANS[name][0].split('|') for j in slots(s))
            sub=tuple([[t[ids] if i in use else None for i,t in enumerate(seq)] for seq in (k,v)])+(a,)
            conditions=(None,cond[1][ids],[(key[ids],val[ids]) for key,val in cond[2]])
        copies+=perf_counter_ns()-start
        y,tr=predict(m,sub,conditions,*PLANS[name])
        predictions[ids]=y
        assert sum(map(len,tr))==36
        paths.append(dict(path=name,ids=ids,actual=tr))
    return predictions,dict(labels=labels,route_us=(routed-before)/1e3,copy_us=copies/1e3,
        action_inclusive_ms=(perf_counter_ns()-before)/1e6,paths=paths)
@torch.inference_mode()
def verify():
    from parity import inputs
    cfg=json.loads((R/'freeze.json').read_text())
    for p,h in cfg['sha'].items():assert hashlib.sha256((R/"rejected"/p if p=="route.py" else Path(p)).read_bytes()).hexdigest()==h
    weights=np.array(cfg['theta'],np.float32)
    m,info=load('final.pt')
    w=Windows(DATA)
    dev=json.loads((R/'split.json').read_text())['dev']
    rows=[r['idx'] for r in dev]
    features=w.normalizer['state'].forward(w.states[rows]).numpy()
    picked=select(features,weights)
    if not (R/'raw/b1_route.json').exists():
        examples=[rows[picked.index(k)] for k in ('A','C')]
        print('B1 frames',examples)
        feed=list(inputs(w,examples))
        times=[];outputs=[]
        for i in range(6):
            image,st,instruction,_=feed[i%2]
            idx=examples[i%2]
            start=perf_counter_ns()
            state=w.normalizer['state'].forward(torch.tensor(st)[None])
            text,mask=w.text(w.prompt(idx))
            obs=dict(context=text[None].float(),context_mask=mask[None],proprio=state[:,None],first_frame_latents=m.parent.encode_image(image[None]))
            cache,cond=observe(m,obs)
            y,report=run_selected(m,cache,cond,state.numpy(),weights)
            cmd=to_libero_actions(w.normalizer['action'].backward(torch.tensor(y))[0].numpy())
            elapsed=(perf_counter_ns()-start)*1e-6
            outputs.append(cmd)
            times.append(dict(total_ms=elapsed,**report))
            assert report['labels']==['AC'[i%2]]
            print(i,report['labels'],elapsed)
        assert np.max(np.abs(np.array(outputs[2:])-np.array(outputs[:-2])))<1e-5
        lat=[]
        for j in range(1100):
            x=features[j%80:j%80+1]
            t=perf_counter_ns()
            list(groups(select(x,weights)))
            lat.append((perf_counter_ns()-t)/1e3)
        (R/'raw/b1_route.json').write_text(json.dumps(dict(samples=times,frames=examples,
            p50_p95_ms=np.percentile([t['total_ms'] for t in times[2:]],[50,95]).tolist(),route_us=np.percentile(lat[100:],[50,95]).tolist()),indent=1))
    for group in ['dev','test']:
        destination=R/'raw'/('actual_'+group);destination.mkdir(exist_ok=True)
        for i in range(0,80,4):
            out=destination/f'{i:03}.npz'
            if out.exists(): continue
            f=R/'raw'/group/f'{i:03}.npz'
            if not f.exists():continue
            x=np.load(f)
            cache,cond=torch.load(f.with_suffix('.pt'),map_location='cpu',mmap=True,weights_only=True)
            y,report=run_selected(m,cache,cond,x['state'],weights)
            ref=np.stack([x[k][l] for l,k in enumerate(report['labels'])])
            err=float(abs(y-ref).max())
            assert err<1e-4 and np.array_equal(y[:,:,6]>0,ref[:,:,6]>0),(group,i,err)
            print(group,i,report['labels'],err,round(report['action_inclusive_ms'],2))
            with out.open('xb') as h:np.savez(h,ix=x['ix'],router=y,report=json.dumps(dict(error=err,**report)))
if __name__=='__main__':verify()
