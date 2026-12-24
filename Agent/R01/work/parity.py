"""Exercise real weights in single, mixed and reordered batches on raw demonstrations."""
from r01 import *
from loopskip.wam.policy import WAMSkipPolicy,DEFAULT_PROMPT
from loopskip.wam.batched import predict_many
from loopskip.wam.eval_libero import to_libero_actions
from loopskip.wam.model import ACTION_GEAR_SLOTS, VIDEO_FAST_SLOTS
from loopskip.wam.router import wam_video_gate_features
sys.path.insert(0,str(Path.cwd()/'third_git/LoopedWAM/scripts'))
from precompute_latents import decode_at,resize
def inputs(w,ix):
    stamps=np.load(DATA/'windows.npz')['timestamps']
    for j,i in enumerate(ix):
        views=w.episodes()[w.episode_of[i]]['videos']
        frames=[decode_at(v['path'],[v['from_timestamp']+float(stamps[i])])[0] for v in views.values()]
        image=torch.cat([resize(f,[224,224],antialias=True) for f in frames],-1)*2-1
        yield image,w.states[i].numpy(),w.prompt(i).removeprefix(DEFAULT_PROMPT.format(task='')),j*.001
@torch.inference_mode()
def main():
    w=Windows(DATA)
    ix=[r['idx'] for r in json.loads((R/'split.json').read_text())['dev'][0:12:4]]
    feed=list(inputs(w,ix))
    print(ix)
    p=WAMSkipPolicy(CK/'final.pt',DATA/'dataset_stats.json',VAE,VAE.parent,router_path=P/'outputs/wam_libero/h8_e8_stage2_routers/joint.pt',device='cpu',text_cache=DATA/'text')
    m=p.model
    state={'index':None,'forced':False}
    seen=[]
    normal=p.normalizer['action']
    back=normal.backward
    def wrap(z):
        state['norm']=z.numpy().copy()
        return back(z)
    normal.backward=wrap
    run=m._run_slot
    def tap(mot,index,slot,*args):
        seen.append([slot,index,len(args[0])])
        return run(mot,index,slot,*args)
    m._run_slot=tap
    pre=m.prefill
    def cache(*args,**kw):
        out=pre(*args,**kw)
        v=[j for j,k in enumerate(out[2]) if k is not None]
        assert v==list(VIDEO_FAST_SLOTS if kw['video_mode']=='fast12' else range(30))
        state['video'].append([kw['video_mode'],len(out[0]),v])
        return out
    m.prefill=cache
    gate=p.video_gate.should_use_fast12
    choose=p.router.select_gear
    forced=[[4,6],[2,0],[6,4]]
    def gate_test(f,t):
        state['gate']=p.video_gate(f).tolist()
        return (f[:,-1]>.0005)&(f[:,-1]<.0015) if state['forced'] else gate(f,t)
    def choose_test(f,tau,**kw):
        vals=p.router(f)[0]
        if kw['restrict_fast_video']: vals=vals[:,:4]
        ids=(f[:,-1]*1000).round().long().tolist()
        step=int(tau[0]<.75)
        for r,j in enumerate(ids):
            state['risk'][j].append((vals[r,:-1]-(.16 if not step else .12)).tolist())
        return torch.tensor([forced[i][step] for i in ids]) if state['forced'] else choose(f,tau,**kw)
    p.video_gate.should_use_fast12=gate_test
    p.router.select_gear=choose_test
    encode=m.parent.encode_image
    def vae(images):
        result=encode(images)
        state['latent']=result.clone()
        return result
    m.parent.encode_image=vae
    def evaluate(ids,single):
        q=[feed[j] for j in ids]
        seen.clear()
        state.update(video=[],risk={j:[] for j in ids},gate=[None]*len(ids))
        result=[p.infer_with_telemetry(*q[0])] if single else predict_many(p,q)
        rows={}
        expected=[]
        from loopskip.wam.batched import groups
        for v,vid in groups([x[1]['video_mode'] for x in result]):
            for t in (0,1):
                expected.append([0,0,len(vid)])
                for g,gi in groups([result[k][1]['action_gears'][t] for k in vid]):
                    for j in ACTION_GEAR_SLOTS[g][1:]:
                        expected.append([j,m.student.virtual_schedule()[j][1],len(gi)])
        assert expected==seen,(expected,seen)
        for i,(j,(a,log)) in enumerate(zip(ids,result)):
            rows[j]=dict(gear=log['action_gears'],video=log['video_mode'],risk=state['risk'][j],
                         gate=state['gate'][i],norm=state['norm'][i],raw=a,cmd=to_libero_actions(a),
                         latent=state['latent'][i].numpy())
        print('call',ids,[r['gear'] for r in rows.values()],[r['video'] for r in rows.values()])
        records.append(dict(ids=ids,single=single,actual=seen.copy(),visual=state['video'],mode=case))
        return rows
    tests={};records=[]
    for case in ['G4','mixed','Joint']:
        state['forced']=case=='mixed'
        p.mode='4' if case=='G4' else 'router'
        ids=[0,2] if case=='G4' else [0,1,2]
        ref={}
        for i in ids:
            p.reset_episode(i)
            ref.update(evaluate([i],True))
        compare=[]
        for order in (ids,ids[::-1]):
            p.reset_episode(42)
            out=evaluate(order,False)
            for i in ids:
                a,b=ref[i],out[i]
                errors={k:float(np.abs(a[k]-b[k]).max()) for k in ['norm','raw','cmd','latent']}
                result=dict(id=i,order=order,gear=a['gear'],video=a['video'],gate=a['gate'],**errors)
                assert a['gear']==b['gear'] and a['video']==b['video']
                if a['risk']:
                    u=np.concatenate(a['risk']);v=np.concatenate(b['risk'])
                    result.update(nearest=float(np.abs(u).min()),changes=int(np.sum((u<=0)!=(v<=0))),
                        score_error=float(np.abs(u-v).max()),gate_delta=abs(a['gate']-b['gate']))
                compare.append(result)
        tests[case]=compare
        print(case,compare)
        (R/'raw/parity.json').write_text(json.dumps(dict(tests=tests,records=records),indent=1))
        if case=='G4':
            # Diagnostic only: archived GPU BF16 vs CPU FP32 VAE differ in precision.
            s=data(w,LatentCache(DATA/'observations',len(w),(16,1,28,56)),[ix[0]])
            raw=torch.from_numpy(ref[0]['latent'])[None]
            diff=(raw-s['first_frame_latents']).abs()
            arch=np.load(R/'raw/dev/000.npz')['A'][0]
            m.dense_first_frame=True
            s['first_frame_latents']=raw
            y,_=predict(m,*observe(m,s),*PLANS['A'])
            cache_test=dict(vae_dtype=str(next(m.parent.vae.parameters()).dtype),max_latent=diff.max().item(),
                     mean_latent=diff.mean().item(),archived_vs_direct=float(np.abs(arch-ref[0]['norm']).max()),
                     same_input_vs_direct=float(np.abs(y[0]-ref[0]['norm']).max()))
            print(cache_test)
            (R/'raw/latent.json').write_text(json.dumps(cache_test))
            m.dense_first_frame=False
    assert max(r[k] for rr in tests.values() for r in rr for k in ['norm','raw','cmd'])<1e-4
if __name__=='__main__':main()
