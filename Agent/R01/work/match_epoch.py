"""Same 80 R01 test windows for epoch_05. Require identical frozen visual tensors."""
from r01 import *
@torch.inference_mode()
def run():
    early,_=load('epoch_05.pt')
    final,_=load('final.pt')
    # Compare all visual/proprio inputs and weights exactly. Never reuse the action text KV.
    for field in ['video_expert','proprio_encoder']:
        a=getattr(early.parent,field).state_dict()
        b=getattr(final.parent,field).state_dict()
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    del final
    w=Windows(DATA);lat=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    out=R/'raw/epoch05_match';out.mkdir(exist_ok=True)
    for i in range(0,80,4):
        dest=out/f'{i:03}.npz'
        if dest.exists():continue
        same=R/'raw/test'/f'{i:03}.npz'
        x=np.load(same)
        ix=x['ix'].tolist()
        s=data(w,lat,ix)
        cache,_=torch.load(same.with_suffix('.pt'),map_location='cpu',mmap=True,weights_only=True)
        c,mask=early.parent._append_proprio_to_context(s['context'],s['context_mask'],s['proprio'][:,0])
        cond=early.conditioning(early.student_action,c,mask)
        if i==0:
            actual,other=observe(early,s)
            assert all(torch.equal(a,b) for av,bv in zip(actual[:2],cache[:2]) for a,b in zip(av,bv))
            print('Identical video/proprio parameters and exact full KV equality on first batch')
        y=dict(ix=ix,target=s['action'][:,:8].numpy())
        assert np.array_equal(y['target'],x['target'])
        for k in ('A','B','C','D','G6'):
            y[k],_=predict(early,cache,cond,*PLANS[k])
        with dest.open('xb') as f:np.savez(f,**y)
        print(i)
    for k in ('A','B','C','D','G6'):
        print(k,np.mean([np.square(np.load(p)[k].astype(float)-np.load(p)['target']).mean() for p in sorted(out.glob('*.npz'))]))
if __name__=='__main__':run()
