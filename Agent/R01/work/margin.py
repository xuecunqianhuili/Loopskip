"""Stress a routing threshold with the same planner inputs, across B=1/B=4."""
from r01 import *
from loopskip.wam.router import load_wam_router,wam_joint_features
@torch.inference_mode()
def main():
    m,info=load('final.pt')
    router,gate,_=load_wam_router(P/'outputs/wam_libero/h8_e8_stage2_routers/joint.pt',
         device='cpu',expected_identity=info['identity'])
    result=[]
    for i in range(0,80,4):
        folder=R/'raw/dev'
        cache,cond=torch.load(folder/f'{i:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        obs=torch.tensor(np.load(folder/f'{i:03}.npz')['state'])
        z=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous()
        t=torch.ones(4)
        x=m.forward_prelude_slot0(z,m.base_tmod(t,d=.5),cond,cache)
        f=wam_joint_features(x,cache[1][0],obs,t,t*.5,t*0,exec_prefix=8)
        def gear(ft,val):
            return router.select_gear(ft,t[:len(ft)],epsilon=(val,val)).tolist()
        natural=gear(f,.16)
        batch=router(f)[0]
        for j in range(4):
            single=f[j:j+1]
            a=router(single)[0][0]
            b=batch[j]
            # Force a threshold on a measured boundary. Use the smallest score itself to test <= .
            eps=min(a[0].item(),b[0].item())
            result.append(dict(index=i+j,margin=float(abs(a[:-1]-.16).min()),max_error=float((a-b).abs().max()),
                natural=[gear(single,.16)[0],natural[j]],stress=[gear(single,eps)[0],gear(f,eps)[j]],eps=eps))
    (R/'raw/margin.json').write_text(json.dumps(result))
    print('closest',min(result,key=lambda r:r['margin']),'max',max(r['max_error'] for r in result),
       'natural',sum(a!=b for a,b in [r['natural'] for r in result]),'stress',sum(a!=b for a,b in [r['stress'] for r in result]))
if __name__=='__main__':main()
