"""Numerical diagnostics using two real examples, isolated CPU FP32, never counted."""
from state19 import *
from loopedwam.models.donors import load_wan21_vae
from frames13 import pool,noise,normalizers
def sample():
    data=pk.readpacket(SWITCH)
    win=pk.windows()[data['position']]
    known=text.offsets()[data['prompt_id']]<text.config()['legacy_size']
    idx=np.array([np.flatnonzero((win['sc']==v)&known&win['future'])[0] for v in [True,False]])
    w=win[idx]
    context,mask=text.features(data['prompt_id'][idx])
    model=load_wan21_vae(e.WAN/'Wan2.1_VAE.pth',device='cpu')
    @torch.no_grad()
    def one(a):
        px=torch.from_numpy(a).permute(0,3,1,2).contiguous().float()/255*2-1
        ret=model.model.encode(px[:,:,None],model.scale);model.model.clear_cache();return ret
    z=one(data['image'][idx])
    y=pool(one(data['future'][win['future'].cumsum()[idx]-1]))-pool(z)
    delta=y/torch.tensor(SW['scale']['s'])[None,None,:,None,None]
    action=torch.from_numpy(data['action'][idx])
    return idx.tolist(),dict(first_frame_latents=z,context=context,context_mask=mask,proprio=normalizers()['state'].forward(torch.from_numpy(data['state'][idx])),
        action=normalizers()['action'].forward(action),action_raw=action,noise=noise(w['main_seed']),aux_noise=noise(w['aux_seed']),
        sc=torch.tensor(w['sc'].copy()),choice=torch.tensor(w['choice'].copy(),dtype=torch.long),u=torch.tensor(w['u'].copy()),
        action_is_pad=torch.arange(32)[None]>=torch.tensor(w['valid'].copy())[:,None],delta=delta,future_mask=torch.ones(2,dtype=torch.bool))
def run():
    torch.set_num_threads(1)
    assert rates(SWITCH)==LR['origin_lr'] and rates(SWITCH+500)==LR['warm_lr'] and rates(END)==LR['final_lr']
    idx,data=sample()
    print(stamp(),'real observations',idx)
    r=object.__new__(e.Runtime);r.dev=torch.device('cpu');r.rank=0;r.world=1;r.micro=2;r.recompute=False
    r.net=e.policy.build(BENCH,r.dev).train()
    r.lora=r.net.lora_params();r.head=r.net.head_params();r.leaves=r.lora+r.head
    r.sizes=[p.numel() for p in r.leaves];r.nl=sum(r.sizes[:48])
    x=origin()
    opt=Continuation(r);opt.restore(x)
    print(stamp(),'optimizer restored')
    frozen=e.policy.frozen_hash(r.net)
    tot,_,_,row=r.accumulate(data,x['lam'],probe=True)
    update=opt.update(tot,2)
    assert frozen==e.policy.frozen_hash(r.net)
    assert min(row[k] for k in ('g_main','g_head','g_future'))>0
    assert hashstate(opt.ema)!=SW['EMA']
    saved=opt.snap()
    again=Continuation(r);again.restore(saved)
    report=dict(status='PASS',formal_updates=0,mode='CPU FP32 2-sample switch diagnostic',batch_index=SWITCH,slots=idx,
      frozen_unchanged=True,frozen=frozen,rng_readback=SW['rng'],diagnostic=update,metrics=row,step_before=SWITCH,
      lr_knots={n:rates(n) for n in [SWITCH,SWITCH+1,SWITCH+500,*MILESTONES]},restored=hashstate(again.snap()),
      original_cursor=cursor(SWITCH),next_cursor=cursor(SWITCH+1),when=stamp())
    write(C/'cpu_restore.json',report)
    print(stamp(),'PASS',row,update)
if __name__=='__main__':run()
