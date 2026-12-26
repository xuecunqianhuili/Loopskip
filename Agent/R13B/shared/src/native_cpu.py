"""Offline CPU diagnostics on actual scheduled observations. No optimizer or training-gate authorization."""
from engine13 import *
from frames13 import pool,noise,load_wan21_vae
from text13 import WanTextEncoder,HuggingfaceTokenizer
from pack13 import readpacket
@torch.no_grad()
def sample():
    x=readpacket(-1); pos=x['position']
    sc=windows()[pos]['sc']
    idx=np.array([np.where(sc)[0][0],np.where(~sc)[0][0]])
    we=windows()[pos[idx]]
    assert we['future'].all()
    tokens=read(P/'index.json')['prompts']
    words=[tokens[i] for i in x['prompt_id'][idx]]
    with torch.device('meta'):t=WanTextEncoder()
    t.load_state_dict(loadpt(WAN/'models_t5_umt5-xxl-enc-bf16.pth'),assign=True,strict=True)
    t.eval().requires_grad_(False)
    ids,mask=HuggingfaceTokenizer(str(WAN/'google/umt5-xxl'),seq_len=128,clean='whitespace')(words,return_mask=True,add_special_tokens=True)
    ctx=t.token_embedding(ids).float()
    for layer in t.blocks:ctx=layer.float()(ctx,mask.bool(),pos_bias=None)
    ctx=t.norm.float()(ctx);ctx[~mask.bool()]=0
    print('text',words,ctx.shape,stamp())
    del t
    v=load_wan21_vae(WAN/'Wan2.1_VAE.pth',device='cpu')
    def one(a):
        pixels=torch.from_numpy(a[idx]).permute(0,3,1,2).contiguous().float()/255*2-1
        ret=v.model.encode(pixels[:,:,None],v.scale);v.model.clear_cache()
        return ret
    z=one(x['image']);y=pool(one(x['future']))-pool(z)
    print('visual',z.shape,y.shape,stamp())
    return dict(first_frame_latents=z,context=ctx,context_mask=mask.bool(),proprio=normalizers()['state'].forward(torch.from_numpy(x['state'][idx])),
        action=normalizers()['action'].forward(torch.from_numpy(x['action'][idx])),noise=noise(we['main_seed']),aux_noise=noise(we['aux_seed']),
        sc=torch.tensor(we['sc'].copy()),choice=torch.tensor(we['choice'].copy(),dtype=torch.long),u=torch.tensor(we['u'].copy()),
        action_is_pad=torch.arange(32)[None]>=torch.tensor(we['valid'].copy())[:,None],delta=y,future_mask=torch.ones(2,dtype=torch.bool))
if __name__=='__main__':
    with locked(R/'cpu_native.lock',False):
        torch.manual_seed(42);torch.set_num_threads(1)
        b=sample()
        model=policy.build(BENCH,torch.device('cpu')).train()
        evidence=dict(stage='CPU preflight only',future='raw independent single-frame difference, before RMS',formal_updates=0,
            heads=sum(p.numel() for p in model.head_params()),factors=sum(p.numel() for p in model.lora_params()),
            modules=[dict(physical=name,module=id(m),A=id(m.A),B=id(m.B)) for name,m in zip(policy.TARGETS,model.adapters())])
        for name,fn in [('deployment',policy.g1),('gradients',policy.g2)]:
            evidence[name]=fn(model,b);print(name,stamp(),evidence[name]['status'])
            write(C/'native_cpu.json',evidence)
