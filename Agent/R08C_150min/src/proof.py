"""Bitwise tests on real observations. The reference uses native full-stack prefill and velocity."""
import numpy as np
import torch
from loopedwam.models.elastic import cache_text_kv
from adapter.eval_libero import to_libero_actions
from policy import th,same,pad
from waves import bit_hash
from paths import need,expected,specs,validate_trace
from journal import hashobj

def equality_arrays(name,a,b,proof):
    proof[name]=[bit_hash(a),bit_hash(b),float(np.max(np.abs(a-b)))]
    need(a.shape==b.shape and a.dtype==b.dtype and proof[name][0]==proof[name][1],('output',name,proof[name]))
@torch.inference_mode()
def reference(pol,obs,raw,cmd,proof):
    spec=pol.x
    n=spec['n'];e=pol.e;parent=e.parent;p=pol.p
    sample=torch.randn((1,32,7),generator=torch.Generator(device='cpu').manual_seed(spec['noise_seed']),dtype=torch.float32)
    z=sample.to('cuda').expand(len(obs),-1,-1).contiguous()
    same('noise',pol.z,z,proof)
    images,state,ctx,mask=args=pol.tensors(obs)
    for name,x,y in zip(['images','state','text','mask'],pol.args,args):
        same(name,x,y,proof)
    times,dt=parent.infer_action_scheduler.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
    same('time',pol.times,times,proof);same('delta',pol.deltas,dt,proof)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lat=pol.vae.model.encode(images.unsqueeze(2),pol.vae.scale).float()
        pol.vae.model.clear_cache()
        same('latents',pol.latents,lat,proof)
        pro=pol.norm['state'].forward(state)
        if pol.ev and pol.ea:
            context,cm,keys,values,am=e.prefill(dict(context=ctx,context_mask=mask,proprio=pro[:,None],first_frame_latents=lat))
            same('context',pol.clean_ctx,context,proof)
            cond=e.conditioning(e.student_action,context,cm)
            kv=list(zip(keys,values))
        elif not pol.ev and not pol.ea:
            cond=p.prefill(dict(context=ctx,mask=mask,proprio=pro,latents=lat),1)
            kv=cond[0]
        else:
            # Independently execute the selected parent visual expert at the same conditioning input.
            prop=parent.proprio_encoder if pol.ea else p.proprio_encoder
            c=torch.cat((ctx,prop(pro[:,None]).to(ctx.dtype)),1)
            cm=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
            same('mixed_context',pol.clean_ctx,c,proof)
            vexp=parent.video_expert if pol.ev else p.video
            v=vexp.prepare(x=lat,timestep=lat.new_zeros(len(lat)),context=c,context_mask=cm,action=None,fuse_vae_embedding_in_latents=True)
            att=torch.ones((424,424),dtype=torch.bool,device=z.device);am=att[392:]
            if pol.ev:
                keys,values=parent.mot.prefill_video_cache_tensor(v[0],v[5],v[2],v[3],v[4],att[:392,:392])
                kv=list(zip(keys,values))
            else:
                x=v[0];kv=[]
                for b in p.video.blocks:
                    x,k,u=p._vision(b,x,v[5],v[2],v[3],v[4],att[:392,:392]);kv.append((k,u))
                keys,values=zip(*kv)
            if pol.ea:cond=e.conditioning(e.student_action,c,cm)
            else:cond=kv,am,cm[:,None,:].expand(-1,32,-1).unsqueeze(1),cache_text_kv(p.action,p.action.text_embedding(c)),None,None
        for i,((a,b),(k,v)) in enumerate(zip(pol.kv,kv,strict=True)):
            same('K'+str(i),a,k,proof);same('V'+str(i),b,v,proof)
        for j,(prev,t,delta,d,v,after) in enumerate(pol.history):
            same(f'z{j}',prev,z,proof)
            need(float(d)==1/n,'d')
            native=times[j].expand(len(z))
            if pol.ea:
                speed=e.velocity(z,(times[j]/1000).expand(len(z)),cond,(keys,values,am),loops=spec['ka'][j],d=1/n,native_timestep=native)
            else:speed=p.velocity(z,native,cond,1,1/n)
            same(f'speed{j}',v,speed,proof)
            z=z+speed*dt[j]
            same(f'updated{j}',after,z,proof)
    ref=pol.norm['action'].backward(z).cpu().numpy()
    equality_arrays('full',raw,ref,proof)
    equality_arrays('executed',raw[:,:10],ref[:,:10],proof)
    equality_arrays('grip',cmd[:,:,6],np.stack([to_libero_actions(r) for r in ref])[:,:,6],proof)

def token_hashes(pol):
    return [(th(k),th(v)) for k,v in pol.kv]
def visual(pol,obs):
    """Same observation and physical weights, no reuse of any latent or cache."""
    checks={}
    spec=pol.x;kv=token_hashes(pol)
    def run(ident):
        try:
            pol.x=specs()[ident]
            pol(obs,debug=True)
            return token_hashes(pol)
        finally:pol.x=spec
    base=run('A4')
    need(len(kv)==spec['vision_blocks'] and kv[:27]==base[:27],'four-round prefix mismatch')
    five=run('VC')
    need((kv==five if spec['kv']==5 else kv[:33]==five[:33]),'five-round mismatch')
    return dict(actual=kv,A4=base,VC=five)

def exercise(pol,real):
    groups=[]
    hooks=[]
    # Block.forward is bypassed in native MoT. Its self-attention query linear runs exactly once per block.
    for tag,blocks in (('v',pol.vision),('a',pol.action)):
        for i,b in enumerate(blocks):
            hooks.append(b.self_attn.q.register_forward_hook(lambda m,ins,out,t=tag,j=i:groups.append([t,j,len(out)])))
    results=[]
    try:
        spec=pol.x;path=expected(spec)
        calls=[['v',i,4] for i in path['vision']]+[['a',i,4] for step in path['steps'] for i in step['action']]
        for j,obs in enumerate([real,[real[0],pad(1),real[2],pad(3)],[pad(0),real[1],pad(2),real[3]]]):
            groups.clear()
            raw,cmd,shapes,sig=pol(obs,debug=True)
            need(groups==calls and sig==hashobj(path),'hook counts/identity')
            d=dict(mask=[not x.get('placeholder',False) for x in obs],shapes=shapes,
                   hook=list(groups),trace=pol.trace,norms=pol.diag,output=bit_hash(raw),
                   velocity=[th(h[4]) for h in pol.history],after=[th(h[5]) for h in pol.history],
                   time=pol.times.tolist(),dt=pol.deltas.tolist(),d=[h[3] for h in pol.history])
            if spec['kv']==4:
                d['reference']={}
                reference(pol,obs,raw,cmd,d['reference'])
            elif j==0:d['prefix']=visual(pol,obs)
            again,commands,_,_=pol(obs)
            equality_arrays('repeat',raw,again,d);equality_arrays('command',cmd,commands,d)
            results.append(d)
        return results
    finally:
        for h in hooks:h.remove()
