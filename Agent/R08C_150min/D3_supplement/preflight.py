import sys,os,json,hashlib,time
from guard import ROOT,B,read,atomic,digest,now,P
from paths import need,bind,specs,expected
from journal import locked_asset,encode,hashobj
from runner import permit
import assets,simulation
def main():
    permit()
    old=read(B/'plans/assets.common.json')
    cfg=read('plans/assets.expected.json')
    f={}
    for k in ('E','stats','VAE','text'):
        permit()
        a=old['files'][k]
        f[k]=assets.asset(a['path'],a['sha256'])
        need(f[k]==a,k)
        print('asset match',k,now())
    env=assets.inspect_code(cfg)
    env.update(assets.conditions(f['stats']['path']))
    for key in ('harness','versions','imports','sources','python','system','executable','tasks','affine','text_cache_sha256','prompts','prompt_template'):
        need(env[key]==old['environment'][key],('environment drift',key))
    need(f['E']['sha256']==cfg['E']['expect_sha256'] and f['stats']['sha256']==cfg['stats']['expect_sha256'],'pins')
    need(digest('checks/b1_inputs.npz')==read(B/'checks/b1_source.json')['archive'],'observations')
    new=dict(old,environment=env)
    locked_asset('plans/assets.common.json',encode(new))
    topo=read('plans/topology.json')
    plan=bind(simulation.names(),topo)
    need(P('plans/episodes.jsonl').read_bytes()==b''.join(encode(x)+b'\n' for x in plan),'episodes')
    import torch
    noise={}
    for seed in (42,43):
        sample=torch.randn((1,32,7),device='cpu',generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.float32)
        arr=sample.repeat(4,1,1)
        sha=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest()
        h=hashlib.sha256(str((str(arr.dtype),list(arr.shape))).encode()+arr.numpy().tobytes()).hexdigest()
        noise[str(seed)]=dict(sha256=sha(sample),b4=sha(arr),reference=h)
    need(noise['42']['sha256']!=noise['43']['sha256'],'seeds')
    for k in ('A0','A1'):
        g=read(B/'checks'/k/'structure.json')
        need(all(z['reference']['noise']==[noise['42']['reference']]*2+[0.0] for z in g['examples']),'B noise')
        sig=read(B/'checkpoints'/k/'signature.json')
        for name,obj in dict(config=specs()[k],plan=plan,protocol=read('plans/protocol.json'),code=read('plans/source_code.json'),topology=topo,weights=read('weights/'+k+'.json')).items():
            need(hashobj(obj)==sig[name],(k,name))
    locked_asset('plans/noise.json',encode(noise))
    atomic('D3_supplement/preflight.json',dict(status='PASS',utc=now(),noise=noise,files=f,plan=hashobj(plan),protocol=hashobj(read('plans/protocol.json')),versions=env['versions'],harness=env['harness'],historical_structure_noise='A0,A1 matched by reference hash, no per-episode historical noise field'))
    print('preflight PASS',now())
if __name__=='__main__':main()
