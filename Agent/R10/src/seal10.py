from common import *
from devices import MAP
R9=ROOT/'Agent/R09'
M=OUT/'plans/manifest.json'
def config():
    paths=['common','devices','data08','model08','sampling09','policy09','state09','future09','asset09','gates09','core10','stream10','isolate10','train10','probe10','seal10','launch10','restart10','deploy10']
    src={str(p.relative_to(OUT)):digest(p) for p in [OUT/f'src/{k}.py' for k in paths]+[OUT/'env.sh']}
    gates={i:read(C/f'G{i}.json') for i in range(3)}
    assert all(g['status']=='PASS' for g in gates.values())
    assert gates[1]['same_R09_hashes'] and gates[1]['online_distinct']
    g0=gates[0];micro=gates[2]['micro']
    assert g0['actual_lr']==g0['scheduler_preset']['lr']==g0['next_lr'] and g0['step_plan']==digest(OUT/'plans/stream.json')
    assert gates[2]['actual_future_lora']==0 and all(r['old']==r['pure'] for r in gates[2]['records'])
    assert digest(STATS)==OFFICIAL_STATS_SHA and digest(R9/'checkpoints/C/step_06510.pt')==g0['checkpoint_sha256']
    prior=read(R9/'plans/manifest.json')
    assert all(digest(p)==h for p,h in prior['sources'].items())
    return dict(identity=read(OUT/'plans/identity.json'),sources=src,code=canonical(src),origin=str(R9/'checkpoints/C/step_06510.pt'),
        base=str(BASE),base_sha256=BASE_SHA,stats=OFFICIAL_STATS_SHA,normalization='min/max',schedule='constant terminal LR',
        previous_applied=g0['actual_lr'],next_lr=g0['next_lr'],source_step=6510,end_step=13020,steps_per_epoch=2170,
        first_update=6511,epochs=[4,5,6],global_batch=128,world=8,micro=micro,accumulation=16//micro,devices=[MAP[i] for i in range(8)],
        trainable='48 restored A/B only',head=False,rank=32,alpha=32,dropout=0,ema=.999,clip=1.,optimizer='AdamW fused FP32',
        use_gradient_checkpointing=True,checkpoint_scope='mixed action attention and KV concatenation',BF16=True,TF32=True,SDPA=True,
        H=8,E=8,Kv=4,Ka=4,N=5,d=.2,seed=42,noise=[42,43],env_seed=42,FM=.75,SC=.25,
        primary='C6-C3 noise 42 two-sided exact McNemar',alpha_test=.05,bootstrap=[10000,42],
        sha256={k:digest(OUT/k) for k in ['plans/stream.json','plans/stream.pt','plans/waves.json','checks/inputs.json','checks/environment.json','checks/future_sources.json','checks/windows.json','checks/G0.json','checks/G1.json','checks/G2.json']})
def seal():
    data=config()
    if M.exists():assert data==read(M),'manifest mismatch'
    else:save(M,data)
    return data
def check():
    assert M.exists()
    return seal()
if __name__=='__main__':print(seal()['code'])
