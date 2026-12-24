"""Bind immutable input claims and the verified training implementation to each checkpoint."""
from common import *
from devices import MAP
R9=ROOT/'Agent/R09'
P=OUT/'plans';M=P/'manifest.json'
def config(micro):
    assert micro in (4,8,16)
    files='common devices data08 model08 sampling09 policy09 state09 future09 asset09 gates09 coref streamf gatesf trainf probef sealf launch10 restartf capacityf deployf'.split()
    code={str(p.relative_to(OUT)):digest(p) for p in [OUT/f'src/{k}.py' for k in files]+[OUT/'env.sh']}
    evidence=['environment','inputs','future_sources','future_cpu','future_reencode','windows','sample_audit','probe_reference_F3','G0_assets','G0','G1','G2','merge_F3','calibration']
    if micro!=16:evidence.append('accum_'+str(micro))
    bound={f'checks/{k}.json':digest(C/f'{k}.json') for k in evidence}
    bound['plans/locked.sha256']=digest(P/'locked.sha256')
    for line in (P/'locked.sha256').read_text().splitlines():
        h,k=line.split()
        assert digest(OUT/k)==h
        bound[k]=h
    assert all(read(C/f'{k}.json')['status']=='PASS' for k in ('G0','G1','G2','merge_F3','sample_audit','future_sources','future_reencode'))
    assert read(C/'G1.json')['exact'] and read(C/'G2.json')['relative_recomposition']<=1e-4
    a=read(C/'G0_assets.json')
    assert a['next_lr']==a['first_6511']==a['last_applied']
    assert a['lam']==read(C/'calibration.json')['lambda']
    assert digest(STATS)==OFFICIAL_STATS_SHA and digest(R9/'checkpoints/F/step_06510.pt')==a['F3']==read(P/'identity.json')['F3']
    assert read(C/'sample_audit.json')['main_r10']==digest(OUT.parent/'R10/logs/train.csv')
    prior=read(R9/'plans/manifest.json')
    assert all(digest(p)==h for p,h in prior['sources'].items())
    assert all(digest(R9/p)==h for p,h in prior['locked'].items())
    return dict(identity=read(P/'identity.json'),sources=code,code=canonical(code),origin=str(R9/'checkpoints/F/step_06510.pt'),
        base=str(BASE),base_sha256=BASE_SHA,stats=OFFICIAL_STATS_SHA,stats_sha256=OFFICIAL_STATS_SHA,normalization='Min-Max',schedule='constant terminal LR',
        previous_applied=a['last_applied'],next_lr=a['next_lr'],source_step=6510,end_step=10850,steps_per_epoch=2170,updates=4340,lam=a['lam'],
        first_update=6511,epochs=[4,5],global_batch=128,world=8,micro=micro,accumulation=16//micro,devices=[MAP[i] for i in range(8)],
        trainable=a['trainable'],head=True,rank=32,alpha=32,dropout=0,ema=.999,clip=1.,optimizer='AdamW fused FP32',
        use_gradient_checkpointing=True,checkpoint_scope='mixed action attention and KV concatenation',BF16=True,TF32=True,SDPA=True,
        H=8,E=8,Kv=4,Ka=4,N=5,d=.2,seed=42,noise=[42,43],env_seed=42,FM=.75,SC=.25,design=read(P/'design.json'),
        primary='F5-F3 noise 42 two-sided exact McNemar',alpha_test=.05,bootstrap=[10000,42],sha256={**bound,**code})
def seal(micro):
    data=config(micro)
    if M.exists():assert data==read(M),'manifest mismatch'
    else:save(M,data)
    return data
def check():
    return seal(read(M)['micro'])
if __name__=='__main__':print(check()['code'])
