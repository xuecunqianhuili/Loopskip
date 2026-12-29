"""Idempotent pre-registration. New scope has a separate immutable signature."""
from evalproto import *
from blockc import RULES
import hashlib,sys,torch
A=D.parent; native=D/'native_e'; old=A/'R08C_150min'
def pin(p,x):
    if '--verify' in sys.argv:assert read(p)==x,p
    else:atomic(p,x)
def protocol():
    assert harness()==P['version'] or P['commit']==COMMIT
    assert COMMIT=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    assert digest(STATS)==OFFICIAL_STATS_SHA=='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
    shared=dict(harness=dict(root=str(HARNESS),version=harness(),commit=COMMIT),python=sys.executable,
        env_seed=42,noise_seed=42,batch=4,video=30,HWC=[224,448,3],stats=str(STATS.resolve()),stats_sha256=OFFICIAL_STATS_SHA,
        N=2,d=0.5,solver='Euler',condition=.5,weights='FP32',amp='BF16',settle=30,limits=MAX_STEPS,samples=0,
        features=['post-residual 26 mean(392) 1536','mean(26-20) 1536','valid text mean 4096','native minmax proprio 8'],
        router=[7176,256,64,30],once='after prefill, before first skippable action slot',routing=RULES,
        slots='fixed 0-2,27-29 + last core round in both steps + last step R2/R3; optional a=3..20,k=3..8, k>=3',
        dispatch='active union, unchanged original K/V, no refill',noise='reset CPU FP32 [1,H,7] repeat by batch',
        statistics=dict(unit='episode',bootstrap='paired within each task, 50 draws, equal tasks, percentile 95%',reps=20000,seed=42,mcnemar='two-sided exact',scope=['all','libero_10']),
        timing=dict(post_seal=True,B=1,n=120,warmup_per_case=20,order='rotating alternating',hardware='shared A800, GPU sync both ends'))
    for n,root,path,expect,H,E in [(False,D,A/'R10F/weights/F5_ep5_merged.pt','4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696',8,8),
                  (True,native,STATS.parent/'policy.pt','1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8',32,10)]:
        assert digest(path)==expect
        z=torch.randn(1,H,7,dtype=torch.float32,generator=torch.Generator(device='cpu').manual_seed(42))
        sha=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest()
        x=dict(shared,H=H,E=E,policy=str(path.resolve()),policy_sha256=expect,noise_sha256=sha(z),B4_noise=sha(z.repeat(4,1,1)))
        if n:
            r=read(old/'plans/protocol.json');noise=read(old/'plans/noise.json')['42']
            assert sha(z)==noise['sha256'] and x['B4_noise']==noise['b4']
            x.update(model='official LIBERO LoopedWAM-E',source=digest(old/'plans/episodes.jsonl'),numerics=r['numeric'],
                reset=r['reset'],renderer=r['simulator'],workspace=':4096:8',groups={'Native-Transfer':2000},
                weights_source='same sealed package and Adaptive price, no fitting, official features only',reference={'D0':[30,30],'D1':[18,18]},
                historical_protocol=digest(old/'plans/protocol.json'),primary='descriptive transfer, no within-base Fixed42')
        else:
            assert sha(z)=='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
            x.update(model='R10F F5 merged EMA step 10850',source=W['protocol_sha256'],sdpa=P['sdpa'],groups={'Adaptive':2000,'Fixed42':2000},
                demo=dict(train_per_task=256,dev_per_task=32,split='trajectory',pairs='~2:1 flip/swap',label='(e0-e1)/train robust scale',loss='Huber',optimizer='AdamW'),
                old='R21 signed pairs relative to A only if input and mask recoverable, else demo weights',
                training=dict(roots_per_task=32,anchors='stable one per third, at most three per root',neighbors='equal mix random and near-boundary, no price veto',intervention='first chunk only, then own pi0',
                    replay='state, input, clocks, controller, budget, noise checked, null branch before collection',
                    loss='root and task weighted MSE against Y1-Y0, residual regularization; frozen encoder; hold out by root, fallback if all ties'),
                development=dict(price_roots_per_task=4,confirm_roots_per_task=4,order='price on held-out requests, at most one update on calibration rolls, no update on confirmation',
                    selection='mean<=42.10 then most successes then lower request mean then lower physical cost then final; both over choose closest'),
                primary='Adaptive minus same-package Fixed42; near budget iff abs(request_mean-42)<=0.10')
        out=dict(spec=x,signature=canonical(x));pin(root/'plans/protocol.json',out);print(root,out['signature'],flush=True)
if __name__=='__main__': protocol()
