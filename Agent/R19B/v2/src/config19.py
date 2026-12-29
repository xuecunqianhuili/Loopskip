"""Cross-check the sealed implementation and materialize the effective v2 configuration."""
from state19 import *
from engine13 import policy as net
import frames13
assert (net.RANK,net.ALPHA,net.H,CFG['Kv'],CFG['Ka'])==(32,32,32,4,4)
assert CFG['H']==32 and CFG['E']==net.SPECS[BENCH][2] and CFG['V']==net.SPECS[BENCH][3]
assert LR==SW['lr'] and read(C/'contract.json')==contract()
j=read(C/'assets.json')
for name,record in j['items'].items():
    assert sha(record['path'])==record['sha256'],name
v=read(C/'plan_verified.json');assert sha(P/'lr.npy')==v['lr_sha256']
w=np.load(P/'anchors.npy',mmap_mode='r').reshape(-1)
m=CFG['windows']
for start in range(0,3*m,m):
    assert np.all(np.bincount(w[start:start+m],minlength=m)==1)
assert np.unique(w[3*m:]).size==len(w)-3*m
assert np.all(np.diff(cursors(),axis=0).sum(1)==128)
for n in [SWITCH+1,SWITCH+100,*MILESTONES]:
    assert CFG['coverage'][str(n)]['cursor']==cursor(n)
d=read(C/'update_010851.json')
gate=read(C/f"gate-{d['job']}.json")
assert gate['status']=='PASS' and gate['vae']['identical'] and gate['origin']==SWITCH and gate['formal_updates']==0
assert gate['next_cursor']==cursor(SWITCH+1) and gate['update']['delta_l2']==d['delta_l2'] and d['lr']==rates(SWITCH+1)
x=load_pointer(read(C/f'readback_{SWITCH+1:06}.json'))
assert hashstate({k:x[k] for k in ('lora','head','ema','optimizers','schedulers','step','amp')})==gate['after']
assert hashstate(x['head'])!=SW['head'] and hashstate(x['lora'])!=SW['LoRA'] and hashstate(x['ema'])!=SW['EMA']
require(all(nf>0 for nf in np.load(P/'windows.npy',mmap_mode='r')['future'].sum(1)),'empty label batch')
cfg=dict(domain=BENCH,offline_only=True,base=j['items']['policy'],stats=j['items']['stats'],r13_contract=SW['contract'],
    resume=SW['origin'],resume_sha256=SW['latest']['sha256'],effective_first=SWITCH+1,batch=GB,initial_world=2,
    micro=SW['contract']['micro'],recompute=SW['contract']['recompute'],precision=x['amp'],rank=net.RANK,alpha=net.ALPHA,
    trainable_matrices=net.TARGETS,shared_order=net.PHYSICAL,H=32,E=CFG['E'],Kv=4,Ka=4,action_size=net.SPECS[BENCH][1],
    future=dict(offset=CFG['E'],tau=1,step_size=0.2,token_stop=27,mean_tokens=CFG['E'],independent_noise=True,masked=True,
        normalization=SW['scale'],lambda_fixed=SW['lambda_value'],reduction='sum / valid future labels',regions=frames13.REGIONS,
        head=['LayerNorm','Linear(512)','SiLU','Linear(V*16*4*4)'],single_frame=True,views=CFG['V']),
    action=dict(main='0.5 * FM + local + 0.5 * endpoint',masked=True,n_sc=32,sc_denoms=net.DENOMS,
        reduction='sum / 128',timesteps=32),optimizer='AdamW',clip_per_group=1.,ema_lerp=0.001,lr=LR,lr_curve=v,
    sampler=dict(seed=42,method=CFG['sampling'],revision=CFG['revision'],M=m,S0=SWITCH*GB,END=END,windows_sha256=CFG['sha256']['windows.npy'],
        complete_permutations_verified=3,nonempty_labels_all_steps=True,excess_final=END*GB-3*m),
    permanent=MILESTONES,regular_interval=500,regular_keep=2,endpoint='3 epoch LoRA EMA',probe=PROBE,
    contract=contract(),first_batch=dict(gate=gate['status'],frozen_hash=gate['frozen'],state_hash=gate['after'],cursor=gate['next_cursor']))
write(D/'config.json',cfg,True)
print(stamp(),'PASS',BENCH,END)
