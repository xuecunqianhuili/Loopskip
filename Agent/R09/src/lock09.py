"""Verify sources before a process can consume a training checkpoint."""
import subprocess,platform
from common import *
from monitor09 import ID
from devices import MAP
MAN=OUT/'plans/manifest.json'
def cmd(*args):
    return subprocess.check_output(args,text=True).strip()
def source_paths():
    src=OUT/'src'
    names=('common devices data08 model08 policy09 sampling09 future09 state09 train09 gates09 deploy09 '
           'asset09 native08 inference adapter/eval_libero restart09 lock09').split()
    paths=[src/(n+'.py') for n in names]
    paths+=[OUT/'env.sh',R05/'raw/devices.json',UP/'scripts/precompute_latents.py',UP/'scripts/prepare_data.py']
    paths+=list((UP/'src/loopedwam').rglob('*.py'))
    return sorted(paths)
def audit():
    deps=[R08/f for f in ['RETURN.md','audit_architecture.md','manifest.json','checks/training_config.json',
        'logs/verify.log','reproduce_commands.sh','env.sh','plans/H8_ep30_N5.json','checks/windows.json',
        'checks/cache_hashes.json','checks/inputs.json']]
    deps.extend(sorted((R08/'src').rglob('*.py')))
    for k,v in [('data08','data08'),('model08','model08'),('native08','inference'),('devices','devices')]:
        assert digest(OUT/f'src/{k}.py')==digest(R08/f'src/{v}.py')
    assert 'PASS' in (R08/'logs/verify.log').read_text() and read(R08/'logs/pipeline.json')['stage']=='done'
    commits=dict(repo=cmd('git','-C',str(ROOT),'rev-parse','HEAD'),upstream=cmd('git','-C',str(UP),'rev-parse','HEAD'),
        harness=cmd('git',f'--git-dir={HARNESS}/.git','rev-parse','HEAD'))
    assert commits['harness']==COMMIT
    py="import sys,importlib.metadata as m,json;print(json.dumps(dict(exe=sys.executable,python=sys.version,packages={x.name:x.version for x in m.distributions() if x.name})))"
    env={k:json.loads(cmd(os.environ[k],'-c',py)) for k in ('TRAIN','EASY')}
    save(C/'source_audit.json',dict(commits=commits,r08_sha256={str(f):digest(f) for f in deps},environment=env,
        node=platform.node(),system=platform.platform(),driver=cmd('nvidia-smi','--query-gpu=driver_version','--format=csv,noheader')))
def manifest(ids):
    f=read(C/'future_cpu.json')
    assert f['status']=='PASS' and f['valid']==264017 and f['signature']==canonical(f['signed'])
    assert read(C/'initial.json')['base_sha256']==BASE_SHA
    assert digest(STATS)==OFFICIAL_STATS_SHA
    assert digest(OUT/'plans/init.pt')==read(C/'initial.json')['init_sha256']
    for arm in ['C','F']:
        assert digest(OUT/f'plans/init_{arm}.pt')==digest(OUT/'plans/init.pt')
    assert digest(OUT/'plans/sampler.pt')==read(OUT/'plans/sampler.json')['sha256']
    src={str(f):digest(f) for f in source_paths()}
    idx={k:digest(OUT/k) for k in ['plans/init.pt','plans/sampler.pt','plans/sampler.json','checks/source_audit.json',
        'checks/initial.json','checks/inputs.json','checks/windows.json','checks/four_suites.pt','checks/r08_eval_audit.json']}
    return dict(identity=ID,base=str(BASE),base_sha256=BASE_SHA,stats=str(STATS),stats_sha256=OFFICIAL_STATS_SHA,
        future_signature=f['signature'],locked=idx,train_gpus=ids,train_topology=[MAP[i] for i in ids],
        world=len(ids),accumulation=8//len(ids) if ids else None,hardware=read(C/'egl.json'),
        code_signature=canonical(src),sources=src,seed=42,groups=['C','F'],horizon=8,execution=8,loops=[4,4],depth=[3,6,4,3],
        inference=dict(N=5,d=.2,env_seed=42,action_seeds=[42,43],episodes_per_case=2000,slots=4,waves=500),
        micro=16,batch=128,valid=SIZE,per_epoch=PER_EPOCH,steps=STEPS,epochs=3,autocast='BF16',parameters='FP32',
        tf32=True,sdpa=True,use_gradient_checkpointing=True,checkpoint_scope="action self-attention joint KV and SDPA",checkpoint_reentrant=False,strict_determinism=True,checkpoint_every=500,rank=32,alpha=32,dropout=0,
        lora='student_action.blocks.3..8.self_attn.q/k/v/o',parameters_lora=1572864,parameters_head=526336,
        optimizer='AdamW',betas=[.9,.999],eps=1.e-8,decay=.01,clip_separately=1.,warmup=200,
        peaks=[5.e-5,3.e-4],floor=.1,ema=.999,FM=.75,SC=.25,sc_denominators=[8,5,4,2],
        lambda_rule='0.1*median(norm_main/norm_future), 16 preselected global minibatches',
        gradient_recomposition_limit=1e-4,primary='F-C seed42 exact two-sided McNemar',alpha_test=.05,bootstrap=[10000,42])
def check():
    frozen=read(MAN)
    assert frozen==manifest(frozen['train_gpus']),'training contract drift'
    return frozen
def lock(ids):
    assert len(ids) in (1,2,4,8)
    old=check()
    if old['train_gpus']:assert old['train_gpus']==ids
    else:save(MAN,manifest(ids))
    return check()
def sign():
    assert digest(BASE)==BASE_SHA
    if MAN.exists():
        check()
    else:
        audit()
        save(MAN,manifest([]))
    print(digest(MAN))
if __name__=='__main__':sign()
