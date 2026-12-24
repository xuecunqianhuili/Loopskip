"""Fixed LIBERO protocol, independent common and route signatures."""
from protocol09 import *
import protocol09
from common import LOG
from devices import now
from monitor09 import log,resources
from functools import lru_cache
R09=OUT.parent/'R09'
R10=OUT.parent/'R10'
P=OUT/'plans'
MAN=P/'manifest.json'
SEL=P/'selection_42.json'
C3_SHA='97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
OLD='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
TOPO='ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b'
CASES=tuple(f'{m}_{r}{s}' for s,order in [(42,'SCAB'),(43,'BACS')] for m in ('C3','M1') for r in order)
PHYSICAL=(0,1,2,3,4,5,6,3)
def new_topology():
    return [dict(gpu=g,worker=w,uuid=MAP[g]['visible'],egl=MAP[g]['egl'],pci=MAP[g]['pci']) for w,g in enumerate(PHYSICAL)]
CURRENT_TOPO=canonical(new_topology())
def model_path(model):
    assert model in ('C3','M1')
    return R09/'weights/C_ep3_merged.pt' if model=='C3' else STORE/'M1_merged.pt'
def fixed():
    rows={}
    for route in 'SCAB':
        slots=list(range(30)) if route in 'SC' else [0,1,2,*range(15,30)]
        if route=='B':slots=[i for i in slots if i not in (21,23,25)]
        n=5 if route=='S' else 2
        core=[6]*4 if route in 'SC' else [6,6 if route=='A' else 3]
        rows[route]=dict(K=len(core),N=n,d=1/n,core=core,slots=slots)
    return rows
def lock(path,data):
    atomic(path,data)
    atomic(path.with_suffix('.sha256'),f'{digest(path)}  {path.name}\n'.encode(),raw=True)
    for f in [path,path.with_suffix('.sha256')]:f.chmod(0o444)
def locked(path):
    assert path.with_suffix('.sha256').read_text()==f'{digest(path)}  {path.name}\n'
    return read(path)
def historical_protocol():
    pl=read(PLAN)
    assert digest(PLAN)==digest(R09/'plans/waves.json')==digest(R10/'plans/waves.json')
    assert pl['protocol_sha256']==canonical(pl['protocol'])==OLD
    assert pl['topology_sha256']==canonical(pl['protocol']['topology'])==TOPO
    for name,sha in pl['protocol']['code'].items():
        assert digest(R09/f'src/{name}.py')==sha, name
    return pl
def audit():
    old=historical_protocol()
    current=protocol09.plan(IDS)
    assert current['topology_sha256']==TOPO
    src=current['protocol'].pop('code')
    assert current['protocol']=={k:v for k,v in old['protocol'].items() if k!='code'}
    assert set(k for k in src if src[k]!=old['protocol']['code'][k])=={'devices'}
    sha=digest(model_path('C3'))
    info=read(model_path('C3').with_suffix('.json'))
    assert sha==C3_SHA==info['sha256'] and info['step']==6510
    assert f'{sha}  weights/C_ep3_merged.pt' in (R09/'weights.sha256').read_text().splitlines()
    for a in ('merge_C','matrices_C'):
        x=read(R09/f'checks/{a}.json')
        assert x['status']=='PASS' and x['sha256']==sha
    assert len(x['changed'])==24
    assert digest(C/'four_suites.pt')==read(R09/'checks/four_suites.json')['sha256']
    history={}
    for d in (R08,R09,R10):
        files=[*sorted((d/'src').rglob('*.py')),*(d/z for z in ['RETURN.md','reproduce_commands.sh','weights.sha256','env.sh','logs/commands.jsonl','manifest.json','plans/manifest.json','checks/final_validation.json','plans/waves.json','checks/merge_C.json','checks/matrices_C.json','checks/train_C.json'])]
        history[str(d)]={str(j.relative_to(d)):digest(j) for j in files if j.is_file()}
        if d!=R08:
            f=read(d/'checks/final_validation.json')
            assert f['status']=='PASS' and f['protocol_sha256']==OLD and f['topology_sha256']==TOPO
            for file,value in f['provenance'].items():
                if file.startswith('src/') or file in ('env.sh','plans/manifest.json','plans/waves.json','reproduce_commands.sh'):
                    assert digest(d/file)==value,(d,file)
    from policy09 import payload
    p=payload(model_path('C3'))
    assert p['step']==6510 and p['training_state']==dict(update=6510,ema=True)
    assert not any('lora' in k.lower() or 'head' in k.lower() for k in p)
    assert all(p['mot']['mixtures.action.'+k].data_ptr()==v.data_ptr() for k,v in p['student_action'].items())
    import torch
    inp=torch.load(C/'four_suites.pt',weights_only=True)
    assert list(inp['images'].shape)==[4,3,224,448] and list(inp['states'].shape)==[4,8]
    hh={k:subprocess.check_output(['git',f'--git-dir={d}/.git',f'--work-tree={d}','rev-parse','HEAD'],text=True).strip() for k,d in [('libero_harness',HARNESS),('model',UP),('repo',ROOT)]}
    assert hh['libero_harness']==COMMIT
    first=json.loads((R09/'results/C_42/episodes.jsonl').open().readline())
    assert 'episode_ns' not in first
    a=dict(status='PASS',source=str(model_path('C3')),step=6510,ema=True,sha256=sha,keys=list(p),
        physical_aliases=len(p['student_action']),changed_matrices=24,non_targets=x['unchanged'],
        normalization=str(STATS),stats_sha256=digest(STATS),four_suite_inputs=digest(C/'four_suites.pt'),
        versions=hh,history=history,historical_protocol=OLD,topology=TOPO,dependencies=current['protocol']['dependencies'],
        packages={i.name:i.version for i in im.distributions() if i.name},device_map=read(C/'egl.json'),
        time_audit='R09 worker09.simulate starts before bench.reset, includes 30 settling steps and initialization. Rerun both S groups.',
        functions=['R08/src/inference.py:Resident.steps','R09/src/deploy09.py:export,check_weights','R09/src/policy09.py:payload','R10/src/worker09.py:execute,simulate','R10/src/eval10.py','R10/src/verify10.py','loopedwam/models/elastic.py:load_elastic,velocity'])
    save(C/'G0.json',a)
    atomic(OUT/'weights.sha256',f"{sha}  {model_path('C3')}\n".encode(),raw=True)
    print('G0 PASS',sha,len(p['student_action']))
def code():
    files=['env.sh',*['src/'+i+'.py' for i in ('common','devices','protocol09','history09','worker09','fullbench','monitor09','inference','adapter/eval_libero','adapter/harness','adapter/rendering','protocol11','paths11','gates11','eval11','worker11')]]
    return {k:digest(OUT/k) for k in files}
def make_manifest():
    from paths11 import PLANS
    assert PLANS==fixed()
    old=historical_protocol()
    assert read(C/'G0.json')['status']=='PASS'
    common={k:v for k,v in old['protocol'].items() if k not in ('code','K','N','d','action')}
    common['waves']=[dict(w,gpu=PHYSICAL[w['worker']]) for w in common['waves']]
    common['topology']=new_topology()
    common.update(Kv=4,state_dim=8,input_hw=[224,448],sign='sign(1-2*g)',code=code(),
        timing='perf_counter_ns post-settle to termination per slot, synchronous request to reply')
    paths={name:dict(**v,action_blocks=len(v['slots'])*v['N']) for name,v in PLANS.items()}
    return dict(task='R11-LIBERO',C3=str(model_path('C3')),C3_sha256=C3_SHA,origin=OLD,protocol=common,
        protocol_sha256=canonical(common),topology_sha256=CURRENT_TOPO,prior_manifest=read(C/'change_request.json')['old_manifest'],excluded_gpus=[7],paths=paths,path_sha256={r:canonical(v) for r,v in paths.items()},
        noise={str(seed):noise_hash(seed) for seed in [42,43]},waves_source_sha256=digest(PLAN),
        order=['S42','C42','A42','B42','decide_once','conditional_M1_42','selection_42','B43','A43','C43','S43'],
        g3='per model/route/seed 8x4 twice, repeatA split 4+4 and resume, zero differences excluding clocks',
        comparisons=['C-S','A-C','B-A','A-S','B-S'],primary='C3 B-A 42 all',test='two-sided exact McNemar, p=1 when W+L=0',bootstrap=dict(seed=42,n=10000,within_task=50,percentiles=[2.5,97.5]),
        timing=dict(B1='fixed 10 inputs same GPU per seed, alternating SCAB/BACS, synchronized wall + CUDA events',inputs='repeatA 0,62 all and repeatB 248 slots 0,3',warmup=20,rounds=10,each=10,profile='C3 seed42 only',B4='batch and real request separate; goal 3600s per 2000'),
        decision=dict(basic=[1900,450],desired=[1920,455],ms=150,training='only if both C3 A42 B42 miss basic',priority='desired then basic',B_max_losses=[5,2],B_max_time_ratio=.95,M1_S_max_losses=[5,2],lock_before_43=True),
        training=dict(source=C3_SHA,base='frozen C3 teacher and student; 24 physical action core self_attn qkvo',rank=32,alpha=32,dropout=0,init='Kaiming A, zero B',seed=42,data=str(ROOT/'data/libero/lerobot_v30'),tasks=40,demos=1712,windows=277713,updates=2170,epochs=1,global_batch=128,micro_accum=[[16,2],[8,4],[4,8]],virtual_lanes=8,world_size=4,tail=[81,47],dtype='BF16 AMP, TF32 SDPA, fp32 params optimizer EMA, nonreentrant checkpoint, DDP4',paths='odd A even B, shared per observation prefill, separate step and sample noise',loss='R09-C K4 (75% FM,25% self-consistency) + .5 D(Fast,GT) + .5 D(Fast,detach(C3-S)), normalized valid global mean 6D squared + .1 gripper squared',optimizer='fused AdamW',betas=[.9,.999],eps=1e-8,wd=.01,warmup=100,peak=5e-5,cos_end=5e-6,clip=1,ema=.999,gates='zero, backward, 12 vs 6+6 restart, interrupted tmp',save=[500,1000,1500,2000,2170],select='EMA2170 only',goal_s=3600))
def verified():
    m=locked(MAN)
    assert m['protocol_sha256']==canonical(m['protocol']) and m['protocol']['code']==code()
    assert m['topology_sha256']==canonical(m['protocol']['topology'])==CURRENT_TOPO
    assert m['waves_source_sha256']==digest(PLAN)
    assert harness()==m['protocol']['version']['vla_eval'] and os.getenv('CUBLAS_WORKSPACE_CONFIG') is None
    assert os.environ['WAM_EVAL_GRAPHS']=='0' and Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    return m
@lru_cache(None)
def weight_sha(model,size,mtime_ns):
    val=digest(model_path(model))
    assert val==(C3_SHA if model=='C3' else read(C/'merge_M1.json')['sha256'])
    return val
def spec(case,pl):
    assert case in CASES
    model,tag=case.split('_')
    name,seed=tag[0],int(tag[1:])
    p=model_path(model).stat()
    route=pl['paths'][name]
    assert canonical(route)==pl['path_sha256'][name]
    return dict(case=case,model=model,model_sha256=weight_sha(model,p.st_size,p.st_mtime_ns),
        path=name,path_sha256=canonical(route),env_seed=42,noise_seed=seed,noise_sha256=pl['noise'][str(seed)],
        protocol_sha256=pl['protocol_sha256'],topology_sha256=CURRENT_TOPO,K=route['K'],N=route['N'],d=route['d'],
        action_slots=route['slots'],action_blocks=route['action_blocks'])
def eligible():
    snap=resources()
    req=read(C/'capacity.json')['required_free_MiB'] if (C/'capacity.json').exists() else 9250
    allowed=[d['i'] for d in snap['devices'] if d['i']!=7 and d['free_MiB']>=req]
    snap.update(required_free_MiB=req,eligible=allowed)
    log(LOG/'admission.jsonl',snap)
    return allowed
if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    elif sys.argv[1]=='lock':
        lock(MAN,make_manifest())
        print('manifest',digest(MAN))
    else:print(verified()['protocol_sha256'])
