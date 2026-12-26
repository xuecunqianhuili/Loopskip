"""R18C CPU identity and stack gate. No fitting, GPU or simulator calls."""
import sys,os,hashlib,importlib.metadata as im,subprocess as sp
from pathlib import Path
from evalproto import D,read,canonical,digest,atomic,PATHS,LOGICAL,COMMIT,STATS,OUT,P,HARNESS,BASE14
BASE=D.parent/'R17'
A=D.parent/'R18A'
WEIGHT='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
def audit(ro=False):
    assert Path.cwd()==D and os.environ['CUDA_VISIBLE_DEVICES']==''
    def commit(path,obj,raw=False):
        p=Path(path)
        if ro:assert (p.read_bytes() if raw else read(p))==obj,p
        else:atomic(p,obj,raw)
    previous=D.parent/'R18B'
    att={k:h for h,k in (x.split(maxsplit=1) for x in (previous/'DONE').read_text().splitlines())}
    for f in ['src/dynamic18.py','plans/b1.json','plans/deployment.json','checks/model_step0.json','checks/acceptance.json','src/eval18.py','src/fleet18.py']:
        assert digest(previous/f)==att[f]
    assert read(previous/'checks/acceptance.json')['status']=='PASS'
    assert read(previous/'plans/deployment.json')['override']['accepted_id']==1
    old={path:sha for sha,path in [x.split(maxsplit=1) for x in (BASE/'DONE').read_text().splitlines()]}
    lock=read(A/'DONE');va=read(A/'checks/verify.json')
    assert lock['verified']==digest(A/'checks/verify.json') and va['status']=='PASS'
    for k in ['checks/sources.json','plans/analysis.json']:
        assert digest(A/k)==va['sha256'][k]
    ar=read(A/'plans/analysis.json');assert ar['signature']==canonical(ar['spec'])==lock['signature']
    cat=read(A/'checks/sources.json');assert cat['matched']==2000 and not cat['unmatched']
    for k,h in cat['files'].items():assert digest(A/k)==h,k
    picked=['plans/run.json','plans/eval.json','plans/deployment.json','checks/acceptance.json','checks/assets.json','checks/waves_audit.json','plans/waves.json','weights/router.pt','weights/router.json','env.sh','src/check17.py','src/dynamic17.py','src/eval17.py','src/model_step0.py','src/fleet17.py','src/audit_waves17.py','src/latency17.py','src/evalproto.py','src/pipeline.py','src/supervisor.py','RETURN.md']
    for k in picked:assert digest(BASE/k)==old[k],k
    pack=read(BASE/'plans/deployment.json');run=read(BASE/'plans/run.json');sig=read(BASE/'plans/eval.json');receipt=read(BASE/'checks/acceptance.json')
    assert canonical(run['spec'])==run['signature']==receipt['signature']==cat['run_sha256'] and receipt['status']=='PASS'
    assert pack['signature']==run['spec']['model']==cat['deployment']==receipt['deployment']
    assert run['spec']['inference']==sig==cat['specs']['R'] and not sig['smoke']
    assert DEPLOY==old['plans/deployment.json']==run['spec']['deployment']==cat['files']['../R17/plans/deployment.json']
    assert WEIGHT==old['weights/router.pt']==pack['router_sha256']==sig['router_sha256']==receipt['router']
    assert pack['paths']==list(map(list,PATHS)) and pack['threshold']==0 and PATHS.index((1,2,3))==1
    for name in ('weights/router.pt','weights/router.json','plans/waves.json'):
        commit(name,(BASE/name).read_bytes(),True)
    commit('checks/protocol.json',(BASE14/'checks/protocol.json').read_bytes(),True)
    print('R17 package, deployment and R18A chain verified',WEIGHT,DEPLOY)
    f5=read(OUT/'weights/F5_ep5_merged.json');p=pack['protocol']
    assert Path(f5['path'])==OUT/'weights/F5_ep5_merged.pt' and f5['step']==10850
    assert digest(f5['path'])==f5['sha256']==sig['model_sha256']==p['model_sha256']
    assert digest(STATS)==sig['stats_sha256']==p['stats_sha256']==P['stats']
    assert p['protocol_sha256']==sig['protocol_sha256']==canonical(P)
    assert p['slots_sha256']==sig['slots_sha256']==canonical(LOGICAL)
    assert P['mujoco_offsamples']==0 and P['settling']==30 and P['visual']==30
    assert P['commit']==p['harness_commit']==COMMIT=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    def git(*args):return sp.check_output(['git','--no-optional-locks',f'--git-dir={HARNESS}/.git',f'--work-tree={HARNESS}',*args],text=True).strip()
    assert git('rev-parse','HEAD')==COMMIT and not git('status','--porcelain')
    for f,h in P['code'].items():assert digest(OUT/'src'/f'{f}.py')==h,f
    for top,h in P['dependencies'].items():
        assert canonical({str(x.relative_to(top)):digest(x) for x in sorted(Path(top).rglob('*.py'))})==h,top
    ver=P['version'];assert sys.executable==ver['executable'] and sys.version==ver['python']
    for k in ('torch','torchvision','numpy','mujoco','robosuite'):
        assert im.version(k)==ver[k],(k,im.version(k),ver[k])
    import vla_eval
    assert vla_eval.__version__==ver['vla_eval'] and Path(vla_eval.__file__).resolve().is_relative_to(HARNESS/'src')
    print('F5, native Min-Max, harness commit, stack and slots verified')
    import torch,model16
    stack=read(BASE/'checks/assets.json')['stack']
    assert torch.backends.cudnn.version()==stack['cudnn']==91900 and str(torch.__version__)==stack['torch']==ver['torch']
    assert torch.version.cuda==stack['cuda'] and not torch.backends.cuda.matmul.allow_tf32
    assert stack['driver']==Path('/proc/driver/nvidia/version').read_text() and P['sdpa']==stack['sdpa']
    noise=torch.randn(1,8,7,generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32).numpy()
    assert hashlib.sha256(noise.tobytes()).hexdigest()==p['noise_sha256']==sig['noise_sha256']
    def tensors(base):
        r=model16.load_router(base/'weights/router.pt','cpu')
        assert not any(a.requires_grad for a in r.parameters())
        return {k:hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k,v in r.state_dict().items()}
    assert tensors(BASE)==tensors(D)==pack['tensor_sha256']
    commit('checks/assets.json',dict(status='PASS',R17={k:old[k] for k in picked},R18A=lock,model=f5,stats=str(STATS),stats_sha256=digest(STATS),tensor_sha256=tensors(D),router=WEIGHT,deployment=DEPLOY,stack=stack,versions=ver,harness=COMMIT,noise=sig['noise_sha256'],logical=LOGICAL))
    print('CPU audit PASS, all 16 Router tensors byte identical')
if __name__=='__main__':audit('--verify' in sys.argv)
