"""Freeze the hardware inventory, effective process configuration and imported sources."""
from common24 import *
import subprocess,platform,importlib.metadata as md
from base19 import GR
from pathlib import Path
def rev(repo):
    return subprocess.check_output(['git','--git-dir',str(repo/'.git'),'rev-parse','HEAD'],text=True).strip()
def main():
    p=read('plans/protocol.json')
    w=read(FRESH/'signatures/weights.json')
    repo=D.parents[1]
    model=repo/'third_git/LoopedWAM'
    src=Path(p['harness']['source'])
    check(rev(src)==p['harness']['commit'] and rev(model)==w['code_revision'],'code revision')
    deps={k:v for k,v in w['code'].items() if 'LoopedWAM/src/loopedwam/' in k}
    for f,h in deps.items():check(sha(f)==h,('LoopedWAM drift',f))
    for prefix,names in [(FRESH/'src','base19 paths19 service19 request19 engine19 simfast19 graphtext19 textserver19 episodes19'),
              (A/'src','policy13 gr1_sim worker'),(OLD/'src','sim20 simroots20 simfinger20 simbridge20 common20'),
              (D.parent/'R22/src','control22 capacity22 leases22 render22 sim22 bridge22 text22 fleet22 model22'),
              (GR.parents[1]/'shared/accel/harness','native_harness'),(GR/'eval','backend_lock precision sim_entry')]:
        deps.update(fingerprint([prefix/(name+'.py') for name in names.split()]))
    deps.update(fingerprint([OLD/'checks/engineering_ref.json',D.parent/'R22/checks/model-collect.json',FRESH/'control/RELEASE.json',FRESH/'robocasa_gr1/protocol.json',FRESH/'signatures/weights.json']))
    versions={}
    for package in ['numpy','torch','psutil','scipy','transformers','safetensors','tokenizers']:
        try:versions[package]=md.version(package)
        except md.PackageNotFoundError:versions[package]=None
    config=dict(signature=ident(),run=RUNID,repo=rev(repo),weights_revision=w['revision'],LoopedWAM=rev(model),harness=rev(src),loaded=E,
        inventory=DEV,python=sys.version,host=platform.node(),abi=versions,
        setup={k:os.environ[k] for k in 'PYTHONPATH REPO A OFF PY HOME TMPDIR XDG_CACHE_HOME PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS'.split()},
        imported=deps,env=sha('env.sh'),admission=fingerprint(sorted(Path('checks/admissions').glob('*.json'))))
    put('checks/runtime.json',config,True)
    print('verified',len(deps),config['LoopedWAM'],config['harness'])
if __name__=='__main__':main()
