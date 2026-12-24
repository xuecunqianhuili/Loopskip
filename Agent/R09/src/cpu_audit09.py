"""Reconcile immutable preflight evidence. Does not grant permission to train."""
from common import *
import ast,sys,time
from lock09 import check
def main():
    cfg=check()
    files=sorted((OUT/'src').rglob('*.py'))+sorted((OUT/'review').glob('*.py'))
    for p in files:ast.parse(p.read_text())
    signed={str(p.relative_to(OUT)):digest(p) for p in files+[OUT/'env.sh',OUT/'reproduce_commands.sh']}
    proof={}
    for name in ('alignment','windows','future_cpu','cpu_policy','cpu_native','cpu_main','cpu_roundtrip','cpu_interruption',
                 'eval_cpu','eval_cpu_resident','eval_faults','stats_cpu_test','cpu_step0'):
        path=C/f'{name}.json'
        if not path.exists() and name=='cpu_step0':continue
        assert read(path)['status']=='PASS',name
        proof[name]=digest(path)
    for name in ('merge_cpu09','gloo_cpu09'):
        path=OUT/f'review/{name}.json'
        if not path.exists() and name=='gloo_cpu09':continue
        assert read(path)['status']=='PASS'
        proof[name]=digest(path)
    result=read(C/'cpu_algebra.json')
    assert result['isolation']['status']==result['comparison']['status']=='PASS'
    assert result['comparison']['relative_l2']<=1.e-4
    assert read(C/'future_cpu.json')['valid']==264017
    for k,h in read(C/'eval_cpu.json')['code'].items():assert signed[f'src/{k}.py']==h,k
    for k,h in read(C/'stats_cpu_test.json')['code_sha256'].items():assert signed['src/'+k]==h,k
    assert digest(BASE)==cfg['base_sha256'] and digest(STATS)==cfg['stats_sha256']
    for name,h in read(C/'source_audit.json')['r08_sha256'].items():assert digest(Path(name))==h,name
    assert read(C/'future_cpu.json')['signature']==cfg['future_signature']
    assert digest(R08/'src/inference.py')==digest(OUT/'src/native08.py')
    assert len(read(OUT/'plans/sampler.json')['step_sha256'])==6510
    target=C/'cpu_preflight.json'
    data=dict(status='PASS',scope='CPU preparation only',code=signed,signature=canonical(signed),
              evidence=proof,algebra=digest(C/'cpu_algebra.json'),training_signature=cfg['code_signature'])
    if target.exists() and read(target)!=data:target.rename(C/f'cpu_preflight_{time.time_ns()}.json')
    save(target,data)
    print(data['status'],data['scope'],data['signature'],list(proof))
if __name__=='__main__':main()
