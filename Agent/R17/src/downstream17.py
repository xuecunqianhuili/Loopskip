"""A single hand-off from terminal labels to the unique deployed package."""
from pathlib import Path
from evalproto import make,read,canonical,digest,atomic
import json
def main(c):
    s=c.sup
    for unit in ('base','prepare','official','roots','collection','fitplan','model','schedule','downstream','fit','eval','verify'):
        s.release(unit)
    s.update(eta=None,eta_basis='完整性及独立复核',detail='审计母轨迹与后缀')
    s.phase('LABEL_VERIFY','重新计算配对标签、覆盖和终局')
    if not Path('checks/goal_gripper.json').exists():
        c.run('goal_gripper',['src/goal_gripper17.py'],True)
    c.run('gripper_audit',['src/goal_gripper17.py','--audit'])
    c.run('recheck_roots',['src/recheck_roots17.py'])
    c.run('audit_labels',['src/labels17.py']+(['--readonly'] if Path('checks/labels.json').exists() else []))
    label=read('checks/labels.json')
    assert label['status']=='PASS' and label['collection_signature']==read('checks/collection.json')['signature']
    assert label['main']==s.S['anchor_total'] and label['branches']==s.S['branch_total']
    s.progress(labels={k:label[k] for k in ('train','dev','dev123')})
    print('Accepted terminal labels',s.S['labels'])
    s.phase('FIT','独立断点回归，FP64 线性求解与 FP32 四槽选权')
    c.run('fit',['src/fit17.py','fit'],not Path('checks/fit.json').exists())
    f=read('checks/fit.json');assert f['status']=='PASS'
    s.progress(fit={k:f[k] for k in ('lambda','G','split_rate','signature')})
    s.phase('FREEZE','仅替换 Gate 最后 65 个系数，封存唯一部署包')
    c.run('freeze',['src/fit17.py','freeze'])
    model=read('plans/deployment.json')
    assert model['router_sha256']==digest('weights/router.pt')
    assert all(digest(k)==v for k,v in model['source'].items())
    atomic(Path('plans/eval.json'),make())
    start=json.loads(Path('logs/jobs.jsonl').read_text().splitlines()[0])['time']
    spec=dict(task='R17',valid_launch=start,model=model['signature'],deployment=digest('plans/deployment.json'),
              inference=make(),releases={p.name:digest(p) for p in sorted(Path('plans').glob('*.release'))})
    run=Path('plans/run.json');signature=dict(spec=spec,signature=canonical(spec))
    if run.exists() and read(run)!=signature:
        old=read(run)
        assert old['signature']==canonical(old['spec'])
        for k,v in spec.items():
            if k!='releases':assert old['spec'][k]==v
        for n,h in old['spec']['releases'].items():
            if n not in ('verify.release','downstream.release','eval.release'):assert spec['releases'][n]==h
        atomic(Path('review')/('run-'+old['signature']+'.json'),old)
        from common import save
        save(run,signature)
    else:atomic(run,signature)
    s.progress(deployment=model['signature'])
    s.phase('CHECK','独立复算拟合、验签、干净重载与执行器等价')
    hist=c.spawn('history',['src/history17.py'])
    if not Path('checks/audit_fit.json').exists():c.run('audit_fit',['src/audit_fit17.py'],True)
    else:c.run('audit_fit',['src/audit_fit17.py','--readonly'])
    assert read('checks/audit_fit.json')['status']=='PASS'
    if not Path('checks/anchor.json').exists():c.run('deploy',['src/check17.py'],True)
    assert read('checks/anchor.json')['signature']==make()
    c.finish(hist)
    from fleet17 import main as fleet
    fleet(c)
