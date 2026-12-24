"""Check only the signed existing G4 waves and cross-card transfer receipts, using CPU."""
from common import OUT,read,save,digest,canonical
import verifyf as v

def check():
    static,schedule,ev=v.check_static(OUT)
    plan=v.dynamic_plan(OUT)
    pl=read(OUT/'plans/waves.json')['protocol']
    cache=dict(executable=pl['version']['executable'],adapter_sha256=ev['adapter_sha256'],dynamic=plan)
    prior={}
    for key,sha in plan['prior_files'].items():
        f=OUT/key
        c,stage=f.parent.parent.name,f.parent.name
        data=read(f)
        rows=data['rows']
        w=rows[0]['wave']
        assert data['sha256']==canonical(rows) and digest(f)==sha
        spec=read(OUT/f'results/{c}/spec.json')
        assert data['execution']['signature']==spec
        assert 'physical' not in data['execution']
        v.layout(data)
        log=v.check_worker(OUT,c,stage,data['execution'],w,cache)
        v.check_dispatch(OUT/log,rows,data['execution']['worker_pid'],False,cache)
        for row in rows:
            v.check_fields(row,**spec,**schedule[v.ident(row)])
            v.check_timing(row,False)
        prior[key]=sha
    passed={}
    for g in range(8):
        if (OUT/f'checks/transfer_gpu{g}.json').exists():
            sha,when=v.check_transfer(OUT,g,cache)
            passed[g]=dict(sha256=sha,time=when.isoformat(),rows=8)
    repeats={}
    for case in v.CASES:
        restart=OUT/f'checks/restart_{case}.json'
        if not restart.exists():
            continue
        spec=read(OUT/f'results/{case}/spec.json')
        verified=v.check_repeat(OUT,case,schedule,spec,pl['repeat'],cache)
        repeats[case]=dict(n_pairs=len(verified),restart=digest(restart))
    result=dict(status='PASS',scope='signed prior waves, certified transfers and sealed G4 repeats only',
                repeats=repeats,**static,prior_files=prior,
                dynamic_sha256=plan['dynamic_sha256'],transfers=passed,verifier=digest(v.__file__),source=digest(__file__))
    save(OUT/'checks/stats_dynamicf.json',result)
    print('original wave count',len(prior),'verified devices',sorted(passed),'completed repeats',sorted(repeats))

if __name__=='__main__':
    check()
