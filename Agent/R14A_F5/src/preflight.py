"""Rebuild the R10F protocol. Inspect EGL at worker admission and draw only seed 42."""
import inspect
from protocolf import *
import protocol09 as proto
base=OUT
target=Path(os.environ['R14ROOT'])
assert target==Path.cwd() and base.name=='R10F'
def verify():
    source=inspect.getsource(proto.plan)
    assert '!=noise_hash(43)' in source
    source=source.replace('!=noise_hash(43)','').replace('    for g in gpus:\n        check_proc(g)\n        assert egl_id(g)==MAP[g]["visible"]\n','')
    ns=vars(proto).copy()
    exec(source,ns)
    rebuilt=ns['plan'](list(IDS))
    old=read(PLAN)
    if rebuilt!=old:
        for k,v in rebuilt['protocol'].items():
            if old['protocol'][k]!=v: print('drift',k,old['protocol'][k],v)
        raise ValueError('R10F protocol drift')
    assert sidecar(old)==read(EVAL_PLAN)
    f=spec('F5_42',old)
    assert f==read(RESULTS/'F5_42/spec.json')
    assert f['model_sha256']=='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
    atomic(target/'plans/waves.json',old)
    atomic(target/'checks/protocol.json',dict(status='PASS',spec=f,eval_sha256=digest(EVAL_PLAN),
        waves_sha256=digest(PLAN),stats_sha256=digest(STATS),inference=digest(base/'src/inference.py'),
        worker=digest(base/'src/workerf.py'),review=digest(base/'src/verifyf.py'),sdpa=old['protocol']['sdpa'],
        source=digest(__file__)))
    print(now(),f)
if __name__=='__main__':verify()
