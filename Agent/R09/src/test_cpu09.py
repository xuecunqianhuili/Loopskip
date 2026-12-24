"""Extra validation with real FP32 CPU data. No calibration or formal gate is issued."""
from gates09 import *
from sampling09 import Sampler
from state09 import publish,verified
def main():
    dev=torch.device('cpu')
    s=Sampler(dev)
    net=Experiment()
    for step in [1,2170,4340,6510]:
        counts=s.counts(step)
        bb=[s.batch(step,i) for i in range(8)]
        assert counts==(sum(int(y['valid'].sum()) for y in bb),sum(int(y['future_mask'].sum()) for y in bb))
        print(step,counts)
    x=read(C/'cpu_main.json') if '--reuse-reference' in sys.argv else reference(net,s,dev)
    print('reference',x)
    save(C/'cpu_main.json',x)
    b=s.batch(1,0)
    b={k:v[:(1 if k=='choice' else 4)] for k,v in b.items()}
    # Reuse a single detached prefill for a small numerical identity test.
    with torch.no_grad(): cond=net.policy.prefill(b)
    net.policy.prefill=lambda b:cond
    s.batch=lambda *args:b
    s.counts=lambda t:(4,int(b['future_mask'].sum()))
    a=isolation(net,s,dev)
    print('isolation',a['arms']['reference'])
    # One lane, local B4. The check at lambda=1 is algebraic and has no role in calibration.
    import gates09
    gates09.range=lambda *args:range(1) if args==(0,8,1) else range(*args)
    r=equivalence(net,s,0,1,1.)
    print('relative error',r['relative_l2'])
    save(C/'cpu_algebra.json',dict(scope='CPU B4 FP32 numerical identity only',isolation=a,comparison=r))
    opt=Optim(net)
    grad_step(net,s,1,0,1,'F',1.)
    opt.update(1,1.,True)
    path=C/'cpu_roundtrip'/f'state_{time.time_ns()}.pt'
    state=opt.dump()
    publish(path,state)
    other=Optim(net);other.restore(verified(path))
    assert hashstate(other.dump())==hashstate(state)
    save(C/'cpu_roundtrip.json',dict(status='PASS',sha256=digest(path)))
if __name__=='__main__':main()
