"""Committed training evidence and read-only audits. Only 'repair' can revise local crash tails."""
from state19 import *
def verify():
    verify_source()
    x=origin()
    assert x['step']==SWITCH
    n=done()
    if n>SWITCH:load_pointer(read(CK/'latest.json'))
    for idx,number in enumerate(MILESTONES,1):
        if number>n:continue
        p=read(CK/f'epoch_{idx}.json')
        saved=load_pointer(p)
        assert saved['step']==number and sha(CK/p['ema'])==p['ema_sha256']
        assert hashstate(checked(CK/p['ema'],True)['ema'])==hashstate(saved['ema'])
    return n
def final():
    from export19 import endpoint,out,stats
    assert verify()==END
    ema=endpoint()
    m=read(C/'merge.json')
    assert sha(out)==m['sha256'] and sha(stats)==SW['stats']==m['stats_sha256']
    assert m['step']==END and m['K']==4 and m['N']==2 and m['status']=='PASS'
    assert e.policy.verify_merge(BENCH,ema['ema'],out)['sha256']==m['sha256']
    n=SWITCH;nf=CFG['prefix']['future'];dt=wait=0.
    milestones=[]
    with (D/'logs/updates.jsonl').open() as fh:
        for line in fh:
            row=json.loads(line);n+=1
            assert row['step']==row['global_step']==n and row['positions']==n*128 and row['lr']==rates(n)
            data=pk.windows()[(n-1)*GB:n*GB]
            assert row['sample_key']==hashlib.sha256(data.tobytes()).hexdigest()
            assert row['n']==128 and row['n_future']==int(data['future'].sum())
            nf+=row['n_future'];dt+=row['step_s'];wait+=row['wait_and_encode_s']
            if n in MILESTONES:
                cov=CFG['coverage'][str(n)]
                assert cov['future']==nf and cov['cursor']==cursor(n)
                milestones.append(dict(coverage=cov,update=row,probe=read(C/f'probe_{n:06}.json')))
    assert n==END and len(milestones)==3
    write(C/'accept_train.json',dict(status='PASS',time=stamp(),weight=m,steps=n,milestones=milestones,
       samples_per_compute_second=(END-SWITCH)*GB/dt,wait_fraction=wait/dt,log_sha256=sha(D/'logs/updates.jsonl')))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='repair':
        with locked(R/'formal.lock',False):
            verify_source();n=repair()
            write(R/'repaired.json',dict(time=stamp(),step=n))
    elif mode=='verify':print(verify())
    elif mode=='final':final()
    else:raise ValueError(mode)
