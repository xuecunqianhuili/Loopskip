"""R19B v2 offline integrity checks. The switch check uses pristine R13B readers."""
import os
import sys

if not __debug__:
    raise RuntimeError("audits require Python assertions")


def switch():
    # Do this before importing state19. data19 redirects the global packet reader to the long plan.
    import engine13 as h
    import frames13 as frames
    import gates13
    import text13

    bench = h.BENCH
    assert bench in h.DOMAINS
    root = h.Path(__file__).resolve().parents[1]
    src = h.D
    dest = root / bench / 'checks'
    assert src == root.parents[1] / 'R13B' / bench
    model = src / 'weights/F10850_merged.pt'
    latest = h.read(h.CK / 'latest.json')
    assert latest['step'] == 10850 and latest['file'] == 'update_10850.pt'
    snap = h.checked(h.CK / latest['file'], True)
    ema = h.checked(h.CK / 'ema_10850.pt', True)
    assert snap['step'] == ema['step'] == 10850 and snap['cursor'] == 10850 * 128
    assert h.hashstate(snap) == latest['state']
    assert h.sha(h.CK / latest['file']) == latest['sha256'] == ema['sha256']
    assert h.hashstate(snap['ema']) == h.hashstate(ema['ema'])
    assert ema['signature'] == h.sig(snap['contract'])
    assert snap['contract']['contract'] == h.signature()
    assert h.subprocess.check_output(['git','-C',h.OFF,'rev-parse','HEAD'],text=True).strip() == h.signature()['official']
    assert not h.subprocess.check_output(['git','-C',h.OFF,'--no-optional-locks','status','--porcelain','--','src'])
    checks = {k: h.read(h.C / (k+'.json')) for k in ('merge', 'comparison', 'matrices')}
    hashes = {k: h.sha(h.C / (k+'.json')) for k in checks}
    m, c, a = [checks[k] for k in ('merge', 'comparison', 'matrices')]
    assert all(v['status']=='PASS' and v['bench']==bench and v['sha256']==m['sha256'] for v in checks.values())
    assert m['step']==10850 and m['checkpoint']==latest['sha256']
    assert m['K']==4 and m['N']==2 and m['pid']!=c['pid'] and c['dtype']=='BF16 autocast'
    assert m['comparison']==hashes['comparison'] and m['matrices']==hashes['matrices']
    assert m['stats_sha256']==a['stats_sha256']==h.sha(src/'weights/dataset_stats.json')
    # Independent physical-matrix reconstruction against the original E plus the online checkpoint EMA.
    assert h.policy.verify_merge(bench,snap['ema'],model)==a
    # Reconstruct the same four observations and CPU noise as R13B export13.py.
    assert frames.saved(0).with_suffix('.ok').is_file()
    ids = frames.promptmap()[frames.packet_positions(0)]
    assert all(text13.textfile(int(i)//128).with_suffix('.ok').is_file() for i in text13.offsets()[ids])
    packet = frames.materialize(None,h.torch.device('cpu'),0,frames.prepare_cpu(0),pin=False)
    subset = gates13.sample_sub(packet)
    inputs = {k:subset[k] for k in ('context','context_mask','proprio','first_frame_latents')}
    assert h.hashstate(inputs)==c['input_sha']
    n = len(inputs['context'])
    assert n==4
    noise = h.torch.randn((1,32,h.DIM),dtype=h.torch.float32,generator=h.torch.Generator().manual_seed(42))
    noise_sha = h.tensor_hash(noise.expand(n,-1,-1).contiguous())
    canonical = c['deployment']['2']['merged']
    assert noise_sha == canonical['noise'] == c['deployment']['2']['unmerged']['noise']
    assert canonical==m['traces']['2']
    native = ['qpos'] if h.TWIN else ['action.'+k for k,_ in h.policy.GR1_GROUPS]
    assert set(canonical)=={'noise','velocity_0','velocity_1','action_0','action_1','physical',*native}
    evidence = dict(status='PASS',bench=bench,step=10850,checkpoint=latest['sha256'],
        EMA=h.hashstate(snap['ema']),path=str(model),sha256=m['sha256'],stats_sha256=m['stats_sha256'],
        policy=a['source_sha256'],matrices=len(a['changed']),official=h.signature()['official'],
        method='Reconstructed inputs, noise and FP32 merge on CPU. Reused signed R13B BF16 action and native readback traces.',
        source_checks=str(h.C),source_sha256=hashes,script_sha256=h.sha(h.S/'export13.py'),
        input_sha=c['input_sha'],noise_sha=noise_sha,batch_zero_based=0,samples=n,seed=42,
        N=2,K=4,H=32,E=h.E,dtype=c['dtype'],historical_uuid=c['uuid'],
        reference_pid=c['pid'],readback_pid=m['pid'],traces=canonical,
        threshold=0,max_abs_error=0,criterion='Equal SHA-256 of every finite merged and independently loaded trace tensor')
    h.write(dest/'switch_action.json',evidence,True)
    print(bench,'switch PASS',evidence['sha256'],canonical['physical'],flush=True)


if __name__=='__main__' and sys.argv[1:]==['switch']:
    os.environ['CUDA_VISIBLE_DEVICES']=''
    switch()
    raise SystemExit(0)


from state19 import *


def check_switch():
    a=read(C/'switch_action.json')
    assert a['status']=='PASS' and a['bench']==BENCH and a['step']==SWITCH
    assert a['EMA']==SW['EMA'] and a['sha256']==SW['F10850']
    assert a['checkpoint']==SW['latest']['sha256'] and a['policy']==SW['policy']
    assert a['stats_sha256']==SW['stats'] and a['matrices']==24
    assert a['N']==2 and a['K']==4 and a['max_abs_error']==0
    for name,h in a['source_sha256'].items():
        assert sha(SOURCE/'checks'/(name+'.json'))==h


def verify():
    from export19 import milestones,verify_snapshot
    verify_source()
    check_switch()
    assert origin()['step']==SWITCH
    n=done()
    if n>SWITCH:
        verify_snapshot(read(CK/'latest.json'),n)
    milestones(n)
    return n


def final():
    from export19 import validate_export,verify_snapshot
    assert verify()==END
    m=validate_export()
    n=SWITCH
    nf=CFG['prefix']['future']
    dt=wait=0.
    marks=[]
    ledger=D/'logs/updates.jsonl'
    with ledger.open() as fh:
        for line in fh:
            row=json.loads(line)
            n+=1
            assert row['step']==row['global_step']==n and row['positions']==n*GB
            assert row['lr']==rates(n) and row['phase_step']==n-SWITCH
            assert row['batch_plan']==CFG['sha256']['windows.npy']
            assert row['lambda_value']==SW['lambda_value']
            data=pk.windows()[(n-1)*GB:n*GB]
            assert row['sample_key']==hashlib.sha256(data.tobytes()).hexdigest()
            assert row['n']==GB and row['n_future']==int(data['future'].sum())>0
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
            assert min(row[k] for k in ('delta_l2','head_delta','g_main','g_head','g_future'))>0
            nf+=row['n_future']
            dt+=row['step_s']
            wait+=row['wait_and_encode_s']
            if n in MILESTONES:
                cov=CFG['coverage'][str(n)]
                assert cov['future']==nf and cov['cursor']==cursor(n)
                marks.append(dict(coverage=cov,update=row,probe=read(C/f'probe_{n:06}.json'),
                                  checkpoint=read(CK/f'epoch_{MILESTONES.index(n)+1}.json')))
    assert n==END and len(marks)==3 and nf==CFG['future'] and 0<=wait<=dt
    rolling=[]
    for step in (END//500*500-500,END//500*500):
        path=CK/f'update_{step:06}.pt'
        seal=read(path.with_suffix('.ok'))
        ptr=dict(step=step,file=path.name,sha256=seal['sha256'],state=seal['state'],
                 ema=f'ema_{step:06}.pt',ema_sha256=sha(CK/f'ema_{step:06}.pt'))
        verify_snapshot(ptr,step)
        rolling.append(ptr)
    write(C/'accept_train.json',dict(status='PASS',time=stamp(),weight=m,steps=n,milestones=marks,
        rolling=rolling,samples_per_compute_second=(END-SWITCH)*GB/dt,wait_fraction=wait/dt,log_sha256=sha(ledger),
        contract_sha256=sha(C/'contract.json'),switch_sha256=sha(C/'switch_action.json'),
        manifest_sha256=sha(D/'weights/manifest.json'),offline_only=True))
    print(BENCH,'accepted',n,m['sha256'],flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='repair':
        with locked(R/'formal.lock',False):
            verify_source()
            check_switch()
            from recovery19 import reconcile
            from cache_repair19 import restore_queue
            n=reconcile()
            restore_queue(n)
            write(R/'repaired.json',dict(time=stamp(),step=n))
    elif mode=='verify':
        print(verify())
    elif mode=='final':
        final()
    else:
        raise ValueError(mode)
