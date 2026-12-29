"""R13B is read-only: reconstruct and authenticate the exact switch point on CPU."""
from engine13 import *
from frames13 import saved
from recover13 import state_at
B=OUT.parent/'R19B/v2'
Q=B/BENCH/'checks'
def inspect():
    meta=read(CK/'latest.json')
    x=state_at(CK,meta)
    prev=read(CK/'previous.json')
    assert state_at(CK,prev)['step']==10500
    ema=checked(CK/'ema_10850.pt',True)
    g4=read(C/'G4.json')
    assert all(read(C/f'G{i}.json')['status']=='PASS' for i in range(5))
    assert meta['step']==END==10850 and x['contract']==g4['identity'] and x['contract']['contract']==signature()
    assert ema['sha256']==meta['sha256'] and hashstate(ema['ema'])==hashstate(x['ema']) and ema['step']==END
    assert len(x['lora'])==len(x['ema'])==48 and len(x['head'])==6 and len(x['rng'])==x['contract']['world']==2
    assert x['scale']==read(C/'scale.json') and x['scale']['signature']==key() and x['scale']['plan']==sha(P/'rms.npy')
    assert x['calibration']==sha(C/'calibration.json') and x['lam']==read(C/'calibration.json')['lambda']
    for k in (0,calib_ids()[0]):
        cached=raw_cache(k)
        assert cached['signature']==key() and cached['control_key']==sig([BENCH,key(),k,packet_positions(k).tolist(),__import__('frames13').REGIONS])
    s=spec()
    assert sha(P/'index.json')==s['index'] and all(sha(P/k)==v for k,v in s['sha256'].items())
    assert read(C/'g0_data.json')['passed'] and read(C/'g0_data.json')['revision']==s['revision']
    rows=[json.loads(l) for l in (D/'logs/updates.jsonl').read_bytes().splitlines()]
    logs={r['global_step']:r for r in rows}
    assert sorted(logs)==list(range(1,END+1))
    assert all(z['n']==128 and z['positions']==128*n and z['lr']==rates(n) and z['batch_plan']==s['sha256']['windows.npy'] for n,z in logs.items())
    lr=[max(z['lr'][i] for z in logs.values()) for i in range(2)]
    tip=logs[END]
    assert tip['checkpoint']==meta and tip['lambda']==x['lam'] and tip['lr']==[5e-6,3e-5]
    assert len(x['optimizers'])==2 and len(x['schedulers'])==2
    groups=[]
    for i,o in enumerate(x['optimizers']):
        assert x['schedulers'][i]['peak']==lr[i] and x['schedulers'][i]['step']==END
        assert all(g['lr']==tip['lr'][i] and g['betas']==(.9,.999) and g['eps']==1e-8 for g in o['param_groups'])
        assert len(o['state'])==[48,6][i]
        for v in o['state'].values():
            assert int(v['step'])==END and all(torch.isfinite(v[t]).all() for t in ('exp_avg','exp_avg_sq'))
        groups.append([{k:g[k] for k in ('lr','betas','eps','weight_decay','fused','params')} for g in o['param_groups']])
    print('state ok',BENCH,meta,x['contract']['recompute'],stamp())
    merge=read(C/'merge.json')
    assert merge['K']==4 and merge['N']==2 and merge['status']=='PASS' and merge['checkpoint']==meta['sha256']
    assert sha(D/'weights/dataset_stats.json')==sha(WEIGHTS/'dataset_stats.json')==merge['stats_sha256']
    assert sha(C/'matrices.json')==merge['matrices'] and sha(C/'comparison.json')==merge['comparison']
    assert subprocess.check_output(['git','-C',OFF,'rev-parse','HEAD'],text=True).strip()==signature()['official']
    assert not subprocess.check_output(['git','-C',OFF,'--no-optional-locks','status','--porcelain','--','src'])
    matrix=policy.verify_merge(BENCH,x['ema'],D/'weights/F10850_merged.pt')
    assert matrix['sha256']==merge['sha256']
    print('base/merge ok',BENCH,stamp())
    for l in (A/'review/wan.sha256').read_text().splitlines():
        h,name=l.split()
        assert sha(WAN/name)==h
    milestones=[(i*s['windows']+127)//128 for i in (1,2,3)]
    sched=dict(origin=END,origin_lr=tip['lr'],r13_peak=lr,groups=groups,warmup_updates=500,warm_lr=[p*.5 for p in lr],
               decay='single cosine on effective global step',final=milestones[-1],final_lr=tip['lr'],milestones=milestones)
    write(Q/'lr.json',sched,True)
    audit=dict(status='PASS',date=stamp(),bench=BENCH,latest=meta,previous=prev,origin=str(CK/meta['file']),contract=x['contract'],
        cursor=x['cursor'],rng=[hashstate(a) for a in x['rng']],optimizers=hashstate(x['optimizers']),lr=sched,
        lambda_value=x['lam'],scale=x['scale'],calibration=x['calibration'],EMA=hashstate(x['ema']),head=hashstate(x['head']),
        LoRA=hashstate(x['lora']),policy=policy.SPECS[BENCH][-2],stats=merge['stats_sha256'],F10850=merge['sha256'],
        source_rows=len(rows),effective=len(logs),signature=key(),revision=s['revision'],windows=s['windows'],last=tip)
    write(Q/'switch.json',audit)
    print('PASS',BENCH,stamp())
if __name__=='__main__':inspect()
