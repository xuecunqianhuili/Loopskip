"""Independent, read-only R10-C milestone check. The only output is the local evidence receipt."""
import csv
from state09 import *
R9=OUT.parent/'R09'
R10=OUT.parent/'R10'
def audit():
    cfg=read(R10/'plans/manifest.json')
    eng=read(R10/'checks/engineering.json')
    receipt=read(R10/'checks/final_validation.json')
    assert receipt['status']==eng['status']=='PASS'
    assert receipt['engineering_sha256']==digest(R10/'checks/engineering.json')
    assert eng['manifest']==digest(R10/'plans/manifest.json')
    assert eng['evidence']['logs/train.csv']==digest(R10/'logs/train.csv')
    origin=R9/'checkpoints/C/step_06510.pt'
    assert str(origin)==cfg['origin'] and cfg['identity']['begin']==6510
    assert digest(origin)==cfg['identity']['checkpoint']=='7bcbfa68f1a9b2eeb0b3e7f38ea7073ad1f2605fadc421119fd3add89a405a3e'
    c3=verified(origin)
    assert c3['contract']['arm']=='C' and c3['step']==6510
    res=eng['resume'][0]
    assert res['source']==str(origin) and res['step']==6510
    resume=R10/'checks'/res['record']
    assert digest(resume)==res['sha256']
    restore=read(resume)
    assert len(restore['resumed'])==8
    for i,r in enumerate(restore['resumed']):
        assert (r['rank'],r['step'],r['source'])==(i,6510,str(origin))
        assert (r['online'],r['ema'],r['optimizer'],r['rng'])==tuple(hashstate(v) for v in (c3['lora'],c3['ema'],c3['optimizers'][0],c3['rng_states'][i]))
    with (R10/'logs/train.csv').open() as f:rows=list(csv.DictReader(f))[:4340]
    order=read(R10/'plans/stream.json')
    assert len(rows)==4340 and order['stream']==digest(R10/'plans/stream.pt')
    assert digest(R10/'plans/stream.json')==cfg['sha256']['plans/stream.json']
    for j,r in enumerate(rows):
        t=6511+j
        assert int(r['step'])==t and int(r['epoch'])==(t-1)//2170+1
        assert int(r['valid'])==(81 if t%2170==0 else 128)
        assert r['sample_sha256']==order['step_sha256'][j]==canonical(order['lanes'][j])
        assert float(r['lr'])==float(r['next_lr'])==cfg['next_lr']==5e-6
        assert int(r['n_fm'])+int(r['n_sc'])==int(r['valid'])
    assert sum(int(r['valid']) for r in rows)==555426
    p=R10/'checkpoints/step_10850.pt'
    a=R10/'checkpoints/ep5_ema.pt'
    r=verified(p)
    e=verified(a)
    assert r['step']==e['step']==r['data_cursor']==10850 and r['next_sample']==10851 and r['epoch']==5
    for f in (p,a):
        assert eng['sha256'][str(f.relative_to(R10))]==digest(f)
    assert r['contract']==e['contract'] and r['contract']['source_sha256']==digest(origin) and r['contract']['arm']=='C'
    assert r['contract']['type']=='formal' and r['contract']['stream']==order['stream']
    assert r['contract']['config_sha256']==digest(R10/'plans/manifest.json') and r['contract']['base_sha256']==BASE_SHA
    assert set(e['ema'])==set(r['ema'])==set(c3['ema']) and len(e['ema'])==48
    deltas={}
    for k,v in e['ema'].items():
        assert torch.equal(r['ema'][k].view(torch.int32),v.view(torch.int32))
        assert not torch.equal(r['lora'][k],v) and not torch.equal(c3['ema'][k],v)
        deltas[k]=dict(ema_sha256=hashstate(v),online_sha256=hashstate(r['lora'][k]),change_from_C3=(v.double()-c3['ema'][k].double()).norm().item())
    trace=read(C/'deploy_C5_matrices.json')
    assert trace['checkpoint_sha256']==digest(p) and trace['independent_ema_sha256']==digest(a)
    assert trace['ema_sha256']==hashstate(e['ema']) and trace['online_sha256']==hashstate(r['lora'])
    assert trace['sha256']==digest(STORE/'C5_ep5_merged.pt')==read(C/'merge_C5.json')['sha256']
    assert read(C/'merge_C5.json')['bitwise']
    result=dict(status='PASS',source=str(origin),source_sha256=digest(origin),resume_evidence=str(resume),resume_sha256=digest(resume),
        ranks=8,updates_checked=len(rows),valid=555426,sequence_sha256=canonical([r['sample_sha256'] for r in rows]),
        source_script=digest(Path(__file__)),train_log=digest(R10/'logs/train.csv'),source_manifest=eng['manifest'],
        frozen=BASE_SHA,checkpoint=str(p),checkpoint_sha256=digest(p),archived_ema=str(a),archived_ema_sha256=digest(a),
        EMA=hashstate(e['ema']),deployed=trace['sha256'],tensors=deltas)
    save(C/'C5_lineage.json',result)
    print('PASS',len(rows),len(deltas),result['EMA'],result['deployed'])
if __name__=='__main__':audit()
