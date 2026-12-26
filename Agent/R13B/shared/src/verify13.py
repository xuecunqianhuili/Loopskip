"""Read-only validation of all completed phases. Pending work stays pending."""
from common13 import *
import numpy as np
report={}
def verify():
    cfg=read(P/'schedule.json')
    assert cfg['bench']==BENCH and cfg['E']==E and cfg['H']==32 and cfg['D']==DIM and cfg['batch']==GB and cfg['steps']==END
    assert read(P/'index.json')['revision']==cfg['revision']
    for f,h in {**cfg['sha256'],'index.json':cfg['index']}.items():require(sha(P/f)==h,f)
    assert read(P/'text.json')['input']==sha(P/'prompt_id.npy')
    assert (C/'inspect.ok').read_text().strip()=='OK' and (OUT/'shared/checks/inspect.ok').read_text().strip()=='OK'
    require(read(C/'cpu.json')['passed'],'cpu verification missing')
    report['plan_sha256']=sha(P/'schedule.json')
    report['data']=maybe(C/'g0_data.json',{}).get('passed',False)
    report['gates']={g:maybe(C/f'G{g}.json',{}).get('status','pending') for g in range(5)}
    if (C/'G4.json').exists():
        from engine13 import checked,signature
        passed=read(C/'G4.json')
        assert all(v=='PASS' for v in report['gates'].values()) and passed['identity']['contract']==signature()
        assert len(passed['identical'])==12 and read(C/'G3.json')['relative_L2']<=1e-4
        assert all(sha(Path(passed['sandbox'])/f'{name}-{j+1:02}.json')==h for j,h in enumerate(passed['identical']) for name in ['straight','split'])
        assert read(C/'calibration.json')['lambda']>0 and len(read(C/'calibration.json')['batches'])==16
    latest=maybe(CK/'latest.json',{}).get('step',0)
    report['recoverable_step']=latest
    if latest:
        for name in ('latest','previous'):
            if (CK/(name+'.json')).exists():
                ptr=read(CK/(name+'.json'));p=CK/ptr['file']
                snap=checked(p,True)
                assert ptr['sha256']==sha(p) and snap['step']==ptr['step'] and snap['cursor']==GB*snap['step'] and snap['contract']==passed['identity']
        for n in MILESTONES:
            if n>latest:continue
            assert checked(CK/f'ema_{n:05}.pt',True)['step']==n
            if n in (100,6510,END):assert checked(CK/f'update_{n:05}.pt',True)['step']==n
        rows=np.load(P/'windows.npy',mmap_mode='r')[:latest]
        report.update(positions=rows.size,covered_episodes=int(len(np.unique(rows['episode']))),future=int(rows['future'].sum()),
                      epochs=rows.size/cfg['windows'],repeat_fraction=1-len(np.unique(np.load(P/'anchors.npy')[:rows.size]))/rows.size)
    if (C/'merge.json').exists():
        from export13 import final_weights,policy
        result=policy.verify_merge(BENCH,final_weights()['ema'],D/'weights/F10850_merged.pt')
        assert read(C/'merge.json')['sha256']==result['sha256'] and sha(D/'weights/dataset_stats.json')==result['stats_sha256']
        report['deployed']=result['sha256']
    if maybe(R/'eval.json',{}).get('stage')=='COMPLETE':
        subprocess.run([sys.executable,OUT/'shared/eval/run.py','verify'],check=True)
        report['evaluation']=read(R/'eval.json')['report']
    report.update(beijing=stamp(),domain=BENCH,stage=maybe(R/'stage.json',{}).get('stage','DATA_PREP'))
    write(C/'verification.json',report)
    print(canonical(report))
if __name__=='__main__':verify()
