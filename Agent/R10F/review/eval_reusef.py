"""Only isolated CPU test fixtures in R10F/runtime, deleted before finishing."""
from common import OUT,C,digest,save,read,canonical
from pathlib import Path
import tempfile,os,json,shutil
os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
import evalf as e
import protocolf as pf
import protocol09 as p
import torch
assert not os.environ['CUDA_VISIBLE_DEVICES']
plan=e.verified()
case='F3_42'
source='F_42'
meta=e.spec(case,plan)
assert read(C/'eval_prepared.json')['status']=='PASS'
with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='reuse_sandbox_') as name:
    tmp=Path(name)
    for d in ('runtime','checks','results','recordings','logs'):
        (tmp/d).mkdir()
    e.OUT=tmp;e.C=pf.C=p.C=tmp/'checks';e.REC=p.REC=tmp/'recordings';e.RESULTS=p.RESULTS=tmp/'results';e.LOG=tmp/'logs'
    shutil.copy2(C/'eval_prepared.json',e.C/'eval_prepared.json')
    shutil.copy2(C/f'candidate_{case}.json',e.C/f'candidate_{case}.json')
    first=(e.R09/f'checks/repeat/{source}')
    # Inject synthetic timing metadata solely in this temporary negative-test fixture.
    def fixture(row):
        r=e.normalized(row,meta)
        n=r['requests']
        a=[int(i*10**11+1) for i in range(n)]
        b=[v+10**10 for v in a]
        r.update(start_ns=1,end_ns=b[-1]+1,episode_s=b[-1]*1.e-9,planning_s=n*10.,request_start_ns=a,
            request_end_ns=b,request_ms=[10000.]*n,wall_s=b[-1]*1.e-9+1,call_trace=[e.EXPECTED_TRACE]*n)
        return r
    for stage in ('repeatA','repeatB'):
        for w in plan['protocol']['repeat']:
            data=read(first/stage/f'wave_{w:03d}.json')
            data['rows']=[fixture(r) for r in data['rows']]
            data['execution']['signature']=meta
            data['sha256']=canonical(data['rows'])
            e.atomic(e.wave_path(case,stage,w),data)
            folder=e.LOG/'eval'/case/stage/data['execution']['attempt']
            job=folder/'execution.json'
            x=read(job) if job.exists() else dict(adapter_sha256=read(e.EVAL_PLAN)['adapter_sha256'],planned={})
            x['planned'][str(data['rows'][0]['gpu'])]=[w]
            save(job,x)
    save(e.RESULTS/case/'spec.json',meta)
    e.repeat(case,plan,meta,None)
    assert e.decide(case,plan,meta)['reused']
    original=e.stage_reuse(case,plan,meta)
    e.publish(case,meta,plan,original)
    run=read(e.RESULTS/case/'run.json')
    assert run['reused'] and run['episodes']==2000
    with (e.RESULTS/case/'episodes.jsonl').open() as f,(e.R09/'results'/source/'episodes.jsonl').open() as g:
        for x,y in zip(f,g,strict=True):
            assert json.loads(x)==e.normalized(json.loads(y),meta)
    bad=0
    for field in ('initial_state_sha256','first_frame_sha256','action_sha256','gpu','slot'):
        (e.C/f'reuse_{case}.json').unlink()
        for stage in ('repeatA','repeatB'):
            path=e.wave_path(case,stage,0)
            d=read(path)
            if field in ('gpu','slot'):d['rows'][0][field]+=1
            else:d['rows'][0][field]='x'
            d['sha256']=canonical(d['rows'])
            save(path,d)
            try:e.committed(case,stage,meta,plan,0)
            except AssertionError:bad+=1
            else:raise AssertionError('corruption went unnoticed')
            original_row=read(first/stage/'wave_000.json')['rows'][0]
            d['rows'][0][field]=original_row[field]
            d['sha256']=canonical(d['rows'])
            save(path,d)
        assert e.decide(case,plan,meta)['reused']
    assert bad==10
    (e.C/f'reuse_{case}.json').unlink()
    for stage in ('repeatA','repeatB'):
        path=e.wave_path(case,stage,0)
        d=read(path)
        d['rows'][0]['raw_plan_sha256'][0]='1'*64
        d['sha256']=canonical(d['rows'])
        save(path,d)
    assert not e.decide(case,plan,meta)['reused']
    delta=read(e.C/f'reuse_{case}.json')['diagnostics']
    assert delta and isinstance(delta[0]['key'],list)
    assert not torch.cuda.is_initialized()
assert not tmp.exists()
save(C/'eval_reuse_test.json',dict(status='PASS',kind='isolated CPU history conversion; no production waves',source=digest(Path(__file__)),
    plan=digest(e.EVAL_PLAN),corruption_rejected=bad,history_difference_fallback=True,
    temporary_files_removed=True,scoreable_trials=0))
print('PASS, CPU-only temporary history mapping and fault checks')
