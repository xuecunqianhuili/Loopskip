"""The original 500-wave protocol with R10F timing and physical call receipts."""
from protocol09 import *
from protocol09 import verified as verified09, committed as committed09
from common import LOG
from devices import now
from monitor09 import log
import traceback, math

R09=ROOT/'Agent/R09'
R10=ROOT/'Agent/R10'
HISTORY=('F3_42','C3_42','C3_43','F3_43')
NEW=('F5_42','C5_42','C5_43','F5_43')
CASES=HISTORY+NEW
EVAL_PLAN=OUT/'plans/evalf.json'
C3_SHA='97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
F3_SHA='bc31ac59251dd0bc68474094662a3c37afb6046ed538c2ba645f38ed34db6e90'
PROTOCOL='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
TOPOLOGY='ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b'
IGNORED=('request_ms','batch_ms','wall_s','start_ns','end_ns','episode_s','planning_s','request_start_ns','request_end_ns')
ADAPTER_FILES=('src/evalf.py','src/workerf.py','src/protocolf.py','src/monitor09.py','env.sh')
EXPECTED_COUNT={'F3_42':1940,'F3_43':1940,'C3_42':1946,'C3_43':1935}
EXPECTED_LONG={'F3_42':467,'F3_43':469,'C3_42':472,'C3_43':466}
ORDER=list(range(3))+list(range(3,9))*4+list(range(9,12))
EXPECTED_TRACE=dict(Kv=4,Ka=4,N=5,d=.2,H=8,E=8,batch=4,video_depth=30,action_blocks=150,
    video_rounds=4,action_rounds=20,video_prefills=1,velocity_calls=5,video_order=ORDER,action_order=[ORDER]*5)

def model_path(model):
    assert model in ('C3','F3','C5','F5')
    return R09/f'weights/{model[0]}_ep3_merged.pt' if model.endswith('3') else STORE/f'{model}_ep5_merged.pt'

def spec(case,pl):
    assert case in CASES
    model,seed=case.split('_')
    path=model_path(model)
    sha=digest(path)
    if case in HISTORY:
        gate=read(R09/f'checks/merge_{model[0]}.json')
        assert sha=={'C3':C3_SHA,'F3':F3_SHA}[model]
        assert read(path.with_suffix('.json'))['step']==6510
    else:
        gate=read(C/f'merge_{model}.json')
        assert read(path.with_suffix('.json'))['step']==10850
    assert gate['status']=='PASS' and gate['sha256']==sha==read(path.with_suffix('.json'))['sha256']
    return dict(case=case,model=model,model_sha256=sha,env_seed=42,noise_seed=int(seed),
        noise_sha256=noise_hash(int(seed)),protocol_sha256=pl['protocol_sha256'],
        topology_sha256=pl['topology_sha256'])

def sidecar(pl):
    assert pl['protocol_sha256']==PROTOCOL and pl['topology_sha256']==TOPOLOGY
    assert [t['gpu'] for t in pl['protocol']['topology']]==list(IDS)
    assert pl['protocol']['repeat']==[62*g for g in IDS]
    assert digest(PLAN)==digest(R09/'plans/waves.json')==digest(R10/'plans/waves.json')
    code={k:digest(OUT/k) for k in ADAPTER_FILES}
    return dict(version=1,code=code,adapter_sha256=canonical(code),protocol_sha256=pl['protocol_sha256'],
        topology_sha256=pl['topology_sha256'],raw_plan_sha256=digest(PLAN),
        cases=list(CASES),models={m:str(model_path(m)) for m in ('F3','C3','F5','C5')},
        C3_sha256=C3_SHA,F3_sha256=F3_SHA,source_cases={k:k[0]+'_'+k[-2:] for k in HISTORY},new_order=list(NEW),
        expected_success_check_only=EXPECTED_COUNT,expected_long_check_only=EXPECTED_LONG,real_repeat_waves=pl['protocol']['repeat'],
        restart='repeatA splits into two disjoint groups across a restart; repeatB all slots independently',
        replay='only uncommitted full waves after infrastructure failures', ignored_timing=list(IGNORED),
        actual_calls=EXPECTED_TRACE,clock='perf_counter_ns monotonic on each client',
        timing='start after reset including 30 no-ops, end after final physical command before padding; requests sent through chunk returned',
        b1_pairs=[['F3','C3','C3','F3'],['F5','C5','C5','F5']],b1_cycles=5,b1_block=10,b1_warmup=20,
        environment='easywam',b4_required_free_MiB=12288,allocator_guard_GiB=5,
        transport='dedicated multiprocessing pipes, no public ports')

def verified():
    pl=verified09()
    assert read(EVAL_PLAN)==sidecar(pl),'R10F controller or signed protocol drift'
    return pl

def strip_times(row):
    return {k:v for k,v in row.items() if k not in IGNORED}

def legacy(row):
    # R09 stores plans and the active slots, but not physical block-by-block traces.
    return {k:v for k,v in strip_times(row).items() if k!='call_trace'}

def normalized(row,meta):
    assert row['case']==meta['model'][0]+'_'+str(meta['noise_seed']) and row['model']==meta['model'][0]
    assert all(row[k]==value for k,value in meta.items() if k not in ('case','model'))
    return dict(row,case=meta['case'],model=meta['model'])

def slot_order(pl):
    return [key(s) for w in pl['protocol']['waves'] for s in w['slots']]

def timing(rows):
    for row in rows:
        n=row['requests']
        assert len(row['request_start_ns'])==len(row['request_end_ns'])==len(row['call_trace'])==n
        start,end=row['start_ns'],row['end_ns']
        assert type(start)==type(end)==int and 0<start<end
        assert math.isclose(row['episode_s'],(end-start)*1.e-9,abs_tol=1e-12)
        assert row['wall_s']+1e-6>=row['episode_s']>=row['planning_s']>0.
        prev=start
        for j,(a,b) in enumerate(zip(row['request_start_ns'],row['request_end_ns'],strict=True)):
            assert type(a)==type(b)==int and prev<=a<b<=end
            assert row['call_trace'][j]==EXPECTED_TRACE
            assert row['request_ms'][j]==(b-a)*1.e-6
            assert 0<row['batch_ms'][j]<=row['request_ms'][j]+1e-6
            prev=b
        assert math.isclose(row['planning_s'],sum(row['request_ms'])*.001,rel_tol=1e-12,abs_tol=1.e-12)

def committed(case,stage,meta,pl,w):
    rows=committed09(case,stage,meta,pl,w)
    if stage!='formal' or case in NEW or not read(C/f'reuse_{case}.json')['reused']:
        timing(rows)
    else:
        assert all('call_trace' not in r and 'episode_s' not in r and 'start_ns' not in r for r in rows)
    return rows

def check_source(case,pl,meta):
    source=case[0]+'_'+case[-2:]
    assert case in HISTORY
    original=R09/'results'/source
    final=read(R09/'checks/final_validation.json')
    assert final['status']=='PASS' and original.is_dir()
    assert digest(R09/'plans/waves.json')==digest(PLAN)==final['provenance']['plans/waves.json']
    assert final['weights'][case[0]]==meta['model_sha256']
    assert all(final[k]==meta[k] for k in ('protocol_sha256','topology_sha256'))
    assert digest(original/'spec.json')==final['provenance'][f'results/{source}/spec.json']
    assert digest(original/'run.json')==final['provenance'][f'results/{source}/run.json']
    old=read(original/'spec.json')
    assert normalized(old,meta)==meta
    run=read(original/'run.json')
    assert all(run[k]==v for k,v in old.items()) and run['episodes']==2000 and run['waves']==500
    ep=original/'episodes.jsonl'
    assert digest(ep)==run['episodes_sha256']==final['episodes_sha256'][source]
    prior_loop=read(R09/f'checks/repeat_{source}.json')
    assert prior_loop['status']=='PASS' and prior_loop['spec']==old and not prior_loop['differences']
    assert len(prior_loop['waves'])==8 and set(prior_loop['padding_gpus'])==set(IDS)
    assert len(set(slot_order(pl)))==2000
    for rel in run['attempts']:
        assert (R09/rel).resolve().is_relative_to(R09/'logs/eval'/source/'formal')
        assert read(R09/rel)['case']==source
    paths=sorted((R09/'recordings'/source).glob('wave_*.json'))
    assert len(paths)==500
    stamps=[]; success=0;long=0;keys=[]
    with ep.open() as stream:
        for n,path in enumerate(paths):
            assert path.name==f'wave_{n:03d}.json'
            stamps.append(digest(path))
            entry=read(path)
            assert entry['sha256']==canonical(entry['rows'])
            wave=pl['protocol']['waves'][n]
            top=pl['protocol']['topology'][wave['worker']]
            assert entry['execution']['signature']==old and entry['execution']['topology']==top
            validate(entry['rows'],old,wave,top)
            for row in entry['rows']:
                assert canonical(json.loads(next(stream)))==canonical(row)
                keys.append(key(row))
                success+=row['success']
                if row['suite']==SUITES[-1]:long+=row['success']
            if n in pl['protocol']['repeat']:
                test=next(v for v in prior_loop['waves'] if v['wave']==n)
                for i,stage in enumerate(('repeatA','repeatB')):
                    ref=R09/'checks/repeat'/source/stage/path.name
                    assert digest(ref)==test['files'][i]
                    repeated=read(ref)
                    assert repeated['sha256']==canonical(repeated['rows'])
                    assert canonical(list(map(strip_times,entry['rows'])))==test['sha256']==canonical(list(map(strip_times,repeated['rows'])))
        assert not stream.read().strip()
    assert keys==slot_order(pl)
    expected=EXPECTED_COUNT[case]
    assert long==EXPECTED_LONG[case],(case,long)
    assert success==expected,('R09 result verification',case,success,expected)
    return dict(status='PASS',case=case,source_case=source,episode_sha256=run['episodes_sha256'],
        wave_sha256=stamps,run_sha256=digest(original/'run.json'),spec=meta,episode_count=len(keys),success=success,long_success=long,
        attestation=digest(R09/'checks/final_validation.json'))

def prepare():
    pl=verified09()
    atomic(EVAL_PLAN,sidecar(pl))
    summary={}
    for case in HISTORY:
        meta=spec(case,pl)
        target=C/f'candidate_{case}.json'
        try:
            result=check_source(case,pl,meta)
        except (AssertionError,KeyError,ValueError,StopIteration,FileNotFoundError) as err:
            result=dict(status='FALLBACK',case=case,reason=repr(err),traceback=traceback.format_exc(),spec=meta)
        atomic(target,result)
        summary[case]=dict(status=result['status'],sha256=digest(target))
        print(case,result['status'],result.get('reason',''),flush=True)
    atomic(C/'eval_prepared.json',dict(status='PASS',candidates=summary,plan_sha256=digest(EVAL_PLAN)))
