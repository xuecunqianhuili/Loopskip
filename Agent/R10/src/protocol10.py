"""The signed R09 observation, scoring and physical wave protocol is reused verbatim."""
from protocol09 import *
from protocol09 import verified as verified09
from common import LOG
from devices import now
from monitor09 import log
import traceback

R09=ROOT/'Agent/R09'
CASES=('C3_42','C3_43','C6_42','C6_43')
EVAL_PLAN=OUT/'plans/eval10.json'
C3_SHA='97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
IGNORED=('request_ms','batch_ms','wall_s')
ADAPTER_FILES=('src/eval10.py','src/worker10.py','src/protocol10.py','src/monitor09.py','env.sh')

def model_path(model):
    assert model in ('C3','C6')
    return R09/'weights/C_ep3_merged.pt' if model=='C3' else STORE/'C6_ep6_merged.pt'

def spec(case,pl):
    assert case in CASES
    model,seed=case.split('_')
    path=model_path(model)
    sha=digest(path)
    if model=='C3':
        gate=read(R09/'checks/merge_C.json')
        assert sha==C3_SHA and read(path.with_suffix('.json'))['step']==6510
    else:
        gate=read(C/'merge_C6.json')
        assert read(path.with_suffix('.json'))['step']==13020
    assert gate['status']=='PASS' and gate['sha256']==sha==read(path.with_suffix('.json'))['sha256']
    return dict(case=case,model=model,model_sha256=sha,env_seed=42,noise_seed=int(seed),
        noise_sha256=noise_hash(int(seed)),protocol_sha256=pl['protocol_sha256'],
        topology_sha256=pl['topology_sha256'])

def sidecar(pl):
    assert [t['gpu'] for t in pl['protocol']['topology']]==list(IDS)
    assert pl['protocol']['repeat']==[62*g for g in IDS]
    code={k:digest(OUT/k) for k in ADAPTER_FILES}
    return dict(version=1,code=code,adapter_sha256=canonical(code),protocol_sha256=pl['protocol_sha256'],
        topology_sha256=pl['topology_sha256'],raw_plan_sha256=digest(PLAN),
        cases=list(CASES),models={'C3':str(model_path('C3')),'C6':str(model_path('C6'))},
        C3_sha256=C3_SHA,source_cases={'C3_42':'C_42','C3_43':'C_43'},
        expected_success_check_only={'C3_42':1946,'C3_43':1935},real_repeat_waves=pl['protocol']['repeat'],
        restart='repeatA splits into two disjoint groups across a restart; repeatB all slots independently',
        replay='only uncommitted full waves after infrastructure failures',
        ignored_timing=list(IGNORED),environment='easywam',b4_required_free_MiB=12288,
        allocator_guard_GiB=5,transport='dedicated multiprocessing pipes, no public ports')

def verified():
    pl=verified09()
    assert read(EVAL_PLAN)==sidecar(pl),'R10 controller or signed protocol drift'
    return pl

def strip_times(row):
    return {k:v for k,v in row.items() if k not in IGNORED}

def normalized(row,meta):
    """Only the case and model names change when indexing C as C3."""
    assert row['case']=='C_'+str(meta['noise_seed']) and row['model']=='C'
    assert all(row[k]==value for k,value in meta.items() if k not in ('case','model'))
    return dict(row,case=meta['case'],model='C3')

def slot_order(pl):
    return [key(s) for w in pl['protocol']['waves'] for s in w['slots']]

def check_source(case,pl,meta):
    source='C_'+case[-2:]
    assert case.startswith('C3_')
    original=R09/'results'/source
    final=read(R09/'checks/final_validation.json')
    assert final['status']=='PASS' and original.is_dir()
    assert digest(R09/'plans/waves.json')==digest(PLAN)==final['provenance']['plans/waves.json']
    assert final['weights']['C']==meta['model_sha256']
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
    stamps=[]; success=0;keys=[]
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
    expected=sidecar(pl)['expected_success_check_only'][case]
    assert success==expected,('R09 C result verification',case,success,expected)
    return dict(status='PASS',case=case,source_case=source,episode_sha256=run['episodes_sha256'],
        wave_sha256=stamps,run_sha256=digest(original/'run.json'),spec=meta,episode_count=len(keys),success=success,
        attestation=digest(R09/'checks/final_validation.json'))

def prepare():
    pl=verified09()
    atomic(EVAL_PLAN,sidecar(pl))
    summary={}
    for case in CASES[:2]:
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
