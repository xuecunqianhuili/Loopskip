"""Reconstruct R10F manager wall intervals in seconds. No historical runtime is charged to this run."""
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
import re

from common import OUT, digest, read, save


def stamp(value):
    dt=datetime.fromisoformat(value)
    assert dt.tzinfo is not None
    return dt.timestamp()


def span_union(spans):
    merged=[]
    for a,b in sorted(spans):
        assert math.isfinite(a) and math.isfinite(b) and a<=b
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(b,merged[-1][1])
        else:
            merged.append([a,b])
    return merged


def seconds(spans):
    return math.fsum(b-a for a,b in span_union(spans))


def overlap(left,right):
    return max(0.,seconds(left)+seconds(right)-seconds(left+right))


def signed_file(root,name,expected):
    assert re.fullmatch('[0-9a-f]{64}',expected)
    for path in (root/'src'/name,root/'review/dyn_versions'/f'{expected}.txt'):
        if path.is_file() and digest(path)==expected:
            return path
    raise AssertionError(f'Unverified {name} SHA256 {expected}')


def attempt(root,path,record,adapter,dynamic):
    case,stage,at=path.relative_to(root/'logs/eval').parts[:3]
    assert (case,stage,at)==(record['case'],record['stage'],record['attempt'])
    assert stage in ('formal','repeatA','repeatB','transfer') and at.isdigit()
    assert record['adapter_sha256']==adapter
    elapsed=float(record['elapsed'])
    assert math.isfinite(elapsed) and elapsed>=0
    begin=stamp(record['utc'])
    family='fixed'
    versions={}
    if 'dynamic_sha256' in record:
        assert dynamic and record['dynamic_sha256']==dynamic
        family='transfer' if stage=='transfer' else 'dynamic'
        if stage=='transfer':
            assert case=='F3_42'
        else:
            launcher=signed_file(root,'dynpool.py',record['launcher_sha256'])
            versions['dynpool']=record['launcher_sha256']
            assert ('queue_sha256' in record)==('queue_sha256' in launcher.read_text())
            if 'queue_sha256' in record:
                signed_file(root,'wavequeue.py',record['queue_sha256'])
                versions['wavequeue']=record['queue_sha256']
            assignments=defaultdict(list)
            for a in record['assignments']:
                assert a['worker'] in record['processes']
                assert 0<=a['sec']<=elapsed+.005
                assignments[a['worker']].append(a['wave'])
            for k,waves in record['planned'].items():
                assert assignments[k]==waves
            for k,job in record['processes'].items():
                proof=root/f"checks/transfer_gpu{job['gpu']}.json"
                assert record['transfer_sha256'][k]==digest(proof)
    elif 'launcher_sha256' in record:
        family='rolling'
        assert record['launcher_sha256']==digest(root/'src/rollingf.py')
        assert record['gate_sha256']==digest(root/f'checks/restart_{case}.json')
        versions['rollingf']=record['launcher_sha256']
    else:
        assert stage!='transfer'
    assert record['status']!='STARTED' and (record.get('finished') or record.get('orphan_recovered'))
    # Missing process endpoints on orphaned/failed workers are never interpreted as zero duration.
    spans=[]
    for proc in record['processes'].values():
        if 'start_s' in proc and 'end_s' in proc:
            a,b=proc['start_s'],proc['end_s']
            assert 0<=a<=b<=elapsed+.005
            spans.append((a,b))
    covered=seconds(spans) if len(spans)==len(record['processes']) and spans else None
    return dict(case=case,stage=stage,attempt=at,family=family,start=record['utc'],elapsed=elapsed,
                status=record['status'],sha256=digest(path),versions=versions,
                worker_union_s=covered,management_s=None if covered is None else max(0.,elapsed-covered),
                process_count=len(record['processes']),known_endpoints=len(spans),
                admissions=record.get('admissions'),estimated=bool(record.get('orphan_recovered')))


def estimate(root=OUT,complete=True):
    def lines(name):
        return [json.loads(x) for x in (root/'logs'/name).read_text().splitlines() if x.strip()]
    checks=root/'checks'
    hist=lines('stages.jsonl')
    runs=lines('execution.jsonl')
    wait=[dict(stage=a['stage'],start=a['utc'],end=b['utc'],seconds=stamp(b['utc'])-stamp(a['utc']))
        for a,b in zip(hist,hist[1:]) if a['stage'].startswith('WAIT_')]
    assert all(a['seconds']>=0 for a in wait)
    adapter=read(root/'plans/evalf.json')['adapter_sha256']
    path=root/'plans/dynamic.json'
    dynamic=read(path)['dynamic_sha256'] if path.exists() else None
    ledger={}
    windows=defaultdict(list)
    aggregates=defaultdict(list)
    per_case=defaultdict(list)
    for path in sorted((root/'logs/eval').glob('*/*/*/execution.json')):
        r=read(path)
        if not complete and r['status']=='STARTED':
            continue
        rel=str(path.relative_to(root))
        obs=attempt(root,path,r,adapter,dynamic)
        ledger[rel]=obs
        stage=r['stage']
        role='g4' if stage in ('repeatA','repeatB') else stage
        a=stamp(r['utc'])
        interval=(a,a+obs['elapsed'])
        windows[role].append(interval)
        aggregates[role].append(obs['elapsed'])
        per_case[r['case'],role].append((rel,interval))
    active=windows['g4']+windows['transfer']+windows['formal']
    busy=active+[(stamp(r['started']),stamp(r['ended'])) for r in runs
        if r['label'] in ('B1','B1_EARLY','TRAIN','DEPLOY') or r['label'].startswith('G3_')]
    merged=span_union(busy)
    for w in wait:
        a,b=stamp(w['start']),stamp(w['end'])
        w['concurrent_s']=math.fsum(max(0.,min(b,h)-max(a,l)) for l,h in merged)
        w['idle_wait_s']=max(0.,w['seconds']-w['concurrent_s'])
    train=[x for x in runs if x['label']=='TRAIN']
    tc=[x for x in lines('commands.jsonl') if x['label']=='TRAIN']
    wall=stamp(train[-1]['ended'])-stamp(tc[0]['started'])
    executed=math.fsum(x['elapsed'] for x in train)
    assert wall+.01>=executed and train[-1]['rc']==0
    gd=math.fsum(x['elapsed'] for x in runs if x['label'].startswith('G3_'))
    details={}
    config=read(root/'plans/design.json')
    cases=config['reference']+config['formal']
    assert set(d['case'] for d in ledger.values())<=set(cases)
    for case in cases:
        gate=checks/f'G4_{case}.json'
        if not complete and not gate.exists():
            continue
        group=read(root/f'results/{case}/run.json')
        signed=read(gate)
        assert signed['status']=='PASS'
        g4=signed['cases'][case]['selfcheck_execution_s']
        repeat=per_case[case,'g4']
        assert math.isclose(g4,math.fsum(ledger[p]['elapsed'] for p,_ in repeat),rel_tol=1.e-12)
        formal=per_case[case,'formal']
        if group['reused']:
            assert not formal and case in config['reference']
            net=total=interrupted=0.
        else:
            assert formal and set(group['attempts'])=={p for p,_ in formal}
            net=math.fsum(ledger[p]['elapsed'] for p,_ in formal)
            total=group['full_elapsed_s']
            assert math.isclose(net,group['net_execution_s'],rel_tol=1.e-12)
            assert math.isclose(net,group['wall_s'],rel_tol=1.e-12)
            interrupted=max(0.,total-net)
            assert total>=net-1.e-5 and math.isclose(interrupted,group['interruption_s'],abs_tol=1.e-5)
            assert math.isclose(net,seconds([s for _,s in formal]),abs_tol=.02)
        details[case]=dict(g4_s=g4,g4_union_s=seconds([s for _,s in repeat]),reused=group['reused'],
                           interruption_s=interrupted,full_elapsed_s=total,net_execution_s=net)
    return dict(status='PASS' if complete else 'PARTIAL',unit='s',generator_sha256=digest(__file__),intervals=wait,
        raw_wait_s=math.fsum(x['seconds'] for x in wait),resource_wait_s=math.fsum(x['idle_wait_s'] for x in wait),
        attempts=ledger,attempt_counts=dict(Counter(x['family'] for x in ledger.values())),
        staggered=[dict(path=name,**r) for name,r in ledger.items() if r['family']=='rolling'],
        train_interruption_s=max(0.,wall-executed),train_wall_s=wall,train_execute_s=executed,
        eval_interruption_s=math.fsum(a['interruption_s'] for a in details.values()),g3_s=gd,
        g4_s=math.fsum(aggregates['g4']),g4_union_s=seconds(windows['g4']),
        transfer_attempt_s=math.fsum(aggregates['transfer']),transfer_s=seconds(windows['transfer']),
        transfer_overlap_s=overlap(windows['transfer'],windows['g4']+windows['formal']),
        transfer_overlap_formal_s=overlap(windows['transfer'],windows['formal']),
        formal_execution_s=math.fsum(aggregates['formal']),formal_union_s=seconds(windows['formal']),
        formal_full_s=math.fsum(a['full_elapsed_s'] for a in details.values()),eval_active_union_s=seconds(active),
        cases=details,train_started=tc[0]['started'],train_ended=train[-1]['ended'],unclosed_attempts=len(tc)-len(train),
        definition='Elapsed manager time includes launches and teardown. Group wall includes interrupted pauses. '
                   'WAIT stages are reduced by concurrent G3, TRAIN, DEPLOY, B1 and all evaluation manager intervals. '
                   'G4 and transfer are distinct. Union fields count simultaneous execution once. '
                   'Orphaned manager estimates use the last durable evidence. Reused historical runs incur no new formal duration.')


if __name__=='__main__':
    result=estimate()
    save(OUT/'checks/durations.json',result)
    print({k:v for k,v in result.items() if k not in ('attempts','intervals','staggered')})
