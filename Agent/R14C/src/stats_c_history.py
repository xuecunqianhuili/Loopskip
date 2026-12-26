"""Audit only the four accepted references. Never call historical writers or launchers."""
import csv
import itertools
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
B=ROOT.parent/'R14B'
sys.path.append(str(B/'src'))
from common import read, save, canonical, digest
import rev_raw as rr
import rev_stats as rs
assert rr.OUT==rs.OUT==B and __debug__
RES=ROOT/'results'
CHECK=ROOT/'checks'
BASE={'P90-B':(1927,461),'P42':(1938,476),'F150':(1941,472),'F60':(1937,475)}
INDEX=RES/'baseline_index.csv'
HIST=CHECK/'baseline.json'
BOOT=rr.CFG['bootstrap']
assert BOOT['draws']==10000 and BOOT['seed']==1420261224

def roots(case):
    if case=='F150': return rr.F,rr.H
    return B,case

def evidence():
    accept=read(B/'checks/acceptance_1900.json')
    closed=read(B/'checks/closed_1900.json')
    stat=read(B/'checks/rev_stats.json')
    assert accept['status']==closed['status']==stat['status']=='PASS'
    assert set(BASE)<=set(accept['cases'])==set(closed['cases'])==set(stat['cases'])
    assert accept['episodes']==closed['episodes']==14000
    assert accept['waves']==closed['waves']==3500
    assert not closed['missing'] and not accept['awaiting']
    assert accept['audit']==digest(B/'checks/closed_1900.json')
    assert closed['rev_stats_sha256']==digest(B/'checks/rev_stats.json')
    assert closed['bootstrap']==BOOT
    for name,h in stat['code'].items():
        assert digest(B/'src'/name)==h
    return closed,stat

def fingerprint(row):
    return tuple(row[k] for k in ('suite','task_id','episode','initial_state_sha256','wave','slot',
            'first_frame_sha256','noise_sha256','protocol_sha256','topology_sha256','model_sha256','env_seed'))

def sorted_rows(rows):
    assert len(rows)==2000 and {rr.identity(r) for r in rows}==rr.ALL
    assert len({(r['wave'],r['slot']) for r in rows})==2000
    assert Counter((r['suite'],r['task_id']) for r in rows)==Counter({k:50 for k in rr.TASKS})
    return sorted(rows,key=lambda r:(rs.TASK_ID[rr.identity(r)[:2]],r['episode']))

def enrich(item,row,file,sha):
    observed=('initial_state_sha256','rgb_sha256','input_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256',
              'plan_sha256','active_slots','steps','requests','action_sha256','success','terminal')
    item.update(raw_wave=str(file),wave_sha256=sha,trajectory_sha256=canonical({k:row[k] for k in observed if k in row}),
         plan_sequence_sha256=canonical(row['plan_sha256']),raw_action_sequence_sha256=canonical(row['raw_plan_sha256']),
         rgb_sequence_sha256=canonical(row['rgb_sha256']),proprio0_sha256=row.get('proprio_sha256',['NA'])[0],
         normalized_sequence_sha256=canonical(row['normalized_sha256']) if 'normalized_sha256' in row else 'NA',
         input_sequence_sha256=canonical(row['input_sha256']) if 'input_sha256' in row else 'NA')
    return item

def reconstruct(case):
    root,tag=roots(case)
    closed,stat=evidence()
    proof=closed['groups'][case]
    assert proof['episodes']==2000 and proof['waves']==500
    src=proof['evidence']
    receipt=B/f'checks/rev_raw_{case}.json'
    assert digest(receipt)==stat['sources'][case]==src['raw_receipt']
    raw=read(receipt)
    assert raw['case']==case and raw['status']=='PASS'
    assert raw['episodes']==2000 and raw['waves']==500
    spec,design,trace=rr.spec_for(case)
    assert design==raw['design']
    run=root/'results'/tag
    for key,name in [('run','run.json'),('episodes','episodes.jsonl'),('spec','spec.json')]:
        assert digest(run/name)==raw['sources'][key]
    assert raw['sources']['episodes']==src['episodes_sha256']
    folder=root/'recordings'/tag
    hashes={p.name:digest(p) for p in sorted(folder.glob('wave_*.json'))}
    assert len(hashes)==500 and canonical(hashes)==raw['sources']['wave_files']==src['waves_sha256']
    rows=[]
    keys={}
    cross={}
    for w in range(500):
        path=folder/f'wave_{w:03d}.json'
        x,items,times=rr.inspect_wave(path,case,spec,trace,w,'formal',cross)
        for item,row in zip(items,x['rows'],strict=True):
            k=rr.identity(item)
            assert k not in keys
            keys[k]=canonical(row)
            rows.append(enrich(item,row,path,hashes[path.name]))
    assert len(keys)==2000 and set(keys)==rr.ALL
    with (run/'episodes.jsonl').open('rb') as file:
        for line in file:
            row=json.loads(line)
            assert keys.pop(rr.identity(row))==canonical(row)
    assert not keys
    rows=sorted_rows(rows)
    counts=[sum(x['success'] for x in rows if x['suite']==s) for s in rr.SUITES]
    assert (sum(counts),counts[3])==BASE[case]
    rec=dict(status='PASS',case=case,source=str(folder),waves=500,episodes=2000,success=sum(counts),
             **dict(zip(rs.LABELS,counts)),spec_sha256=canonical(spec),wave_files=src['waves_sha256'],
             raw_receipt=src['raw_receipt'],episodes_sha256=src['episodes_sha256'],steps_slots=design['steps_slots'])
    print('baseline verified',case,len(rows),sum(counts),counts,flush=True)
    return rec,rows

def prepare():
    closed,stat=evidence()
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups=dict(zip(BASE,pool.map(reconstruct,BASE),strict=True))
    keys={}
    for case,(proof,rows) in groups.items():
        for item in rows:
            fp=fingerprint(item)
            old=keys.setdefault(rr.identity(item),item)
            assert fp==fingerprint(old)
            if case!='F150':
                assert item['input0_sha256']==old['input0_sha256']!='NA'
                assert item['proprio0_sha256']==old['proprio0_sha256']!='NA'
    assert len(keys)==2000
    # Reconstructed independently above, compare the final accepted index too.
    previous=B/'results/index.csv'
    index_ok=False
    if previous.exists() and digest(previous)==stat['tables']['index']:
        expected={(c,*rr.identity(r)):r for c,(_,rows) in groups.items() for r in rows}
        with previous.open() as fp:
            for row in csv.DictReader(fp):
                if row['case'] not in BASE: continue
                key=(row['case'],row['suite'],int(row['task_id']),int(row['episode']))
                restored=expected.pop(key)
                assert all(row[k]==str(v) for k,v in restored.items()),key
        assert not expected
        index_ok=True
    sha=rs.table(INDEX,[r for _,rows in groups.values() for r in rows],[])
    mark=dict(status='PASS',episodes=8000,matched_keys=len(keys),groups={c:v[0] for c,v in groups.items()},
              baseline_index_sha256=sha,verified_previous_index=index_ok,acceptance_sha256=digest(B/'checks/acceptance_1900.json'),
              closed_sha256=digest(B/'checks/closed_1900.json'),rev_stats_sha256=digest(B/'checks/rev_stats.json'),
              waves_sha256=digest(B/'plans/waves.json'),stats_sha256=rr.PROOF['stats_sha256'],
              model_sha256=rr.WEIGHT,noise_sha256=rr.HIST_SPEC['noise_sha256'],audit_sha256=digest(__file__),
              bootstrap=BOOT,F150_limit='No direct proprio/input hash. Stable state, RGB, wave slot, initial noise and protocol verified directly.')
    save(HIST,mark)
    return mark

def load(verify=False):
    if verify or not HIST.exists() or not INDEX.exists() or read(HIST).get('audit_sha256')!=digest(__file__):
        prepare()
    mark=read(HIST)
    assert mark['status']=='PASS' and mark['baseline_index_sha256']==digest(INDEX)
    assert mark['closed_sha256']==digest(B/'checks/closed_1900.json')
    assert mark['waves_sha256']==digest(B/'plans/waves.json')
    groups={c:[] for c in BASE}
    with INDEX.open() as fp:
        for row in csv.DictReader(fp):
            for name in ('task_id','episode','wave','slot','env_seed','steps','requests','success'): row[name]=int(row[name])
            for name in ('episode_s','planning_s','request_mean_ms','queue_ipc_s'): row[name]=float(row[name])
            groups[row['case']].append(row)
    return {c:sorted_rows(rows) for c,rows in groups.items()}

if __name__=='__main__':
    load(True)
    print('PASS',HIST)
