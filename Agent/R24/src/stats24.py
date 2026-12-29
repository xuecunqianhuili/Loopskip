"""Compute paired GR1 estimates from the independently reconstructed CSV.

Use --write to publish. Default operation recomputes in memory and verifies
published bytes. --history-only works before any R24 outcome has been produced.
"""
import argparse
import csv
from decimal import Decimal, localcontext
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tempfile

import numpy as np

W = Path(__file__).resolve().parents[1]
ARCHIVE = W.parent/'R19A/v2/gr1_fresh/results/robocasa_gr1'
RESULTS = W/'results'
PROTOCOL = W/'plans/protocol.json'
SEED, REPS = 42, 20_000
PATHS = ('P','B','S','F','D')
CONTRASTS = ('B-S','F-P','S-P','B-F','D-S','B-P')
DEPTHS = dict(P=(12,30),B=(15,27),S=(15,30),F=(12,27),D=(18,30))
COLUMNS = ('scope','cell','group','task','contrast','role','n','expected','missing',
           'W','L','both_success','both_failure','net','delta_pp','ci_low_pp','ci_high_pp','p_exact',
           'I_minus2','I_minus1','I_zero','I_plus1','I_plus2')
RATE_COLUMNS = ('scope','cell','group','task','path','n','expected','missing','successes','percent',
                'step1','step2','calls_per_plan','calls_per_episode','calls_total','available_n',
                'available_successes','available_percent','available_missing','available_calls_total')

def check(ok, *details):
    if not ok:
        raise ValueError(' '.join(map(str,details)))

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def enc(rows, names):
    text = StringIO(newline='')
    out = csv.DictWriter(text,fieldnames=names,lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return text.getvalue().encode()

def publish(path, buf):
    check(path.resolve().is_relative_to(W), 'outside R24',path)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,prefix='.stats24.') as f:
        try:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name,path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(f.name).unlink(missing_ok=True)

def mcnemar(w,l):
    """Double the smaller exact binomial tail, with R19A's decimal precision."""
    n, k = w+l,min(w,l)
    denominator = 1 << n
    comb = total = 1
    for j in range(1,k+1):
        comb = comb*(n-j+1)//j
        total += comb
    with localcontext() as ctx:
        ctx.prec = 16
        p = Decimal(min(2*total,denominator))/Decimal(denominator)
        return float(p) if float(p) else str(p)

def inputs():
    raw = PROTOCOL.read_bytes()
    p = json.loads(raw)
    check(p['primary'] == 'B-S' and tuple(p['contrasts']) == CONTRASTS and
          p['stats']['seed'] == SEED and p['stats']['reps'] == REPS and
          p['interaction'] == '(B-S)-(F-P)=(B-F)-(S-P)' and
          {k:tuple(map(len,v)) for k,v in p['slots'].items()} == DEPTHS, 'pre-registration')
    h = json.loads((W/'checks/history.json').read_bytes())
    b = (RESULTS/'history.jsonl').read_bytes()
    check(h['status']=='PASS' and digest(b)==h['index_sha256'],'unverified history')
    records = [json.loads(line) for line in b.splitlines()]
    check(len(records)==len({r['id'] for r in records})==len({r['pairing_key'] for r in records})==1200,
          'history keys')
    base = {}
    for r in records:
        cell, trial = r['cell'],r['trial_index']
        check(r['id']==f'{cell:03}-{trial:03}' and 0<=cell<24 and 0<=trial<50
              and r['group']==('Close' if cell<6 else 'Novel') and r['group'] in r['task'],
              r['id'],'malformed history')
        item = {k:r[k] for k in ('id','pairing_key','cell','trial_index','task','group')}
        for route in ('P','B'):
            check(r[route]['verified'] and r[route]['success'] in (0,1),r['id'],route)
            item[route] = r[route]['success']
        base[r['id']] = item
    return base,dict(protocol_sha256=digest(raw),history_sha256=digest(b),run_id=p['run_id'])

def paired_input(base):
    raw = (RESULTS/'paired.csv').read_bytes()
    reader = csv.DictReader(StringIO(raw.decode('utf-8-sig')))
    check(reader.fieldnames and len(reader.fieldnames)==len(set(reader.fieldnames)) and
          {'id','cell','trial_index','task','group','pairing_key',*PATHS}<=set(reader.fieldnames),'paired.csv columns')
    seen = set()
    result = []
    for r in reader:
        key = r['id']
        check(key in base and key not in seen, 'unknown or duplicate key',key)
        seen.add(key)
        b = base[key]
        check(b['cell']==int(r['cell']) and b['trial_index']==int(r['trial_index']) and
              all(r[k]==b[k] for k in ('task','group','pairing_key')),key,'pair identity')
        check(all(r[k] in ('0','1','') for k in PATHS), key,'expected 0, 1 or empty')
        check(all(r[k]==str(b[k]) for k in ('P','B')), key,'historical outcome')
        result.append(dict(b,**{k:int(r[k]) if r[k] else None for k in PATHS}))
    check(seen==set(base),'require the 1200 pre-registered keys, even if new outcomes are missing')
    return result,digest(raw)

def deltas(x):
    """Applies equally to individual paired scores and bootstrap counts."""
    d = {k:x[k[0]]-x[k[2]] for k in CONTRASTS}
    d['I'] = d['B-S']-d['F-P']
    check(np.array_equal(d['B-P'],d['S-P']+d['B-S']) and
          np.array_equal(d['B-P'],d['F-P']+d['B-F']) and
          np.array_equal(d['I'],d['B-F']-d['S-P']), 'paired identities')
    return d

def contrast(where, key, x, observed, boot, history):
    n = len(observed)
    primary = key=='B-S' and where['scope']=='overall'
    out = dict(where,contrast=key,role='history' if history else ('primary' if primary else 'exploratory'),
               n=n,missing=where['expected']-n)
    if not n:
        return out
    net = int(observed.sum())
    lo,hi = np.percentile(boot*100.0/n,[2.5,97.5])
    out.update(net=net,delta_pp=net*100/n,ci_low_pp=float(lo),ci_high_pp=float(hi))
    if key=='I':
        # On each key I may be -2, -1, 0, +1 or +2. There is no McNemar pair.
        check(np.all(np.abs(observed)<=2), 'interaction range')
        out.update({name:int(np.count_nonzero(observed==value))
                    for name,value in zip(COLUMNS[-5:],range(-2,3))})
    else:
        w = int(np.count_nonzero(observed>0))
        l = int(np.count_nonzero(observed<0))
        both = int((x[key[0]]*x[key[2]]).sum())
        check(net==w-l and both+w+l<=n,where,key,'paired counts')
        out.update(W=w,L=l,both_success=both,both_failure=n-both-w-l,p_exact=mcnemar(w,l))
    return out

def tables(records, history=False):
    paths = ('P','B') if history else PATHS
    by_task = {}
    for r in sorted(records,key=lambda q:q['id']):
        by_task.setdefault(r['task'],[]).append(r)
    check(len(by_task)==24,'24 tasks')
    rng = np.random.default_rng(SEED)
    strata = {}
    picks_digest = hashlib.sha256()
    for task,all_rows in sorted(by_task.items()):
        cell, group = all_rows[0]['cell'],all_rows[0]['group']
        check(len(all_rows)==50 and all(r['cell']==cell and r['group']==group for r in all_rows)
              and cell not in strata,task,'task key invariant')
        rows = [r for r in all_rows if all(r[p] is not None for p in paths)]
        n = len(rows)
        x = {k:np.array([r[k] for r in rows],dtype=np.int8) for k in paths}
        counts = {}
        if n:
            # Match stats19 task order, initial ID order, RNG stream and int32 sampling.
            picks = rng.integers(n,size=(REPS,n),dtype=np.int32)
            picks_digest.update(picks.tobytes())
            for k in paths:
                counts[k] = x[k][picks].sum(axis=1,dtype=np.int16).astype(np.int32)
        strata[cell] = (task,group,x,counts,all_rows)
    scopes = [('overall',list(range(24))),('Close',list(range(6))),('Novel',list(range(6,24)))]
    scopes += [('task',[i]) for i in range(24)]
    comparisons,rates = [],[]
    for scope,cells in scopes:
        is_task = scope=='task'
        first = strata[cells[0]]
        where = dict(scope=scope,cell=f'{cells[0]:03}' if is_task else '',
                     group=first[1] if is_task else (scope if scope!='overall' else ''),
                     task=first[0] if is_task else '',expected=50*len(cells))
        x = {k:np.concatenate([strata[i][2][k] for i in cells]) for k in paths}
        n = len(x['P'])
        counts = {k:sum((strata[i][3][k] for i in cells if strata[i][3]),np.zeros(REPS,dtype=np.int32))
                  for k in paths}
        if history:
            observed,boot = ({'B-P':v['B']-v['P']} for v in (x,counts))
        else:
            observed,boot = deltas(x),deltas(counts)
        for name,diff in observed.items():
            comparisons.append(contrast(where,name,x,diff,boot[name],history))
        for k in paths:
            a,b = DEPTHS[k]
            available = [r[k] for i in cells for r in strata[i][4] if r[k] is not None]
            m = len(available)
            successes = int(x[k].sum()) if n else None
            rates.append(dict(where,path=k,n=n,missing=where['expected']-n,
                successes=successes,percent=successes*100/n if n else None,
                step1=a,step2=b,calls_per_plan=a+b,calls_per_episode=(a+b)*60,calls_total=n*(a+b)*60,
                available_n=m,available_successes=sum(available) if m else None,
                available_percent=sum(available)*100/m if m else None,
                available_missing=where['expected']-m,available_calls_total=m*(a+b)*60))
    return comparisons,rates,picks_digest.hexdigest()

def check_r19a(comparisons):
    raw = (ARCHIVE/'summary.json').read_bytes()
    check(digest(raw)=='46e8f93bb42e560d5284cee58602fa063ae14f3b96fd78d0e870e44da0bf5cea','accepted summary')
    reference = json.loads(raw)
    tasks = {r['task']:r for r in reference['tasks']}
    for row in comparisons:
        where = tasks[row['task']] if row['scope']=='task' else reference['groups'][row['scope']]
        target = where['comparisons']['P42']
        check(row['n']==where['n'] and all(row[k]==target[k] for k in
            ('W','L','both_success','both_failure','net','delta_pp','p_exact')) and
            [row['ci_low_pp'],row['ci_high_pp']]==target['ci95_pp'],row['scope'],row['task'],'B-P replication')

def compute(history_only=False):
    base,info = inputs()
    reference,_,h_picks = tables(list(base.values()),history=True)
    check_r19a(reference)
    files = {RESULTS/'history_contrasts.csv':enc(reference,COLUMNS)}
    if history_only:
        return files,reference[0]
    all_rows,pair_sha = paired_input(base)
    comparison,rates,picks = tables(all_rows)
    n = comparison[0]['n']
    complete = n==1200
    if complete:
        check(h_picks==picks,'historical draws')
        check_r19a([r for r in comparison if r['contrast']=='B-P'])
    files[RESULTS/'contrasts.csv'] = enc(comparison,COLUMNS)
    files[RESULTS/'rates.csv'] = enc(rates,RATE_COLUMNS)
    total = {r['path']:r['available_calls_total'] for r in rates if r['scope']=='overall'}
    new_calls = {k:total[k] for k in ('S','F','D')}
    if complete:
        check(new_calls==dict(S=3240000,F=2808000,D=3456000) and sum(new_calls.values())==9504000,'action budgets')
    summary = dict(info,status='COMPLETE' if complete else 'INCOMPLETE',paired_n=n,expected=1200,
                   paired_sha256=pair_sha,script_sha256=digest(Path(__file__).read_bytes()),
                   file_sha256={f.name:digest(v) for f,v in files.items()},
                   seed=SEED,reps=REPS,draws_sha256=picks,history_draws_sha256=h_picks,
                   sampling='Within-task paired draws from available five-way keys; task name then ID sorted.',
                   history_B_minus_P=reference[0],historical_checks=27,paired_decompositions_checked=n,
                   available_new_calls=new_calls,overall=[r for r in comparison if r['scope']=='overall'],
                   rates=[r for r in rates if r['scope']=='overall'])
    files[W/'checks/stats.json'] = (json.dumps(summary,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    return files,summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history-only',action='store_true',help='Check R19A B-P only')
    p.add_argument('--write',action='store_true',help='Atomically publish under R24')
    a = p.parse_args()
    files,summary = compute(a.history_only)
    for path,blob in files.items():
        if a.write:
            publish(path,blob)
        check(path.read_bytes()==blob,path,'statistics changed')
    print(json.dumps(summary,sort_keys=True,allow_nan=False))

if __name__ == '__main__':
    main()
