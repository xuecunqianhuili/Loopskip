"""Read-only formal pairing and statistics. 'publish' only writes within R22 and never dispatches jobs."""
import argparse
from collections import Counter, defaultdict
import itertools
import math
import re
import runpy

import numpy as np
from common22 import (D, OLD, FRESH, ROUTER, E_SHA, STATS, check, sha, sig, read, signed, put,
                      phase_check, ident, canon)

LIVE = ('Adaptive','Shuffle')
CASES = ('Adaptive','R20','Shuffle','BS2-42')
TIERS = (39,42,45)
KEYS = [f'{i:03d}-{j:03d}' for i in range(24) for j in range(50)]
DEPLOYMENT = D/'plans/deployment.json'
READY = D/'checks/ready.json'
LEDGER = D/'collection/formal'
STATS_FILE = FRESH/'analysis19/stats19.py'
STATS_SHA = '111033301430139196c6ed19a93cc1b5c44287404758e65568585d7920f5d737'
PAIRS_SHA = 'eb9f5f92d7866a47f11e1a1002456449a7d004e2f39eece852876707bc7f2554'


def ready():
    from release22 import verify
    r = read(READY)
    verify(formal=True)
    check(r['status'] == 'READY_FOR_EVAL' and r['deployment'] == sha(DEPLOYMENT), 'R22 not released')
    phase_check()
    check(sha(OLD/'weights/router.pt') == ROUTER and read('checks/budget_reload.json')['status'] == 'PASS',
          'missing clean reload')
    for f,h in read('checks/budget_reload.json')['source'].items():
        check(sha(f) == h, 'changed released artifact '+f)
    return r['deployment']


def admission(token, dev, deployment, *, timing=False):
    check(isinstance(token,str) and re.fullmatch(r'[A-Za-z0-9_.-]+',token), 'invalid device token')
    p = D/'checks/admissions'/(token+'.json')
    import render22
    d = read(p)
    check(render22.passed(dev) and d['render']==sha(render22.receipt(dev)), 'model card rendering')
    phase = 'formal'
    if timing and d.get('phase')=='reload':
        check(read(READY)['evidence'].get(str(p.relative_to(D)))==sha(p), 'unverified reload token')
        phase = 'reload'
    expected = dict(token=token,status='PASS',collection=ident(),phase=phase,uuid=dev['uuid'],device=dev['id'],
                    deployment=deployment, proof=sha('checks/model-deploy.json'))
    check(all(d.get(k) == v for k,v in expected.items()), 'invalid device clearance '+token)
    return sha(p)


def shuffled(key,counts):
    # Independent reconstruction of the R21 eval validator with a stable GR1 episode key.
    import hashlib,json
    payload = json.dumps([21042,key],separators=(',',':')).encode()
    rng = np.random.Generator(np.random.PCG64(int(hashlib.sha256(payload).hexdigest(),16)))
    return rng.permutation(np.repeat([39,42,45],counts))


def controls(a,b):
    """Compare totals with integer arithmetic, including boundary cases."""
    n = sum(a)
    check(n > 0 and sum(b) == n and len(a) == len(b) == 3 and min(*a,*b) >= 0, 'invalid budget counts')
    x,y = (sum(k*c for k,c in zip(TIERS,v)) for v in (a,b))
    gaps = [abs(i-j) for i,j in zip(a,b)]
    mean_ok = 10 * max(abs(x-42*n), abs(y-42*n), abs(x-y)) <= n
    shares_ok = 100 * max(gaps) <= 2 * n
    return dict(mean_gap=abs(x-y)/n, distances_to_42=[abs(x-42*n)/n,abs(y-42*n)/n],
                gaps_pp=[100*d/n for d in gaps], mean_tolerance=0.10, share_tolerance_pp=2.,
                means_within_limit=mean_ok, shares_within_limit=shares_ok, comparable=mean_ok and shares_ok)


def stats(rows):
    check(sha(STATS_FILE) == STATS_SHA,'R19A statistics changed')
    ref = runpy.run_path(str(STATS_FILE))
    seed, draws = ref['SEED'], ref['BOOT']
    check((seed,draws)==(42,20000), 'bootstrap settings')
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    tasks = []
    def summary(items):
        sample = [row for group,_,_ in items for row in group]
        x = np.concatenate([x for _,x,_ in items],axis=1)
        boot = sum(z for _,_,z in items)
        n = len(sample)
        methods,pairs = {},{}
        for i,c in enumerate(CASES):
            counts = [sum(r['counts'][c][j] for r in sample) for j in range(3)]
            requests = sum(counts)
            check(requests == n*60,'budget accounting')
            total = sum(b*k for b,k in zip(TIERS,counts))
            wins = int(x[i].sum())
            methods[c] = dict(n=n,wins=wins,rate=wins/n,ci95=ref['_ci'](boot[i]/n),requests=requests,
                              total_calls=total,mean=total/requests,counts=counts,
                              proportions=[v/requests for v in counts])
            if not i:
                continue
            delta = x[0]-x[i]
            w,l = int((delta>0).sum()),int((delta<0).sum())
            shared = int((x[0]*x[i]).sum())
            check(w-l == int(delta.sum()),'discordant pair count')
            pairs[c] = dict(W=w,L=l,net=w-l,both_success=shared,both_failure=n-w-l-shared,
                            delta_pp=(w-l)*100/n, ci95_pp=ref['_ci']((boot[0]-boot[i])*100./n),
                            **ref['_mcnemar'](w,l))
        limits = controls(*(methods[c]['counts'] for c in LIVE))
        return dict(methods=methods,adaptive_vs=pairs,controls=limits)
    for task,it in itertools.groupby(sorted(rows,key=lambda r:(r['task'],r['ordinal'])),key=lambda r:r['task']):
        sample = list(it)
        check([v['ordinal'] for v in sample] == list(range(50)), 'missing task ordinals')
        group = ref['_strata']('robocasa_gr1','tabletop',task)[0]
        x = np.array([[r['success'][c] for r in sample] for c in CASES], dtype=np.int8)
        idx = rng.integers(50,size=(draws,50),dtype=np.int32)
        boot = np.stack([v[idx].sum(axis=1,dtype=np.int32) for v in x])
        item = (sample,x,boot)
        strata['All'].append(item)
        strata[group].append(item)
        tasks.append(dict(cell=sample[0]['cell'],task=task,group=group,**summary([item])))
    check([len(strata[s]) for s in ('All','Close','Novel')] == [24,6,18],'task strata')
    grouped = {s:summary(items) for s,items in strata.items()}
    main = grouped['All']
    return dict(primary='Adaptive vs R20',matching='Adaptive vs Shuffle',fixed='Adaptive vs BS2-42',
                comparable=main['controls']['comparable'],tiers=list(TIERS),strata=grouped,
                tasks=sorted(tasks,key=lambda x:x['cell']),draws=draws,seed=seed,
                interpretation='Check All controls before a matched-budget claim. Report BS2-42 independently.',
                method='paired within-task bootstrap percentile 95%, shared draws, two-sided exact McNemar')


def fixed_reference(p20):
    """Only the accepted BS2-42 reference is needed from R19A."""
    folder = p20.BASE
    receipt = folder/'closed_loop.acceptance.json'
    old = signed(receipt)
    check(old['campaign']=='gr1_fresh' and old['status']=='ACCEPTED' and old['matched']==1200 and
          old['protocol']==p20.fref(FRESH/'robocasa_gr1/protocol.json'), 'old closure')
    proto = read(old['protocol']['path'])
    layout = proto['layout']
    check(sha(layout['path']) == layout['sha256'], 'R19A layout')
    rows = signed(layout['path'])
    check(len(rows) == 1200, 'layout count')
    folder = folder/'BS2-42'
    acc,ledger = folder/'acceptance.json',folder/'episodes.jsonl'
    check(old['cases']['BS2-42'] == p20.fref(acc), 'unapproved reference')
    rec = read(acc)
    stamp = rec.pop('signature_sha256')
    check(sig(rec) == stamp and rec['method']=='E-BS2-42' and rec['status']=='ACCEPTED' and
          rec['weight_sha256']==E_SHA and rec['weight']['stats_sha256']==STATS and
          rec['episodes']==p20.fref(ledger) and rec['valid']==rec['new']==rec['denominator']==1200,
          'R19A BS2-42 receipt')
    import json
    fixed = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    check(sorted(x['id'] for x in fixed)==KEYS and sum(x['success'] for x in fixed)==rec['successes'],
          'BS2-42 export coverage')
    return {x['id']:x for x in fixed},rows,proto['approved_devices'],sha(receipt)


def ledger():
    release = ready()
    for c in LIVE:
        check(sorted(p.name for p in (LEDGER/c).glob('*.json') if p.is_file() and not p.is_symlink())
              == [k+'.json' for k in KEYS], 'requires both completed 24 x 50 formal exports')
    # Access old formal outcomes only after both complete sets and the deployment seal are present.
    import torch
    import sim22 as sim
    import render22
    from budget22 import Budget
    check(sha(OLD/'src/pairs20.py')==PAIRS_SHA, 'R20 validator changed')
    import pairs20 as p20
    router,noise,identity = p20.preconditions()
    check(identity['weight']==ROUTER, 'R20 final Gate')
    budget = Budget()
    fixed,layout,devices,receipt = fixed_reference(p20)
    rows, parents, tokens = [], [], {}
    text_ids = set()
    for cell in range(24):
        for row in sim.r.roots(cell,'official'):
            k = sim.r.key(row)
            check(k == KEYS[len(rows)], 'wrong key sequence')
            path = p20.FORMAL/(k+'.json')
            parent = p20.signed(path)
            parents.append(sha(path))
            expected = p20.scene_check(parent,k,layout[len(rows)])
            check(all(parent[f] == v for f,v in identity.items()) and parent['seal']==sha(OLD/'checks/seal.json')
                  and parent['route']=='R20' and parent['stage']=='formal' and parent['render_mode']=='fast',
                  'R20 deployment')
            p20.verify_plans(parent,router,noise)
            bs2 = p20.archive_check('BS2-42',fixed[k],expected,parent['plans'][0])
            check(all(p['noise']==noise for p in bs2['plans']), 'BS2-42 noise')
            success = {'R20':parent['success'],'BS2-42':bs2['success']}
            counts = {c:[0,60,0] for c in success}
            hashes = {'R20':parents[-1],'BS2-42':fixed[k]['file_sha256']}
            shared = {}
            for c in LIVE:
                p = sim.file_for(c,row,-1)
                d = p20.signed(p)
                hashes[c] = sha(p)
                check(d['mode']==c and d['split']=='official' and d['t']==-1 and d['deployment']==release
                      and d['hardware']==d['model_device'] and d['hardware'] in devices and d['renderer'] in devices
                      and d['collection']==ident() and render22.passed(d['renderer']) and
                      d['render_receipt']==sha(render22.receipt(d['renderer'])), 'R22 episode identity')
                token = d['token']
                auth = admission(token,d['hardware'],release)
                receipt_doc = read(D/'checks/admissions'/(token+'.json'))
                check(receipt_doc['pid']==d['producer_pid'] and receipt_doc['birth']==d['birth'],'producer identity')
                check(auth == d['admission'] == tokens.setdefault(token,auth), 'GPU approval')
                check(all(d.get(f)==v for f,v in expected.items() if f!='trial_index') and
                      d['ordinal']==expected['trial_index'] and row['initial_id']==d['trial']['initial_id'],
                      'unpaired scene')
                if c=='Shuffle':
                    check(d['deck']==shuffled(k,budget.counts)[:60].tolist(), 'wrong Shuffle stream')
                else:
                    check('deck' not in d, 'unexpected adaptive override')
                trace = p20.signed(sim.tracefile(d['sim_trace']))
                check(sig(trace)==d['sim_trace'],'trace address')
                sim.check_trace(d,trace,row)
                check(all(d['plans'][0][f]==parent['plans'][0][f] for f in
                          ('raw_sha256','image','state','noise','h','gate','u','scores')), 'initial request')
                tiers = Counter()
                for m in d['plans']:
                    text = m['remote_text']
                    uid = (text['instance'],text['request_id'])
                    check(uid not in text_ids, 'repeated formal text request '+c+' '+k)
                    text_ids.add(uid)
                    check(m['prefills']==m['visual_replays']==m['action_executions']==1 and
                          m['eager_calls']+m['graph_replays']==1 and
                          m['execution']==('cuda_graph' if m['graph_replays'] else 'eager') and
                          m['physical_calls']==m['calls']==m['budget']
                          and m['g']==m['gate'] and m['noise']==noise and m['eta']==budget.eta and
                          m['U']==list(sim.PATHS[m['u']]), 'request accounting')
                    h = torch.tensor([m['h']],dtype=torch.float32)
                    g = torch.tensor([m['gate']],dtype=torch.float32)
                    check(router.gate[2](h).item()==m['gate'], 'R20 Gate drift')
                    values = budget.score(h,g)
                    check(all(m[name] == value.item() for name,value in
                              zip(('q39','q42','q45','adaptive'),values)), 'score or choice drift')
                    tiers[m['calls']] += 1
                counts[c] = [tiers[b] for b in TIERS]
                success[c] = d['success']
                for label,ref in (('R20',parent),('BS2-42',bs2)):
                    n=0
                    for j,m in enumerate(d['plans']):
                        q=ref['plans'][j]
                        if m['route'] != (1 if label=='BS2-42' else q['route']):
                            break
                        check(all(m[f]==q[f] for f in ('raw_sha256','image','state','action','chunk')) and
                              d['commands'][12*j:12*j+12]==ref['commands'][12*j:12*j+12], 'matched prefix drift')
                        n += 1
                    check(n<60 or success[c]==success[label], 'identical trajectory result drift')
                    shared[c+'-'+label] = n
            rows.append(dict(id=k,task=row['task'],ordinal=row['ordinal'],cell=cell,
                             pairing_key=expected['pairing_key'],scene_digest=expected['scene_digest'],
                             success=success,counts=counts,hashes=hashes,shared_prefix_plans=shared))
        print('verified',len(rows),'matched episodes',flush=True)
    check(len(rows)==len({r['pairing_key'] for r in rows})==1200,'paired denominator')
    check(len(text_ids)==2*1200*60, 'formal text request coverage')
    prior = read(OLD/'checks/pairs.json')
    check(prior['status']=='PASS' and sig(parents)==prior['evidence']['formal_file_hashes'], 'R20 ledger drift')
    check(release==ready(),'release drift')
    return rows,dict(deployment=release,admissions=tokens,
                     unique_text_requests=len(text_ids),text_requests_sha256=sig(sorted(text_ids)),r20=sha(OLD/'checks/pairs.json'),r19a=receipt,
                     stats=STATS_SHA,validator=PAIRS_SHA,analysis=sha(__file__))


def publish(write):
    rows,proof = ledger()
    summary = stats(rows)
    summary['source'] = proof
    summary['ledger'] = sig(rows)
    items = {'results/formal_episodes.jsonl':''.join(canon(x)+'\n' for x in rows),
             'results/formal.json':canon(summary)+'\n'}
    for f,content in items.items():
        if write:
            put(f,content,True)
        check((D/f).read_bytes()==content.encode(),'analysis mismatch '+f)
    print(canon(summary['strata']['All']))


def selftest():
    from budget22 import deck
    for key in ('000-000','023-049'):
        for counts in ((0,10000,0),(3334,3333,3333),(220,9560,220)):
            assert np.array_equal(shuffled(key,counts),deck(key,counts))
    data = []
    for i in range(24):
        name = ('PosttrainPnPNovelFromPlateToX' if i>=6 else 'PnPXClose')+str(i)
        for j in range(50):
            data.append(dict(cell=i,ordinal=j,task=name,success=dict(zip(CASES,[j<25,j<24,j>=25,j<25])),
                             counts={c:([15,30,15] if c in LIVE else [0,60,0]) for c in CASES}))
    obj = stats(data)
    test = obj['strata']['All']['adaptive_vs']
    assert test['R20']['W']==24 and test['R20']['L']==0 and math.isclose(test['R20']['p_exact'],2**-23,rel_tol=1.e-12)
    assert test['Shuffle']['W']==test['Shuffle']['L']==600 and test['Shuffle']['p_exact']==1.
    assert test['BS2-42']['ci95_pp']==[0.,0.] and test['BS2-42']['p_exact']==1.
    assert obj['comparable'] and obj['strata']['Close']['methods']['R20']['n']==300
    assert controls([100,400,100],[88,412,100])['comparable']
    assert not controls([100,400,100],[87,413,100])['comparable']
    assert controls([100,380,120],[110,380,110])['means_within_limit']
    assert not controls([100,380,120],[111,380,109])['means_within_limit']
    print('PASS CPU synthetic pairs, exact McNemar, fixed-task bootstrap, Close/Novel, strict budget tolerances')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('selftest','publish','verify'))
    arg = parser.parse_args().action
    if arg=='selftest':
        selftest()
    else:
        publish(arg=='publish')
