"""Synthetic checks at the declared denominators. All sample outputs are temporary."""
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import stats19 as s

HERE = Path(__file__).resolve().parent
CHECKS = []


def confirm(ok, name):
    if not ok:
        raise AssertionError(name)
    CHECKS.append(name)


def bad(fn, name):
    try:
        fn()
    except ValueError:
        CHECKS.append(name)
        return
    raise AssertionError(name)


def fixtures(domain):
    if domain == 'robotwin':
        strata = [(mode, f'task{j}') for mode in ('clean', 'randomized') for j in range(50)]
    if domain == 'robocasa_gr1':
        tasks = [f'PnPToy{i}ToCaseClose' for i in range(6)]
        tasks += [f'PosttrainPnPNovelFrom{source}ToDest{i}SplitA'
                  for source, count in s.GR1_NOVEL.items() for i in range(count)]
        strata = [('tabletop', task) for task in tasks]
    cases = {c: [] for c in s.CASES}
    count = 2 if domain == 'robotwin' else 50
    for j, (m, t) in enumerate(strata):
        for i in range(count):
            key = f"{j}-{i}"
            for c in s.CASES:
                # Each stratum alternates between all positive and all negative
                # paired differences. A non-stratified bootstrap would vary.
                y = [j % 2 == 0, False, j % 2 == 1, j % 2 == 0][s.CASES.index(c)]
                cases[c].append(dict(id=key, pairing_key=hashlib.sha256(key.encode()).hexdigest(),
                                     task=t, mode=m, success=y))
    cases["P42"].reverse()
    return cases


def timed(n, mult=1):
    return [{c: dict(total_ms=(100 + i) * mult * (j + 1),
                     modules_ms=dict(visual=1.0 * i, action=0 if j == 1 else float(j + 1)))
             for j, c in enumerate(s.CASES)} for i in range(n)]


def test(domain, root):
    out = root/domain
    cases = fixtures(domain)
    answer = s.summarize(domain, cases, out)
    comp = answer["overall"]["comparisons"]
    n = s.N[domain]
    confirm(answer["status"] == "COMPLETE" and answer['coverage']['matched'] == n, domain+' coverage')
    confirm(comp['P42']['W'] == comp['P42']['L'] == n//2 and comp['U36']['net'] == n//2, domain+' signed counts')
    if domain == 'robotwin':
        # The two modes perfectly co-vary across tasks. Independent mode draws
        # would underestimate this interval. Per-cell draws would give [0, 0].
        idx=np.random.default_rng(42).integers(50,size=(20000,50),dtype=np.int32)
        evens=np.array([i%2==0 for i in sorted(range(50),key=lambda i:f'task{i}')])
        frac=evens[idx].mean(axis=1)
        expected=np.percentile(100*(frac*2-1),[2.5,97.5])
        confirm(np.allclose(comp['P42']['ci95_pp'],expected) and expected[0]<0<expected[1], 'Dev200 whole-task draws')
        confirm(np.allclose(comp['U36']['ci95_pp'],np.percentile(100*frac,[2.5,97.5])),'Dev200 shared contrast draws')
        for mode in ('clean','randomized'):
            confirm(np.allclose(answer['groups'][mode]['comparisons']['P42']['ci95_pp'],expected), mode+' same resampling')
        opposite=fixtures(domain)
        for seq in opposite.values():
            for r in seq:
                if r['mode']=='randomized':r['success']=not r['success']
        rev=s.summarize(domain,opposite,root/'opposite')
        confirm(rev['overall']['comparisons']['P42']['ci95_pp']==[0,0],'Dev200 opposite mode cancellation')
    else:
        confirm(comp['P42']['ci95_pp']==[0,0] and comp['U36']['ci95_pp']==[50,50], 'GR1 task strata')
    confirm(comp['F60']['p_exact'] == comp['P42']['p_exact'] == 1, domain+' ties')
    confirm((out/'paired.jsonl').read_bytes().count(b'\n') == n, domain+' paired lines')
    confirm(answer == json.loads((out/'summary.json').read_bytes()), domain+' result serialization')
    confirm(json.loads((out/'summary.json').read_bytes())['paired_sha256'] ==
            hashlib.sha256((out/'paired.jsonl').read_bytes()).hexdigest(), domain+' pairing digest')
    section = {'robotwin': 'clean', 'robocasa_gr1': 'Novel'}[domain]
    confirm(answer['groups'][section]['n'] == {'robotwin':100,'robocasa_gr1':900}[domain], domain+' split')
    if domain=='robotwin':
        confirm(answer['benchmark']=='RoboTwin-Dev200' and not answer['official_full'] and n==200, 'Dev200 scope')
        confirm(len(answer['tasks'])==100 and {r['n'] for r in answer['tasks']}=={2}, 'Dev200 unique cells')
        confirm({g: answer['groups'][g]['n'] for g in answer['groups']}==
                {'overall':200,'clean':100,'randomized':100}, 'Dev200 both denominators')
        for mode in ('clean','randomized'):
            c=answer['groups'][mode]['comparisons']['P42']
            confirm(c['W']==c['L']==50 and c['p_exact']==1,mode+' paired contrasts')
        md=(out/'summary.md').read_text()
        confirm('RoboTwin-Dev200' in md and '独立泛化' in md and '全量' not in md, 'dev scope in Markdown')
        duplicate=fixtures(domain)
        duplicate['F60'][1]['pairing_key']=duplicate['F60'][0]['pairing_key']
        bad(lambda:s.summarize(domain,duplicate,out),'Dev200 repeated scene rejection')
        wrong=fixtures(domain)
        for seq in wrong.values():
            next(x for x in seq if x['id']=='1-0')['mode']='randomized'
        bad(lambda:s.summarize(domain,wrong,out),'Dev200 unequal cell sizes')
        wrong=fixtures(domain)
        for seq in wrong.values():
            for x in seq:
                if x['task']=='task1' and x['mode']=='randomized':
                    x['task']='task50'
        bad(lambda:s.summarize(domain,wrong,out),'Dev200 inconsistent task sets')
    cases['U36'][0]['pairing_key'] = 'mismatch'
    mismatch = s.summarize(domain, cases, root/'gaps'/domain)
    confirm(mismatch['status'] == 'UNPAIRED' and mismatch['coverage']['matched'] == n-1
            and not (root/'gaps'/domain/'summary.md').exists(), domain+' unpaired suppression')
    cases['U36'].pop(0)
    confirm(s.summarize(domain, cases, root/'gaps'/domain)['status']=='INCOMPLETE', domain+' incomplete suppression')
    cases['U36'].append(cases['U36'][0])
    bad(lambda:s.summarize(domain,cases,out),domain+' duplicate refusal')
    if domain=='robotwin':
        inputs=[dict(index=i,input_id=f'fixture{i}',task=f'task{i%50}',mode='clean' if i<50 else 'randomized')
                for i in range(100)]
    else:
        inputs=[dict(index=i,input_id=f'fixture{i}',task=f'task{i//5}',mode='tabletop') for i in range(120)]
    groups=timed(len(inputs))
    s._save(out/'inputs.json',inputs)
    result = s.timing(domain, groups, out)
    comp = result['overall']['comparisons']
    confirm(np.allclose(comp['P42']['ci95_speedup'],[0.75,0.75],rtol=1e-14,atol=0) and comp['P42']['saving_pct'] < 0,domain+' B1 ratios')
    confirm(result['modules']['action']['comparisons']['U36']['target_over_reference'] is None,domain+' zero denominator')
    confirm(json.loads((out/'timing.json').read_bytes()) == result,domain+' timing serialization')
    if domain=='robotwin':
        confirm(result['input_coverage_verified'] and result['b1_per_mode']=={'clean':50,'randomized':50},
                'Dev200 B1 input coverage')
        confirm(result['inputs_sha256']==hashlib.sha256((out/'inputs.json').read_bytes()).hexdigest(),
                'Dev200 B1 input digest')
        bad(lambda:s.timing(domain,groups+groups[:1],out),'Dev200 extra timing')
        s._save(out/'inputs.json',[dict(inputs[0],task='task1'),*inputs[1:]])
        bad(lambda:s.timing(domain,groups,out),'Dev200 B1 repeated task')
        s._save(out/'inputs.json',[dict(inputs[0],input_id='fixture1'),*inputs[1:]])
        bad(lambda:s.timing(domain,groups,out),'Dev200 B1 repeated input ID')
        s._save(out/'inputs.json',inputs)
        order=np.array(sorted(range(50),key=lambda i:f'task{i}'))
        draws=np.random.default_rng(42).integers(50,size=(20000,50),dtype=np.int32)
        boot=(125+order[draws]).mean(axis=1)
    else:
        order=np.array(sorted(range(24),key=lambda i:f'task{i}'))
        draws=np.random.default_rng(42).integers(5,size=(20000,24,5),dtype=np.int32)
        boot=(100+5*order[None,:,None]+draws).mean(axis=(1,2))
        s._save(out/'inputs.json',[dict(inputs[0],mode='other'),*inputs[1:]])
        bad(lambda:s.timing(domain,groups,out),'GR1 bad mode')
        s._save(out/'inputs.json',inputs)
    confirm(np.allclose(np.percentile(boot,[2.5,97.5]),comp['P42']['ci95_delta_ms']),domain+' paired timing draws')
    for j,c in enumerate(s.CASES):
        rel=result['overall']['relative_to_F60'][c]
        confirm(rel['speedup']==1/(j+1) and np.allclose(rel['ci95_speedup'],[1/(j+1)]*2),domain+' speedup '+c)
        confirm(rel['delta_ms']==j*(100+(len(groups)-1)*.5),domain+' vs F60 '+c)
    bad(lambda:s.timing(domain,groups[:-1],out),domain+' short timing')
    groups[0]['F60']['total_ms'] = float('nan')
    bad(lambda:s.timing(domain,groups,out),domain+' nonfinite timing')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        for name in s.DOMAINS:
            test(name, Path(temp))
            print('passed',name,flush=True)
        confirm(s._mcnemar(1,9)['p_exact']==0.021484375,'exact asymmetric binomial probability')
        confirm(s._mcnemar(0,0)['p_exact']==1,'no discordance')
        confirm(s._mcnemar(5000,0)['p_exact'] is None and 'e-' in s._mcnemar(5000,0)['p_text'],'small tail formatting')
        # A noisy within-stratum difference must match a reference draw by draw.
        rows=[{'success': {'F60':True,'U36':False,'P42':i%3==1,'BS2-42':i%2==0}} for i in range(50)]
        x,counts=s._draw_counts(rows,np.random.default_rng(42))
        idx=np.random.default_rng(42).integers(50,size=(20000,50),dtype=np.int32)
        ref=(x[-1]-x[2])[idx].sum(axis=1)
        confirm(np.array_equal(ref,counts[-1]-counts[2]),'individual paired resample equivalence')
    s._save(HERE/'synthetic_checks.json',dict(status='PASS',synthetic=True,scored_episodes=0,checks=CHECKS,
        code_sha256=hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(len(CHECKS),'synthetic assertions passed')
