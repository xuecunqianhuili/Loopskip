"""Cross-check the independent reconstruction, statistical tables, gate evidence and same-round timings."""
from report_c import *
import math
def main():
    verify()
    au=read(CHECK/'audit_c.json')
    st=read(CHECK/'stats.json')
    timeproof=read(CHECK/'bench/all.json')
    base=read(CHECK/'baseline.json')
    assert au['status']==st['status']==timeproof['status']==base['status']=='PASS'
    assert au['episodes']==st['episodes']==4000 and au['waves']==st['waves']==1000
    assert au['excluded']==128 and st['complete'] and st['cases']==GROUPS
    assert base['episodes']==8000 and base['matched_keys']==2000
    assert [(base['groups'][c]['success'],base['groups'][c]['Long']) for c in ARCHIVE]==[(1927,461),(1938,476),(1941,472),(1937,475)]
    assert set(k.name for k in (D/'recordings').iterdir())==set(GROUPS)
    assert timeproof['cases']==6 and timeproof['requests']==720 and timeproof['warmup_minimum']==20
    assert timeproof['b1_rounds']==timeproof['profile_B1_rounds']==120 and timeproof['profile_B4_rounds']==48
    for k,h in timeproof['files'].items():assert digest(RES/'bench'/k)==h
    for k,h in st['tables'].items():assert digest(RES/(k+'.csv'))==h
    summary={r['case']:r for r in rows(RES/'summary.csv')}
    assert set(summary)==set(GROUPS)
    tasks=rows(RES/'per_task_time.csv')
    assert len(tasks)==80 and len({(q['case'],q['suite'],q['task_id']) for q in tasks})==80
    for q in tasks:
        assert int(q['episodes'])==50==int(q['success'])+int(q['failure'])
        assert int(q['success_n'])==int(q['success']) and int(q['timeouts'])==int(q['failure'])
    for c in GROUPS:
        q=summary[c]
        a=au['groups'][c]
        assert a['status']=='PASS' and a['unique_keys']==2000 and a['selftest']['differences']==0
        assert a['success']==int(q['success'])==sum(int(z['success']) for z in tasks if z['case']==c)
        assert a['timeouts']==int(q['timeouts'])
        assert a['signature']==read(PL/'frozen.json')['signatures'][c]
        for k,l in zip(['libero_spatial','libero_object','libero_goal','libero_10'],['Spatial','Object','Goal','Long']):
            assert int(q[l])==a['suite_success'][k]==sum(int(z['success']) for z in tasks if z['case']==c and z['suite']==k)
        for k in ('episode_mean_s','episode_p95_s','planning_mean_s','request_mean_ms','batches','requests','padding_slots','padding_fraction','peak_reserved_GiB'):
            assert math.isclose(a['timing'][k],float(q[k]),abs_tol=1.e-9),k
    assert st['paired']['keys']==2000
    assert st['paired']['contrasts']==[[A,'P90-B'],[B,'P42'],[A,'F150'],[B,'F60']]
    pairs=rows(RES/'paired.csv')
    for l,r in st['paired']['contrasts']:
        for name,n in [('all',2000),('Long',500)]:
            z,=[p for p in pairs if p['left']==l and p['right']==r and p['scope']==name]
            m='success' if name=='all' else 'Long'
            assert int(z['n'])==n and int(z['net'])==int(z['W'])-int(z['L'])==int(summary[l][m])-base['groups'][r][m]
    assert not busy('bench') and not any(busy(c) for c in GROUPS)
    files=['src/'+p.name for p in sorted((D/'src').glob('*.py'))]+['env.sh','reproduce_commands.sh','plans/frozen.json',
        'checks/actual_trace.json','checks/baseline.json','checks/audit_c.json','checks/stats.json','checks/bench/all.json']
    cutoff=read(CHECK/'cutoff.json')
    old=read(RES/'at2200/committed.json')
    assert digest(RES/'at2200/committed.json')==cutoff['committed']
    assert digest(D/'RETURN_2200.md')==cutoff['sha256'] and digest(RT/'snapshot_2200.json')==cutoff['snapshot']
    assert old['signatures']==read(PL/'frozen.json')['signatures']
    assert cutoff['formal_waves']=={k:len(v) for k,v in old['hashes'].items()}
    assert sum(cutoff['formal_waves'].values())*4+cutoff['remaining']==4000
    for c in GROUPS:
        for w,h in old['hashes'][c].items():
            assert read(target(c,'formal',int(w)))['sha256']==h
    assert digest(CHECK/'baseline.json')==st['baseline_sha256']
    files+=['checks/cutoff.json','RETURN_2200.md','results/at2200/committed.json']
    stamp={k:digest(D/k) for k in files}
    result=dict(status='PASS',task='R14C',beijing=bj(),waves=1000,episodes=4000,excluded=128,task_rows=80,
                groups=GROUPS,summary=summary,comparisons=st['paired']['contrasts'],b1_and_profile_devices=timeproof['uuid'],
                closed_loop_uuids=sorted(set().union(*(set(g['physical_waves']) for g in au['groups'].values()))),cutoff=cutoff,
                code_and_evidence=stamp,sha256=canonical(stamp),signatures=read(PL/'frozen.json')['signatures'])
    write(CHECK/'acceptance.json',result)
    update()
    print('R14C PASS',result['sha256'])
if __name__=='__main__':main()
