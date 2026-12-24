from proto14 import *
def gate(m):
    case=m['case']
    proof=[]
    sets=[set() for _ in range(3)]
    for i,w in enumerate(REPEATS):
        a,b=[checked(m,stage,w) for stage in ('repeatA','repeatB')]
        assert comparable(a['rows'])==comparable(b['rows'])
        for j,x in ((i//4,a),(2,b)):
            sets[j].add(x['execution']['worker_pid'])
            sets[j].update(x['execution']['clients'])
        proof.append(dict(wave=w,sha256=comparable(a['rows']),files=[digest(target(case,s,w)) for s in ('repeatA','repeatB')],
            early=any(r['success'] and r['steps']<MAX_STEPS[r['suite']] for r in a['rows']),
            padding=any(len(v)<4 for r in a['rows'] for v in r['active_slots'])))
    assert all(not sets[i]&sets[j] for i,j in ((0,1),(1,2),(0,2)))
    assert all(any(x[k] for x in proof) for k in ('early','padding'))
    atomic(CHECK/f'repeat_{case}.json',dict(status='PASS',spec=m,differences=0,excluded=64,
        restart_after=REPEATS[:4],independent_pids=[sorted(x) for x in sets],waves=proof))
def publish(m):
    case=m['case']
    folder=RES/case
    gate(m)
    proof={v['wave']:v for v in read(CHECK/f'repeat_{case}.json')['waves']}
    seen=set()
    payload=bytearray()
    peaks=[]
    for w in range(500):
        entry=checked(m,'formal',w)
        peaks.append(entry['reserved_GiB'])
        if w in proof:assert comparable(entry['rows'])==proof[w]['sha256']
        for r in entry['rows']:
            assert key(r) not in seen
            seen.add(key(r))
            payload.extend((json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode())
    assert len(seen)==2000
    path=folder/'episodes.jsonl'
    atomic(path,bytes(payload),raw=True)
    sessions=sorted((LOGS/case/'formal').glob('*/session.json'))
    records=[read(f) for f in sessions]
    net=sum(s['net_s'] for s in records)
    wall=records[-1]['last']-records[0]['start']
    assert wall>=net>0
    atomic(folder/'run.json',dict(m,episodes=2000,waves=500,peak_reserved_GiB=max(peaks),net_execution_s=net,
       full_elapsed_s=wall,wait_s=sum(s['wait_s'] for s in records),interruption_s=wall-net,
       episodes_per_hour=7200000/net,episodes_sha256=digest(path),sessions={str(s.relative_to(D)):digest(s) for s in sessions}))
    print(now(),case,'complete',net,wall)
