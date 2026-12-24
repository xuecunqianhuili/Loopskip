"""Rehash executed controls from SQLite for every new formal episode, independent of report generation."""
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
def read(p):
    return json.loads(p.read_text())

rows = list(csv.DictReader((root/'per_episode_pairing.csv').open()))
by_id = {(q['suite'],int(q['task_id']),int(q['init_state'])):q for q in rows}
assert len(rows)==len(by_id)==2000
result = {}
paths = set()
for label in ('P1_N2','P1_N5','P1_N6','P2_N2','P2_N5'):
    counters = Counter()
    hashes = []
    plan = read(root/'plans'/f'{label}.json')
    for job in plan['jobs']:
        suite,task=job['suite'],job['task']
        js = read(root/'results'/label/suite/f'task{task:02d}.json')
        assert js['plan_id']==plan['id'] and js['errors']==0 and len(js['episodes'])==50
        db = Path(js['recording'])
        assert db not in paths
        paths.add(db)
        counters['databases']+=1
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
            assert con.execute('pragma quick_check').fetchall()==[('ok',)]
            count=0
            for ep in js['episodes']:
                z = by_id[suite,task,ep['episode']]
                assert ep['initial_state_sha256']==z['stabilized_state_hash']==z[label+'_hash']
                assert ep['steps']==int(z[label+'_steps']) and int(ep['success'])==int(z[label+'_win'])
                data=con.execute('select step_id,fields from step_rows where eid=? order by step_id',(ep['eid'],)).fetchall()
                assert [i for i,_ in data]==list(range(data[0][0],data[0][0]+ep['steps']))
                x=np.asarray([json.loads(rec)['action'] for _,rec in data],dtype='<f4')
                assert x.shape==(ep['steps'],7) and np.isfinite(x).all()
                sha=hashlib.sha256(x.tobytes()).hexdigest()
                assert sha==ep['action_sha256']
                hashes.append(sha)
                count+=len(x)
                counters['successes']+=int(ep['success'])
                counters['episodes']+=1
                if not ep['success']:
                    assert ep['steps']==job['limit']
                    counters['timeouts']+=1
            assert con.execute('select count(*) from step_rows').fetchone()[0]==count
            counters['control_steps']+=count
    assert counters['episodes']==2000 and counters['databases']==40
    assert counters['successes']==read(root/'results'/label/'summary.json')['successes']
    result[label]=dict(counters,plan_id=plan['id'],sha256_sequence=hashlib.sha256(''.join(hashes).encode('ascii')).hexdigest())
    print(label,counters,flush=True)
assert len(paths)==200
f=root/'review'/'executed_action_checks.json'
if f.exists():
    assert read(f)==result
else:
    f.write_text(json.dumps(result,indent=2)+'\n')
print('PASS',sum(s['control_steps'] for s in result.values()),'control steps')
