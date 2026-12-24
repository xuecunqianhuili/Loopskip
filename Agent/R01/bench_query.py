"""Read only the native R01 work_queue. Safe while running."""
from pathlib import Path
import json,sqlite3,sys
root=Path(__file__).resolve().parent/'raw'/'bench'

def native(directory):
    plan=json.loads((directory/'plan.json').read_text())
    name=plan['eval_id']
    path=directory/('recording-'+name+'.sqlite')
    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    con.row_factory=sqlite3.Row
    con.execute('BEGIN')
    assert con.execute('select eval_id from run_metadata').fetchone()[0]==name
    items=[dict(r) for r in con.execute('select * from work_queue order by item')]
    assert len(items)==len(plan['jobs'])
    assert all(r['task_idx']==r['item']==i and r['eval_id'].startswith(name+'-') for i,r in enumerate(items))
    rows={}; errors=[]
    for r in con.execute('select rowid,* from episode_results order by rowid'):
        r=dict(r)
        idx=json.loads(r['context'])['task_idx']
        assert r['task_name']==plan['jobs'][idx]['name'] and r['episode_id']==0
        if r['status']=='error' or r['failure_reason']:
            errors.append(r)
            assert idx not in rows
            continue
        assert r['status'] in ('success','fail')
        assert idx not in rows, 'Duplicate completed task'
        r['metrics']=json.loads(r['metrics'])
        assert r['metrics']['success'] is (r['status']=='success')
        assert r['steps']>0 and r['metrics']['initial_state_sha256']
        n=con.execute('select count(*) from step_rows where sid=? and eid=?',(r['sid'],r['eid'])).fetchone()[0]
        assert n==r['steps']
        rows[idx]=r
    con.close()
    return plan,path,items,rows,errors

if __name__=='__main__':
    for name in sys.argv[1:]:
        plan,path,items,rows,errors=native(root/name)
        print(name,plan['eval_id'],len(rows),'valid',len(errors),'errors',len(items)-len(rows),'missing')
        for i,item in enumerate(items):
            print(i,plan['jobs'][i]['name'],item['done'],rows.get(i,{}).get('status'),rows.get(i,{}).get('steps'))
