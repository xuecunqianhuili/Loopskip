"""Append only explicitly comparable cases to the diagnostic index; keep scopes separate."""
import csv,json
from pathlib import Path
from bench_query import root,native
R=root.parents[1]
def make():
    with (R/'raw/original_pairs.csv').open() as f: old=list(csv.DictReader(f))
    rows=[]
    for tag,ref in [('B2','B1'),('B1warm','B1'),('B2','B1warm'),('B1','Joint')]:
        plan,_,_,items,err=native(root/tag)
        assert not err
        for i,e in items.items():
            m=e['metrics']
            suite=plan['jobs'][i]['suite']
            if ref=='Joint':
                if suite!='libero_spatial':continue
                other=next(r for r in old if r['suite']==suite and int(r['task'])==0 and int(r['initial_id'])==0)
                h,success,n,rid=other['initial_state_sha256'],other['status']=='success',other['steps'],other['eval_id']
            else:
                base,_,_,refs,_=native(root/ref)
                h=refs[i]['metrics']['initial_state_sha256']
                success,n,rid=refs[i]['metrics']['success'],refs[i]['steps'],base['eval_id']
            assert h==m['initial_state_sha256']
            steps=[json.loads(s) for s in (root/tag/(suite+'_task00.jsonl')).read_text().splitlines()]
            grip=[s['action'][6] for s in steps]
            rows.append(dict(scope='R01_throughput' if ref!='Joint' else 'diagnostic_different_runtime',tag=tag,suite=suite,task=0,initial_id=0,
             initial_state_sha256=h,eval_id=plan['eval_id'],status=e['status'],steps=e['steps'],action_sha256=m['action_sha256'],
             first_close=next((j for j,x in enumerate(grip) if x>0),None),grip_switches=sum(a!=b for a,b in zip(grip,grip[1:])),
             z_at_40=steps[40]['state'][2],joint_gap_at_56=steps[56]['state'][6]-steps[56]['state'][7],reference=ref,
             reference_eval_id=rid,reference_success=success,reference_steps=n))
    return old+rows
if __name__=='__main__':
    import io
    rows=make();stream=io.StringIO()
    wr=csv.DictWriter(stream,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    path=R/'paired_failures.csv'
    if path.read_bytes()==(R/'raw/original_pairs.csv').read_bytes():
        with path.open('ab') as f:
            assert stream.getvalue().encode().startswith(path.read_bytes())
            f.write(stream.getvalue().encode()[path.stat().st_size:])
    assert path.read_bytes()==stream.getvalue().encode()
    print(len(rows),'comparison rows; scopes must not be pooled')
