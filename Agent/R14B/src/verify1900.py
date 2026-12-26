"""Add a scoped acceptance receipt without mutating the original signed plan."""
from edition1900 import *
import subprocess,sys
def verify():
    s=read(C/'rev_stats.json')
    x=read(C/'closed_1900.json',{})
    if x.get('rev_stats_sha256')!=digest(C/'rev_stats.json') or x.get('audit_sha256')!=digest(D/'src/audit1900.py'):
        subprocess.run([sys.executable,'src/audit1900.py'],check=True)
        x=read(C/'closed_1900.json')
    assert s['status']==x['status']=='PASS'
    assert x['cases']==s['cases'] and x['audit_sha256']==digest(D/'src/audit1900.py')
    assert x['rev_stats_sha256']==digest(C/'rev_stats.json')
    assert x['paired_sha256']==digest(R/'paired_1900.csv')
    assert x['role']=='exploratory' and x['per_task_n']==50
    assert not (C/'acceptance.json').exists()
    for line in (A/'update_1900.sha256').read_text().splitlines():
        h,f=line.split()
        assert digest(D/f)==h
    assert digest(A/'frozen.json')==scope['original']==x['frozen_sha256']
    frozen=read(A/'frozen.json')
    for name,h in frozen['versions'].items():assert digest(D/name)==h
    for k in scope['defer']:
        assert not (R/k/'spec.json').exists() and not (D/'recordings'/k).exists() and not (C/'repeat'/k).exists()
    for k in ('P90-B','U90','P90'):
        physical=collections.Counter((slot-3)%6+1 for slots in plans[k]['steps_slots'] for slot in slots if 3<=slot<=26)
        assert physical=={i:10 for i in range(1,7)}
        assert plans[k]['N']==5 and plans[k]['action_blocks']==90
    gate=read(C/'step0.json')
    assert gate['model']==frozen['sha256'] and gate['status']=='PASS'
    assert all(digest(Path(k))==h for k,h in gate['code'].items())
    assert digest(C/'step0.npz')==gate['samples']
    for c in C.glob('path_gpu*.json'):
        card=read(c)
        assert card['status']=='PASS' and card['anchor']==digest(C/'step0.json')
        assert card['traces']==gate['traces'] and card['inputs']==gate['inputs']
    cases=set(x['cases'])
    assert cases<=set(order) and cases>=set(['F150','F60','F36','L30'])
    assert len(cases)*40==x['per_task_rows'] and len(cases)*2000==x['episodes']
    for k in cases:
        if k in frozen['references']:
            assert read(C/f'rev_archive_{k}.json')['episodes']==2000
            r=read(C/f'replay_{k}.json')
            assert len(r['evidence'])==8 and r['status']=='PASS'
        else:
            m=read(R/k/'run.json')
            assert m['signature_sha256']==frozen['signatures'][k] and m['episodes']==2000
            c=read(C/f'repeat_{k}.json')
            assert c['status']=='PASS' and c['differences']==0 and c['excluded']==64
    bname='bench.json' if (C/'bench.json').exists() else 'bench_b1.json'
    b=read(C/bname)
    assert b['status']=='PASS' and b['model']==frozen['sha256'] and b['noise']==gate['noise']
    assert digest(A/'b1_inputs.json')==b['manifest_sha256'] and b['warmup_minimum']>=20
    assert b['b1_rounds']==120 and all(digest(R/k)==h for k,h in b['files'].items())
    workloads={k:0 for k in order}
    for k in order:
        vals=[z for z in data('b1_rounds') if z['case']==k]
        assert sorted(int(r['round']) for r in vals)==list(range(120))
        workloads[k]=len(vals)
    if bname=='bench.json':
        assert b['instrumentation_agreement'] and b['profile_B1_rounds']==120 and b['profile_B4_rounds']==48
    incidents=data('infrastructure')
    assert all(r['resolution']!='uncommitted' for r in incidents if r['case'] in cases)
    signed=set(order)==cases and bname=='bench.json'
    if signed:assert not x['missing'] and x['paired_rows']==4*46
    out=dict(status='PASS' if signed else 'PARTIAL',scope='R14B_1900',cases=x['cases'],old_matrix_complete=False,
        planned_groups=order,paused=scope['defer'],old_primary='not executed',tests='exploratory',
        scoped_closed='PASS',audit=digest(C/'closed_1900.json'),episodes=x['episodes'],waves=x['waves'],task_rows=x['per_task_rows'],
        excluded_new_repeats=64*len(cases-set(frozen['references'])),B1=workloads,timing_receipt=digest(C/bname),
        B1_modules=b.get('profile_B1_rounds'),B4_modules=b.get('profile_B4_rounds'),comparisons=x['contrasts'],awaiting=x['missing'],
        code=digest(Path(__file__)),plan=digest(A/'update_1900.sha256'),reviewed_incidents=len(incidents))
    write(C/'acceptance_1900.json',out)
    print(bj(),out['status'],out['cases'],out['task_rows'],flush=True)
    return out
if __name__=='__main__':verify()
