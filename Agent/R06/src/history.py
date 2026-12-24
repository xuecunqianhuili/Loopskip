"""Read-only audit of the three pre-existing baselines."""
from common import *
from evaluate import rows

SOURCES={'B0_N2': B0N2, 'B0_N5': PREVIOUS/'results/B0_N5', 'R05 C': R05/'results/C'}

def old(label):
    root=SOURCES[label]
    out={}; successes={}; sqlite_count=0
    agg=read(root/'summary.json')
    for s in SUITES:
        wins=[]
        for i in range(10):
            off=label=='B0_N2'
            p=root/s/(f'task{i}.json' if off else f'task{i:02d}.json')
            obj=read(p)
            assert obj['suite']==s and obj.get('task_id',obj.get('task'))==i
            assert obj['trials']==50 and [x['episode'] for x in obj['episodes']]==list(range(50))
            if not off:
                db,=(root.parents[1]/'recordings'/root.name/s/f'task{i:02d}').glob('recording-*.sqlite')
                rec,err=rows(db)
                assert len(rec)==50 and not err
                sqlite_count+=1
            count=0
            for j,e in enumerate(obj['episodes']):
                h=e['initial_state_sha256']
                assert len(bytes.fromhex(h))==32
                if not off:
                    r=rec[j]; m=json.loads(r['metrics'])
                    assert (m['success'],r['steps'],m['initial_state_sha256'],m['action_sha256'])==(e['success'],e['steps'],h,e['action_sha256'])
                count+=int(e['success'])
                out[s,i,j]=dict(win=int(e['success']),hash=h,steps=e['steps'],sha=e['action_sha256'],eid=None if off else r['eid'],db=None if off else str(db))
            assert count==obj['successes']
            wins.append(count)
        successes[s]=dict(trials=500,successes=sum(wins),per_task=wins)
        assert agg['suites'][s]['successes']==sum(wins)
    total=sum(x['successes'] for x in successes.values())
    assert total=={'B0_N2':1922,'B0_N5':1921,'R05 C':1927}[label]
    return dict(suites=successes,successes=total,trials=2000,sqlite_checked=sqlite_count,root=str(root),summary_sha=digest(root/'summary.json')),out

def main():
    hist={}; reference={}
    for label in ('B0_N5','B0_N2','R05 C'):
        d,e=old(label)
        if not reference: reference=e
        d['match_B0_N5']=sum(v['hash']==reference[k]['hash'] for k,v in e.items())
        d['key_sha256']=canonical([list(k)+[v['hash']] for k,v in sorted(e.items())])
        hist[label]=d
        print(label,d['successes'],d['match_B0_N5'])
    save(C/'history.json',hist)

if __name__=='__main__': main()
