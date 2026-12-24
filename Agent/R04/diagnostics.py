"""Descriptive summaries of audited episodes. No training, simulation or model calls."""
import csv,math,json,statistics as st,collections
from pathlib import Path
R=Path(__file__).resolve().parent
def read(f):
    with open(R/f) as z:return list(csv.DictReader(z))
def p_exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/(1<<n))
def task_sign_flip(diffs):
    # Swap both methods together across the 50 seeds within each task.
    freq={0:1}
    for d in diffs:
        subtotal=collections.Counter()
        for value,n in freq.items():
            subtotal[value+d]+=n
            subtotal[value-d]+=n
        freq=subtotal
    return sum(n for value,n in freq.items() if abs(value)>=abs(sum(diffs))) / (1<<len(diffs))
def write(f,seq):
    with (R/f).open('w') as o:
        writer=csv.DictWriter(o,list(seq[0]))
        writer.writeheader()
        writer.writerows(seq)
def mean(it):return round(st.fmean(it),6)
runs={e['config']:e for e in read('runs.csv')}
scores={(e['config'],e['suite'],int(e['task'])):int(e['success']) for e in read('tasks.csv')}
by_episode=collections.defaultdict(dict)
for e in read('paired.csv'):
    assert e['hash_match']=='True'
    key=e['suite'],int(e['task']),int(e['episode']),e['base_initial_state_sha256']
    row=by_episode[key]
    for k,prefix in [('baseline','base'),('candidate','new')]:
        value=int(e[prefix+'_success'])
        assert row.setdefault(e[k],value)==value
assert len(by_episode)==2000 and all(len(x)==6 for x in by_episode.values())
suites=['libero_spatial','libero_object','libero_goal','libero_10']
results=[]
for row in read('pair_summary.csv'):
    a,b,s=row['baseline'],row['candidate'],row['suite']
    diffs=[v-scores[a,u,t] for (c,u,t),v in scores.items() if c==b and s in (u,'total')]
    w,l=int(row['rescue']),int(row['new_failure'])
    assert sum(diffs)==w-l
    results.append(dict(**row,exact_p=round(p_exact(w,l),8),task_flip_p=round(task_sign_flip(diffs),8),tasks_up=sum(d>0 for d in diffs),tasks_same=diffs.count(0),tasks_down=sum(d<0 for d in diffs)))
write('paired_tests.csv',results)
joint=[]
for s in [*suites,'total']:
    hist=collections.Counter(''.join(str(v[k]) for k in ('E1','E2','E3')) for (u,t,i,h),v in by_episode.items() if s in (u,'total'))
    joint.append(dict(suite=s,**{f'E123_{bits:03b}':hist[f'{bits:03b}'] for bits in range(8)}))
write('paired_three.csv',joint)
cohorts=[]
for name in ('P1','E1','E2','E3'):
    groups=collections.defaultdict(list)
    for path in sorted((R/'results'/name).glob('*/task*.json')):
        task=json.loads(path.read_text())
        for e in task['episodes']:
            s,t,i,h=task['suite'],task['task_id'],e['episode'],e['initial_state_sha256']
            row=by_episode[s,t,i,h]
            assert row[name]==int(e['success'])
            for j,r in enumerate(e['trace']):
                groups['batch'+str(r['inference_batch'])].append(r)
                groups[s].append(r)
                groups['all'].append(r)
                if j==0:
                    groups['initial_all'].append(r)
                    groups['initial_E1E2_'+str(row['E1'])+str(row['E2'])].append(r)
                else:
                    groups['later_delta_zero' if r['contact_delta']==0 else 'later_delta_positive'].append(r)
    for group,xs in sorted(groups.items()):
        h=collections.Counter(tuple(x['action_gears']) for x in xs)
        n=len(xs)
        cohorts.append(dict(config=name,group=group,n=n,mean_ms=mean(x['total_ms'] for x in xs),
            p95_ms=sorted(x['total_ms'] for x in xs)[math.ceil(.95*n)-1],
            action_per_plan=mean(x['total_action_blocks'] for x in xs),
            video_per_plan=mean(x['video_depth'] for x in xs),fast12=sum(x['video_depth']==12 for x in xs),
            second_ge_G4=sum(q for (a,b),q in h.items() if b>=4),
            up=sum(q for (a,b),q in h.items() if b>a),down=sum(q for (a,b),q in h.items() if b<a),
            top_routes=[(list(k),v) for k,v in h.most_common(5)]))
    assert len(groups['all'])==int(runs[name]['replans'])
write('cohorts.csv',cohorts)
