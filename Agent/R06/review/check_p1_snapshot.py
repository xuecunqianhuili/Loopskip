"""CPU-only audit of completed P1 evaluations and the Long 100-step action differences."""
import csv,datetime,statistics
from collections import Counter
from common import *
from evidence import collect,pairing,long_stats,table
from evaluate import db_path,rows
names=['B0_N2','B0_N5','R05 C','P1_N2','P1_N5']
if (OUT/'results/P1_N6/summary.json').exists():names.append('P1_N6')
out=OUT/'review'
ep={}; scores={}; behavior={};task_details={}
s=read(OUT/'summary_metrics.json')
for k in names:
    score, items = collect(k, verify=True)
    assert len(items)==2000
    if k in s['scores']:
        assert s['scores'][k]['successes']==score['successes']
        assert s['scores'][k]['suites']==score['suites']
    ep[k]=items
    scores[k]=score
    if k!='B0_N2':
        longs,records=long_stats(k,items)
        assert len(records)==500
        behavior[k]=dict(first100=longs['first100'],fail_steps=longs['fail_steps'])
        print(k,behavior[k],flush=True)
for row in csv.DictReader((OUT/'per_episode_pairing.csv').open()):
    for k in names:
        if k+'_win' not in row:continue
        a=ep[k][row['suite'],int(row['task_id']),int(row['init_state'])]
        assert a['win']==int(row[k+'_win']) and a['steps']==int(row[k+'_steps'])
        assert a['hash']==row['stabilized_state_hash']==row[k+'_hash']
pairs={}
for a,b in [('P1_N5','B0_N5'),('P1_N2','B0_N2'),('P1_N5','R05 C'),('P1_N5','P1_N2'),('P1_N6','P1_N5'),('P1_N6','B0_N5')]:
    if a not in names:continue
    p={label:pairing(ep[a],ep[b],ll) for label,ll in [('all',False),('Long',True)]}
    assert all(v['unmatched']==0 for v in p.values())
    pairs[f'{a} − {b}']=p
    print(a,b,[(v['W'],v['L'],v['net'],round(v['p'],4)) for v in p.values()])
rows_task=[]
for t in read(C/'task_inputs.json')['tasks']:
    su,i=t['suite'],t['task']
    d=dict(suite=su,task=i,instruction=t['language'])
    for k in names:
        d[k]=scores[k]['suites'][su]['per_task'][i]
    for n in (2,5):
        a=ep[f'P1_N{n}']; b=ep[f'B0_N{n}']
        c=Counter((a[su,i,j]['win'],b[su,i,j]['win']) for j in range(50))
        w,l=c[1,0],c[0,1]
        assert w-l==d[f'P1_N{n}']-d[f'B0_N{n}']
        d[f'N{n}_W']=w;d[f'N{n}_L']=l;d[f'N{n}_net']=w-l
    rows_task.append(d)
for sub in ['all',*SUITES]:
    d=[a for a in rows_task if sub=='all' or sub==a['suite']]
    c=Counter('up' if a['N5_net']>0 else 'down' if a['N5_net']<0 else 'same' for a in d)
    task_details[sub]=dict(c)
    print(sub,c)
ck=read(C/'ep6_export.json')
assert digest(ck['path'])==ck['sha256']
assert all(score['sha256']==ck['sha256'] and score['errors']==0 for k,score in scores.items() if k.startswith('P1'))
assert digest(OUT/'train_metrics_p1.csv')==s['training']['P1']['metrics_sha256']
data=dict(verified_time_bjt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scores=scores,pairs=pairs,long=behavior,task_summary_N5=task_details,weight=ck['sha256'])
table(out/'P1_snapshot_tasks.csv',rows_task,False)
save(out/'P1_snapshot.json',data)
print('PASS',data['verified_time_bjt'])
