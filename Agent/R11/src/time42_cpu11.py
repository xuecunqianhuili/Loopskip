"""CPU-only export of the verified 42 measurements during the 43 evaluation."""
import os
from stats11 import *
from common import canonical
def main():
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    rows=[];links=[];evidence={};anchors={}
    for model in ['C3','M1']:
        groups={}
        for route in 'SCAB':
            case=f'{model}_{route}42'
            review=read(C/f'raw_{case}.json')
            assert review['status']=='PASS' and review['episodes']==2000
            d=OUT/'review'/case/'per_task_time.csv'
            assert review['per_task_time_sha256']==digest(d)
            table_rows=readcsv(d)
            assert len(table_rows)==40 and all(int(v['n'])==50 for v in table_rows)
            file=R/case/'episodes.jsonl'
            assert digest(file)==review['episodes_sha256']
            evidence[case]=dict(episodes=digest(file),per_task_time=digest(d))
            sampled={}
            for row in map(json.loads,file.open()):
                key=row['suite'],row['task_id'],row['episode']
                assert key not in sampled
                anchor=canonical({k:row[k] for k in ('initial_state_sha256','first_frame_sha256','gpu','worker','uuid','wave','slot','egl')})
                assert anchors.setdefault(key,anchor)==anchor
                t0,t1=row['episode_ns']
                wall=(t1-t0)*1.e-9
                planning=sum(end-start for start,end in row['request_ns'])*1.e-9
                assert wall==row['wall_s'] and planning==row['planning_s'] and 0<planning<=wall
                sampled[key]=wall,planning,row['success']
            assert set(sampled)==set(KEYS)
            arr=np.array([sampled[k] for k in KEYS],dtype=np.float64).reshape(40,50,3)
            for row in table_rows:
                i=TASKS.index((row['suite'],int(row['task_id'])))
                assert math.isclose(arr[i,:,0].mean(),float(row['mean_wall_s']),abs_tol=1.e-10)
                assert math.isclose(arr[i,:,1].mean(),float(row['mean_planning_s']),abs_tol=1.e-10)
                assert int(arr[i,:,2].sum())==int(row['success'])
            rows.extend(table_rows);groups[route]=arr
        for x,y in PAIRS:
            a,b=groups[x],groups[y]
            good=(a[...,2]*b[...,2]).astype(bool)
            for k,ix in list(SCOPES.items())+[('task',[t]) for t in range(40)]:
                s,i=TASKS[ix[0]] if k=='task' else ('','')
                links.append(dict(model=model,noise_seed=42,comparison=x+'-'+y,scope=k,suite=s,task_id=i,
                    instruction=LABEL[s,i] if k=='task' else '',**time_pair(a,b,good,ix)))
    assert len(rows)==320 and len(links)==510
    out=R/'per_task_time_42.csv';paired=R/'paired_time_42.csv'
    table(out,rows);table(paired,links)
    save(C/'timing_42_cpu.json',dict(status='PASS',per_task_rows=len(rows),paired_rows=len(links),sources=evidence,per_task=digest(out),paired_time=digest(paired),cuda_visible=os.getenv('CUDA_VISIBLE_DEVICES')))
    print(len(rows),len(links),'PASS')
if __name__=='__main__':main()
