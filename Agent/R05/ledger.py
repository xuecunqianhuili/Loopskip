from pathlib import Path
import json,datetime,csv,sys,subprocess
R=Path(__file__).resolve().parent
def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")
def load(k):return json.loads((R/k).read_text())
def update(h):
    p=R/'history.new'
    p.write_text(json.dumps(h,indent=2,ensure_ascii=False))
    p.replace(R/'history.json')
def decide(name,parent,e,n,change,why,forecast,variant=None,mode='router',options=None):
    h=load('history.json')
    assert not any(x['name']==name for x in h['decisions'])
    assert len(h['outcomes'])==len(h['decisions'])
    h['decisions'].append(dict(name=name,parent=parent,E=e,N=n,mode=mode,variant=variant,options=options or {},intervention=change,reason=why,forecast_min=forecast,time=now()))
    update(h)
def record(id,conclusion):
    h=load('history.json')
    assert h['decisions'][-1]['name']==id and len(h['outcomes'])+1==len(h['decisions'])
    q=load('audit.json')
    a=q[id]['master']
    p=a['parent']
    b=q[p]['master']
    pair=next(x for x in q['paired'] if (x['baseline'],x['candidate'],x['suite'])==(p,id,'total'))
    assert a['valid']==2000 and a['unresolved']==a['duplicates']==a['missing']==0
    assert not pair['unmatched'] and a['success']==b['success']+pair['net']
    flags=['plans_per_episode','action_per_control','video_per_control','action_per_plan','total_ms','p95_ms','elapsed_s']
    info=dict(name=id,parent=p,time=now(),success=a['success'],dynamic=a['dynamic'],W=pair['rescue'],L=pair['new_failure'],net=pair['net'],
        top_task=pair['top_task'],top_task_delta=pair['top_task_delta'],without_top=pair['without_top'],evidence=pair['evidence'],
        by_suite={s:a[s]-b[s] for s in ('libero_spatial','libero_object','libero_goal','libero_10')},cost={k:a[k] for k in flags},
        cost_delta={k:round(a[k]-b[k],6) for k in flags},conclusion=conclusion,plan=q[id]['plan_sha256'],
        git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
    prior=max([q[n]['master']['success'] for n in ['E3']+[t['name'] for t in h['outcomes']] if q[n]['master']['dynamic']])
    info['status']='keep' if a['dynamic'] and a['success']>prior else 'discard'
    h['outcomes'].append(info)
    tsv=R/'autoresearch/loop-261217-1044/loop-results.tsv'
    lines=['# metric_direction: higher_is_better','iteration\ttimestamp\tcommit\tmetric\tdelta\tguard\tguard-metric\tstatus\tdescription',
           f"0\t{h['start_bjt']}\t{q['E3']['plan_sha256']}\t1913\t0\tpass\t2000\tbaseline\tR04 E3"]
    for i,x in enumerate(h['outcomes'],1):
        lines.append(f"{i}\t{x['time']}\t{x['git']}\t{x['success']}\t{x['net']}\tpass\t2000\t{x['status']}\t{x['name']} vs {x['parent']} {x['conclusion']}")
    tsv.write_text('\n'.join(lines)+'\n')
    update(h)
    print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':record(*sys.argv[1:])
