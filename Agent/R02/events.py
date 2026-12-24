"""Reconstruct actual executed replan boundaries, grasp and goal transitions for failures."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from bench_records import read,lines
from export import write_csv
R=Path(__file__).resolve().parent
D=R/'raw'
def analyze(e):
    steps=lines(Path(e['step_file']));ps=lines(Path(e['plan_file']))
    task=read(Path(e['task_json']))
    events=[]
    assert len(steps)==e['steps'] and len(ps)==e['plans']
    counts=Counter()
    for i,s in enumerate(steps):
        p=ps[i//8]
        assert s['i']==i and p['commands'][i%8]==s['action'] and p['physical_step']==i-i%8
        why=[]
        if i==0:why.append('start')
        elif i==len(steps)-1:why.append('end')
        if i:
            prev=steps[i-1]
            if prev['action'][-1]!=s['action'][-1]:
                why.append('close' if s['action'][-1]>0 else 'open')
            for obj,ok in s['grasp'].items():
                if ok!=prev['grasp'][obj]:why.append(obj+(':grasp' if ok else ':release'))
            for j,(f,g) in enumerate(zip(s['goals'],prev['goals'])):
                if f!=g:why.append('goal%d_%s'%(j,str(f)))
        counts.update(why)
        if not why:continue
        events.append(dict(policy=e['policy'],suite=e['suite'],task=e['task'],init=e['init'],hash=e['initial_state_sha256'],
              success=e['success'],steps=len(steps),event=why,step=i,offset=i%8,plan=p['physical_step'],depth=p['video_depth'],
              gears=p['action_gears'],blocks=p['total_action_blocks'],grip=[c[-1] for c in p['commands']],raw_grip=[round(c[-1],6) for c in p['denormalized']],
              actual=s['action'],eef=s['state'][:3],gripper=s['state'][-2:],objects=s['objects'],grasp=s['grasp'],goals=s['goals'],
              goal_specs=task['goal_specs'],eid=e['eid']))
    summary=dict(policy=e['policy'],suite=e['suite'],task=e['task'],init=e['init'],hash=e['initial_state_sha256'],success=e['success'],
              steps=len(steps),goals=steps[-1]['goals'],goal_specs=task['goal_specs'],grip_switches=counts['close']+counts['open'],events=dict(counts),
              gear_hist=e['gear_hist'],video_hist=e['video_hist'],total_blocks=e['action_blocks'],plans=len(ps),
              first_gears=ps[0]['action_gears'],last_gears=ps[-1]['action_gears'],last_executed=len(steps)-ps[-1]['physical_step'],
              first_plan=ps[0]['commands'][0],first_state=ps[0]['states'],initial_objects=task['initial_objects'],eid=e['eid'])
    return events,summary
def main():
    grouped=defaultdict(list)
    for f in (D/'bench').glob('*/episodes.jsonl'):
        if f.parent.name.startswith('cal'):continue
        for e in lines(f):grouped[e['suite'],e['task'],e['init'],e['initial_state_sha256']].append(e)
    output=[];summaries=[]
    for k,a in sorted(grouped.items()):
        if all(e['success'] for e in a):continue
        for ep in a:
            events,summary=analyze(ep);output+=events;summaries.append(summary)
    write_csv(D/'failure_events.csv',output)
    write_csv(D/'failure_summary.csv',summaries)
    print('failure-associated episodes',len(summaries),'events',len(output))
if __name__=='__main__':main()
