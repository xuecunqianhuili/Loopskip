"""Summarize common steady training steps across all the physical ranks."""
from base19 import B,read,write,stamp,Path
from statistics import mean
from collections import deque
import json


def summarize(job,step):
    root=B/'robocasa_gr1'
    name=job['job']
    if Path(name).name!=name or job['kind']!='train':raise ValueError('profile identity')
    world=len(job['devices'])
    ranks=[]
    for rank in range(world):
        path=root/'logs'/f'profile-{name}-rank{rank}.jsonl'
        if not path.exists():return None
        with path.open() as stream:
            lines=deque((line for line in stream if line.endswith('\n')),maxlen=40)
        rows=[json.loads(line) for line in lines]
        if not all(x['job']==name and x['world']==world and x['rank']==rank and x['gbs']==128 and x['micro']==8 for x in rows):
            raise ValueError('profile rank or topology mismatch')
        ranks.append({x['step']:x for x in rows if x['step']<=step and x['steady_sample'] and not x['pending_events']})
    if not ranks:return None
    selected=sorted(set.intersection(*(set(x) for x in ranks)))[-12:]
    if not selected:return None
    table=[]
    for rank,rr in enumerate(ranks):
        rows=[rr[i] for i in selected]
        avg=lambda *keys:round(mean(sum(r['cuda_ms'].get(k,0.) for k in keys) for r in rows),3)
        stage=dict(forward=avg('forward'),prefill=avg('prefill'),main=avg('main'),teacher=avg('sc_teacher'),
            auxiliary=avg('aux'),backward=avg('backward_main','backward_aux'),reduction=avg('global_sum_main','global_sum_aux'),
            stats_and_wait=avg('global_sum_stats'),batch=avg('batch'),optimizer=avg('update'),adamw=avg('adamw_lora','adamw_head'),
            ema=avg('ema'),transfer_and_prepare=avg('materialize'),compute=avg('forward','backward_main','backward_aux'),
            elapsed=round(mean(x['step_wall_ms'] for x in rows),3))
        table.append(dict(rank=rank,physical=job['devices'][rank]['id'],shard=rows[0]['shard'],ms=stage))
    slow=max(table,key=lambda z:z['ms']['compute'])
    path=root/'checks'/('timing-'+name+'.json')
    summary=dict(job=name,steps=selected,world=world,ranks=table,slowest_compute=slow,
                 average_step_ms=round(mean(r['ms']['elapsed'] for r in table),3),
                 maximum_stats_and_wait_ms=max(r['ms']['stats_and_wait'] for r in table),
                 mean_reduction_ms=round(mean(r['ms']['reduction'] for r in table),3))
    write(path,summary)
    return summary
