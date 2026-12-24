"""Replay the superseded 4x MSAA self-check. It is never pooled into the matrix."""
from common import OUT, read, digest
from records08 import RULERS, store_rows
from pathlib import Path
import numpy as np

def initial_check():
    base=OUT/'review/ruler_v1'
    if not base.exists():
        return None
    old=read(base/'checks/deterministic_ruler.json')
    episodes=[]
    for case in RULERS:
        plan=read(base/f'plans/{case}.json')
        for k,h in plan['config']['code'].items(): assert digest(base/k)==h
        ep={}
        for job in plan['jobs']:
            p=base/'recordings'/case/job['suite']/f"task{job['task']:02d}"/f"recording-{job['eval_id']}.sqlite"
            result=read(base/'results'/case/job['suite']/f"task{job['task']:02d}.json")
            for r,m,x in store_rows(p,job,8):
                idx=r['episode_id']
                assert result['episodes'][idx]['action_sha256']==m['action_sha256']
                ep[job['task'],idx]=(m,x.view('<u4'))
        assert len(ep)==20
        episodes.append(ep)
    first=all_same=flip=init=0
    a,b=episodes
    for key,pair in zip(sorted(a),old['pairs'],strict=True):
        m,x=a[key]
        n,y=b[key]
        assert pair['action_hashes']==[m['action_sha256'],n['action_sha256']]
        init+=m['initial_state_sha256']==n['initial_state_sha256']
        first+=np.array_equal(x[0],y[0])
        all_same+=np.array_equal(x,y)
        flip+=m['success']!=n['success']
    assert (init,first,all_same,flip)==tuple(old[k] for k in ('init_identical','first_identical','trajectory_identical','success_discordant'))
    assert [sum(int(m['success']) for m,_ in ep.values()) for ep in episodes]==old['successes']
    return {k:v for k,v in old.items() if k!='pairs'}

if __name__=='__main__': print(initial_check())
