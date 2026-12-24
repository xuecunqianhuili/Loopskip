"""Disentangle raw init state, post-settling state hash, pixels and observations."""
from pathlib import Path
import numpy as np,json,hashlib
R=Path(__file__).resolve().parent
D=R/'raw'
def load(p):
    with np.load(p) as a:return json.loads(str(a['meta'])),a['trajectory']
def one(stem):
    cold,=list((D/'reset_checks').glob(f'{stem}_t0_i20_cold_*.npz'))
    seq=list((D/'reset_checks').glob(f'{stem}_t0_i*_sequence_*.npz'))
    assert len(seq)==21
    data={load(p)[0]['init']:load(p) for p in seq}
    assert sorted(data)==list(range(21))
    a,x=load(cold);b,y=data[20]
    assert a['source']==b['source'] and a['first_sha']==b['first_sha']==a['source']
    assert x.shape==y.shape and len(x)==31
    d=np.abs(x-y);xy=np.where(np.any(d>0,axis=1))[0].tolist()
    checks={}
    for p in (D/'bench/main00/traces').glob('*.plans.jsonl'):
        with p.open() as f:t=json.loads(f.readline())
        if not t['name'].endswith(f'_{stem}_t00_i20'):continue
        st=p.with_name(p.name.replace('plans','steps'))
        with st.open() as f:k=json.loads(f.readline())
        checks[t['policy']]=dict(hash=k['initial']==a['final'],pixels=t['image']==a['pixel'],max_state_error=float(np.abs(np.array(t['states'])-a['state']).max()))
    return dict(probe=stem,init=20,task=0,dimensions=list(x.shape),init_raw_hash=a['source'],cold=a['final'],sequential=b['final'],external=b['reference'],
        sequential_matches=sum(q[0]['match'] for q in data.values()),n=21,first_different_step=xy[0] if xy else None,maxdiff_per_step=d.max(1).tolist(),
        maxdiff=float(d.max()),final_abs_max=float(d[-1].max()),final_pixels_equal=a['pixel']==b['pixel'],
        state_obs_error=float(np.abs(np.array(a['state'])-b['state']).max()),actual_r02_matches_cold=checks)
if __name__=='__main__':
    result=[one(s) for s in ['libero_object','libero_10']]
    (D/'reset_diagnostic.json').write_text(json.dumps(result,indent=2))
    for x in result:
        print({k:v for k,v in x.items() if not isinstance(v,str) or len(v)<32 if k!='maxdiff_per_step'})
