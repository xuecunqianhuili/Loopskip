"""Only the first 100 publicly executed commands per Long episode enter boundary statistics."""
import numpy as np,hashlib,json,sqlite3,contextlib
from pathlib import Path

def commands(path,eid,n,sha):
    with contextlib.closing(sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True)) as conn:
        data=conn.execute("select fields from step_rows where eid=? order by step_id",(eid,))
        x=np.asarray([json.loads(fields)['action'] for fields, in data],dtype='<f4')
    assert x.shape==(n,7) and np.isfinite(x).all() and hashlib.sha256(x.tobytes()).hexdigest()==sha
    return x

def behavior(x):
    a=x[:,:6].astype(np.float64)
    b=np.arange(1,len(a))%10==0
    d=np.square(np.diff(a,axis=0)).mean(axis=1)
    return dict(translation_l2=float(np.linalg.norm(a[:,:3],axis=-1).mean()),
                rotation_l2=float(np.linalg.norm(a[:,3:],axis=-1).mean()),
                second_diff_mse=float(np.square(np.diff(a,n=2,axis=0)).mean()),
                switches=int(np.count_nonzero(np.diff(x[:,6]))),
                boundary_mse=float(d[b].mean()),inside_mse=float(d[~b].mean()),
                outside_fraction=float((np.abs(a)>1).mean()))

def average(lst):
    return {k:float(np.mean([x[k] for x in lst])) for k in lst[0]}

