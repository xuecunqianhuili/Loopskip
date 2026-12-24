"""CPU only. Fixed pre-existing R01 controls, direct B1 planning, no simulator."""
import json,os,sys,time,hashlib
from pathlib import Path
import numpy as np,torch
import parity
from r02_infer import predict_mixed,load_policy
from loopskip.wam.eval_libero import to_libero_actions,format_views
from bench_records import stats
R=Path(os.environ['R'])
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and torch.get_num_threads()==6
ids,feed=parity.data()
def once(idx,policy,order):
    v,pix=feed[idx]
    now=time.perf_counter()
    img=format_views(pix)
    (raw,a),=predict_mixed(p,[(img,*v[1:])],[policy])
    cmd=to_libero_actions(raw)
    t=(time.perf_counter()-now)*1000
    assert a['inference_batch']==1 and cmd.shape==(8,7)
    return dict(order=order,idx=ids[idx],policy=policy,model_ms=a['total_ms'],
        model_ex_router_ms=a['total_ms']-a['router_ms'],planning_ms=t,router_ms=a['router_ms'],
        video_depth=a['video_depth'],gears=a['action_gears'],blocks=a['total_action_blocks'],
        sha=hashlib.sha256(cmd.tobytes()).hexdigest(),unix=time.time())
logs=[]
p=load_policy()
modes=['A','G6','Joint']
start=time.time()
with (R/'raw/cpu_b1.jsonl').open('x') as f:
    for i in range(-3,21):
        for j in range(3):
            record=once(i%3,modes[(i+j)%3],i)
            f.write(json.dumps(record)+'\n');f.flush()
            if i>=0:logs.append(record)
        print(i,time.time()-start)
report={}
for m in modes:
    a=[x for x in logs if x['policy']==m]
    assert all(len({x['sha'] for x in a if x['idx']==ix})==1 for ix in ids)
    report[m]={k:stats([x[k] for x in a]) for k in ['model_ms','model_ex_router_ms','planning_ms','router_ms','blocks']}
    report[m]['n']=len(a)
with (R/'raw/cpu_b1.json').open('x') as f:json.dump(report,f,indent=2)
print(report)
