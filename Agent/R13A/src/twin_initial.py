"""Capture one official valid Step-0 input. No action or scored rollout."""
import json,hashlib,sys,os
from pathlib import Path
import torch
import twin_sim
import numpy as np

class Captured(BaseException): pass

def summary(x):
    if isinstance(x,dict):
        return {k:summary(v) for k,v in x.items()}
    return dict(shape=list(x.shape),dtype=str(x.dtype),min=float(x.min()),max=float(x.max()),
                sha256=hashlib.sha256(x.tobytes()).hexdigest())

def main(task,condition):
    def capture(i,obs,text,info):
        meta=dict(task=task,condition=condition,trial=i,obs=summary(obs),instruction=text,info=info,
                  uuid=os.environ['CUDA_VISIBLE_DEVICES'],raw_encoding='npz: head_camera, left_camera, right_camera, state')
        raw=json.dumps(meta,sort_keys=True,indent=2).encode()
        sig=hashlib.sha256(raw).hexdigest()
        root=Path(os.environ['OUT'])/'checks/twin_initial'/task/condition/sig
        root.mkdir(parents=True,exist_ok=True)
        if not (root/'input.json').exists():
            arrays={k:obs['observation'][k]['rgb'] for k in twin_sim.CAMERAS}
            arrays['state']=obs['joint_action']['vector']
            np.savez(root/'input.npz',**arrays)
            (root/'input.tmp').write_bytes(raw)
            (root/'input.tmp').replace(root/'input.json')
        print('RAW',root)
        print('STEP0_INPUT',json.dumps(dict(task=task,condition=condition,trial=i,obs=summary(obs),instruction=text,
            instruction_sha256=hashlib.sha256(text.encode()).hexdigest(),meta=info,uuid=os.environ['CUDA_VISIBLE_DEVICES'],
            max_reserved_MiB=torch.cuda.max_memory_reserved()//2**20,max_allocated_MiB=torch.cuda.max_memory_allocated()//2**20),
            sort_keys=True),flush=True)
        raise Captured()
    def no_commit(*_):
        raise RuntimeError('no rollout expected')
    try:
        twin_sim.run(task,1,capture,no_commit,condition=condition)
    except Captured:
        return
    raise RuntimeError('expected initial observation')
if __name__=='__main__':
    main(*sys.argv[1:])
