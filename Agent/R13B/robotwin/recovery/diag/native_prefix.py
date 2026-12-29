"""Independent replay of the expert prefix only. No policy, no control or score."""
from pathlib import Path
import os,sys,runpy,random,json
root=Path(os.environ['D'])
runpy.run_path(str(root/'eval/sim_entry.py'))
import native_twin as nt
from worker import describe
from ledger import load,seal,digest,logid
import numpy as np
sid=json.loads((root/'run/eval_F.json').read_text())['sig']
legacy=root.parent/'plans/eval'/json.loads((root.parent/'run/eval_F.json').read_text())['sig']/'full'
probe=root/'checks/expert_only'/sid
cpu=json.loads((root.parent/'review/text_diag/hashseed-0.json').read_text())['clean']
old_loop=nt._loop
def trace(native,env,args,limit,count,start,plan,commit,audit,verify_prefix=None):
    def inspect(i,text,info,obs):
        file=logid(0,i)+'.json'
        record=dict(info,instruction=text,initial_obs=describe("twin",obs),fields=describe("twin",obs,True))
        prior=load(legacy/file)
        r=record['replay']['draw']; target=cpu[i]
        comp={k:prior[k]==record[k] for k in prior if k!='instruction'}
        exact=(text,r['pool'],r['before'],r['after'],r['np_before'],r['np_after'])==(target['text'],target['unseen_sha256'],target['python_before'],target['python_after'],target['numpy_before'],target['numpy_after'])
        seal(probe/file,record)
        print('EXPERT_ONLY',i,info['scene_seed'],'previous',comp,'new_cpu_exact',exact,'sha',digest(record),flush=True)
        if not exact or not all(comp.values()):raise ValueError('inspect first disagreement')
    return old_loop(native,env,args,limit,count,start,plan,commit,audit,inspect)
nt._loop=trace
def forbidden(*a):raise RuntimeError('diagnostic must never execute a policy')
nt.run('adjust_bottle',5,forbidden,forbidden,start=5,condition='clean')
print('VERIFIED-EXPERT-ONLY',os.environ['CUDA_VISIBLE_DEVICES'],os.getpid(),flush=True)
