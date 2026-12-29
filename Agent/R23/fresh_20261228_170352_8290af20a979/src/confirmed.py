"""Check sealed scene before sending any model query for a post-training rollout."""
import json,sys,time
from pathlib import Path
import cohort
from cohort import W,R
_original=cohort.factory
def confirmed_factory(row,folder):
 if row.get('split') not in ('calibration','dev') or row['run_id']!=R or 'initial' not in row:
  raise ValueError('Missing calibration or Dev key seal')
 env=_original(row,folder)
 if env.instruction!=row['instruction'] or env.step_limit!=row['step_limit']:
  env.close()
  raise ValueError('Scene instruction or task limit invalid')
 observe=env.obs
 def obs():
  x=observe()
  if env.plans==1:
   if env.initial!=row['initial']:
    evidence=dict(run_id=R,task=row['task'],key=row['key'],instruction=env.instruction,ts_ns=time.time_ns(),expected=row['initial'],actual=env.initial)
    cohort.write(Path(folder)/'initial_mismatch.json',evidence)
    import numpy as np
    np.savez(Path(folder)/'initial_mismatch.npz',**x)
    raise ValueError('Initial state differs from sealed manifest before policy request')
   cohort.write(Path(folder)/'initial_verified.json',dict(run_id=R,key=row['key'],ts_ns=time.time_ns(),initial=env.initial))
  return x
 env.obs=obs
 return env
if __name__=='__main__':
 cohort.factory=confirmed_factory
 cohort.main()
