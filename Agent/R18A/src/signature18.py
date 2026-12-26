"""Pin code and source receipts. Rotate an existing publication on a different signature."""
from section2 import *
import numpy as np
from datetime import datetime,timezone

def manifest():
    scripts={str(p):sha(p) for p in sorted([*Path('src').glob('*.py'),*Path('.').glob('*.sh')])}
    anchors={p:sha(p) for p in ['../R14B/plans/frozen.sha256','../R14C/plans/frozen.sha256','../R16/DONE','../R17/DONE',
        '../R17/checks/history.json','../R17/checks/waves_audit.json','../R17/plans/run.json','../R17/plans/deployment.json','../R17/checks/labels.json',
        '../R10F/src/adapter/harness.py','../R10F/src/adapter/eval_libero.py','/home/shared/RoboSIM/vla-evaluation-harness/src/vla_eval/specs.py',
        '/home/jmguo/miniconda3/envs/easywam/lib/python3.10/site-packages/robosuite/models/grippers/panda_gripper.py']}
    cfg=dict(task='R18A',scripts=scripts,anchors=anchors,router=EXPECTED,python=sys.version,executable=sys.executable,numpy=np.__version__,
        cpu_only=True,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],threads=1,prefix=8,reps=5000,seed=18042,
        baseline_map=METHODS,join=KEY,units='Within-task and outcome, resample whole episodes. Dev anchors share a root.',
        raw_sources=['checks/sources.json','checks/dev_sources.json','checks/fields.json'],workdir=str(R))
    return dict(spec=cfg,signature=canon(cfg))
def main(verify):
    fn=Path('plans/analysis.json');lock=manifest()
    if not verify and fn.exists() and lock!=J(fn):
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        dst=Path('archive')/(tag+'-'+J(fn)['signature'][:16]);dst.mkdir(parents=True)
        for rel in ['DONE','RETURN.md','results','checks','plans']:
            if Path(rel).exists():os.rename(rel,dst/rel)
        for d in ['results','checks','plans']:Path(d).mkdir(exist_ok=True)
        print('prior publication preserved',dst)
    dump(fn,lock,verify)
    print('R18A',lock['signature'],'read-only' if verify else 'resume / create')
if __name__=='__main__':main('--verify' in sys.argv)
