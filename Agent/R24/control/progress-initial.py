from host24 import *
def report(jobs,a,ready,done,req,idle,quarantine):
    d=dict(run_id=RUNID,phase='engineering' if not Path('state/formal.json').exists() else 'formal',updated_bjt=now(),new_target=3600,verified=len(done),models=len(ready),assigned=len(a),text=len(text24.live()),quarantine=list(quarantine),idle=idle)
    put('STATUS.json',d)
    print(d)
