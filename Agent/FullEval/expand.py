from evaluator import R,read,acquire
from progress import events,iso
import subprocess,time
def expand():
    lock=acquire(R/'raw'/'expand.lock');assert lock
    while not any((R/'raw'/s).exists() for s in ['stop_expansion','close','finish']):
        rec=list(events())
        launched=set(x['gpu'] for x in rec if x['event']=='load')
        if set('012345')<=launched:return
        if len([x for x in rec if x['event']=='assign' and x['name']=='j8'])>=40:return
        if not rec or not any(x['event']=='batch' for x in rec):return
        if time.time()-max(x['t'] for x in rec if x['event']=='load')>135:
            for g in '2345':
                if g in launched or not (R/f'raw/smoke_{g}.json').exists():continue
                if (R/f'raw/started_{g}').exists():continue
                check=read(R/f'raw/smoke_{g}.json')
                assert check['gl_uuid']==check['cuda_uuid'] and check['physical'] in range(7)
                print(iso(time.time()),'launch',g,'server',check['physical'],flush=True)
                subprocess.run(['bash','resident.sh',g,'j32','j8','act8','fast8'],cwd=R,check=True)
                (R/f'raw/started_{g}').touch()
                time.sleep(45)
                break
        time.sleep(10)
if __name__=='__main__':expand()
