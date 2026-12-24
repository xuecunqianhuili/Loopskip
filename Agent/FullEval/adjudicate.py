"""Issue a signed-by-evidence local gate only after two full independent FAILs."""
from progress import R,events,update,iso
from evaluator import save,read,sha,acquire
import subprocess,sys,time
def stamp(*a):print(iso(time.time()),*a,flush=True)
def audited(name):
    f=R/f'raw/{name}_verified.json'
    if f.exists():return read(f)
    data=update()['runs'][name]
    if data['phase']=='not_started' or data['active'] or not data['valid']:return None
    if data['valid']!=2000 and (name in ('j32','j8') or not (R/f'raw/stop_{name}').exists()):return None
    rec=[e for e in events() if e.get('name')==name]
    if set(e['pid'] for e in rec if e['event']=='serve')!=set(e['pid'] for e in rec if e['event']=='released'):return None
    stamp('final audit',name)
    subprocess.run(['bash','finish.sh',name],cwd=R,check=True)
    return read(f)
def main():
    lock=acquire(R/'raw/adjudicate.lock');assert lock
    evidence={}
    for name in ['j32','j8','act8','fast8']:
        if name in ['act8','fast8']:
            assert all(read(R/f'raw/{k}_verified.json')['passed'] is not True for k in evidence)
            gate=R/f'raw/admit_{name}.json'
            if not gate.exists():
                save(gate,dict(admit=name,plan=sha(R/f'plans/{name}.json'),evidence=evidence,time=iso(time.time())))
                stamp('eligible',name)
        while not (R/'raw/close').exists():
            v=audited(name)
            if v:break
            time.sleep(20)
        else:return
        evidence[name]=v['evidence']
        stamp('verified',name,v['success'],v['episodes'],v['passed'])
        assert (v['complete'] or name in ['act8','fast8'] and v['fail']>=31)
        if name=='j8' and read(R/'raw/j32_verified.json')['passed'] or name!='j32' and v['passed']:break
    (R/'raw/finish').touch()
    stamp('done')
if __name__=='__main__':main()
