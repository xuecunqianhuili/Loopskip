"""Independent check before primary and secondary admission. All accepted cards replay 003-001."""
from protocol import *
def regression(sid,dev,kind):
    assert kind in ('step0','cold')
    outfile=gate(sid,dev)/('reset-'+kind+'.json')
    if outfile.exists():
        verify_reset(sid,dev,kind)
        return
    tmp=Path.cwd()
    require(tmp.parent==D/'tmp','expected service directory')
    subprocess.run(['bash','-c','source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$D/eval/replay_reset.py"'],check=True,timeout=360)
    proof=L.load(tmp/'checks/replay.json')
    scene=proof['scene']
    check_reset("003-001",scene)
    L.seal(plan(sid)/'selftest'/'003-001.json',scene)
    L.seal(outfile,dict(**proof,sid=sid,device=dev,pid=os.getpid(),kind=kind))
    verify_reset(sid,dev,kind)

def verify_reset(sid,dev,kind):
    proof=L.load(gate(sid,dev)/('reset-'+kind+'.json'))
    require((proof['sid'],proof['device'],proof['kind'],proof['redraws'],proof['trial'],proof['scored'])==
            (sid,dev,kind,96,'003-001',False),'bad fixed reset proof')
    scene=L.load(plan(sid)/'selftest'/'003-001.json')
    require(proof['scene']==scene,'render replay mismatch for 003-001')
    check_reset('003-001',scene)
    return proof['pid']
