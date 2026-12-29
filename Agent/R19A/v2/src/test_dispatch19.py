"""Exercise the real job selector with synthetic leases only. No hardware calls or writes."""
from unittest.mock import patch
from base19 import *
import tick
def run():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    devices=read(R13/'checks/devices.json')
    live=[];seen=set();joined=set()
    def eligible(g,j,*a):
        return (g['id'],j['domain']) not in seen and g['id']!=2 if j['domain']==tick.G else (g['id'],j['domain']) not in seen
    def capture(j,g):
        k=g['id'],j['domain']
        check(k not in seen and j['stage']!='timing','duplicate launch')
        seen.add(k)
        if j['stage']=='score':
            target=(j['case'],j['cell'])
            check(target not in joined,'overlapping GR1')
            joined.add(target)
        live.append(dict(device=g,job=j))
        return True
    for g in devices:
        g.update(locks=[],mode='Default',reserved=None,free_mib=22000,idle=False,
            jobs=[dict(owner='R19B')] if g['id'] not in (3,6) else [])
    receipt=tick.gate(tick.G,devices[6])
    with patch.object(tick,'gate',return_value=receipt),patch.object(tick,'eligible',eligible),patch.object(tick,'spawn',capture),patch.object(tick,'blocked',return_value=False):
        for _ in range(10):
            if not tick.choose(devices,live,set()):break
    check(len(live)==8 and len({x['device']['id'] for x in live})==8,'eight capable GPUs')
    check(len(joined)>=5 and all(t['job']['domain']==tick.T for t in live if t['device']['id']==2),'protocol assignment')
    check(all(not t['device']['jobs'] or t['job']['with_B'] for t in live),'shared label')
    return [(t['device']['id'],t['job']['stage'],t['job'].get('cell')) for t in live]
if __name__=='__main__':print(canon(dict(time=now(),synthetic=run(),hardware=False)))
