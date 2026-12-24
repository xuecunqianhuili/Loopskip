"""Read-only progress and deadline check. Never tally a partial case."""
from pathlib import Path
import json,time,sys
d=Path(__file__).resolve().parents[1]
def status():
    v=json.loads((d/'STATUS.json').read_bytes())
    main=d/'runtime/master.json'
    active=main.exists() and Path('/proc',str(json.loads(main.read_bytes())['pid']),'cmdline').exists()
    meta={k:v.get(k) for k in ('beijing','stage','group','waves','goal','gpus','throughput_episodes_h','net_s','wait_s','eta','errors','locked')}
    meta['controller']=active
    meta['core']=len(list((d/'results/off/core').glob('???.npz')))
    meta['extra']=len(list((d/'results/off/extra').glob('???.npz')))
    meta['B1']=(d/'checks/b1.json').exists()
    meta['stats']=json.loads((d/'checks/rev_stats.json').read_bytes())['cases']
    return meta
if __name__=='__main__':
    s=status()
    print(s,flush=True)
    if len(sys.argv)>1:
        until=time.time()+float(sys.argv[1])
        while time.time()<until:
            t=status()
            if not t['controller'] or t['stage'] in ('error','complete','cutoff') or any(s[k]!=t[k] for k in ['stats','locked','B1','group','errors']):break
            if 'formal' in sys.argv and t['stage']=='formal' and s['stage']!='formal':break
            time.sleep(10)
        print(status(),flush=True)
