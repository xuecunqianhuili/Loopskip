"""Entry under controller.py, never directly grants a device."""
import os,sys,time
from guard import read,atomic,now,log,P
from journal import encode,locked_asset,hashobj
from paths import need,specs,bind
def permit():
    lease=read('runtime/permit.json')
    need(lease.get('group')==os.getpgrp() and time.monotonic()-lease['stamp']<8,'permit expired')
    return lease
def start():
    import assets,simulation
    assets.permit()
    permit()
    audit=assets.audit()
    permit()
    topology=read('plans/topology.json')
    rows=bind(simulation.names(),topology)
    locked_asset('plans/episodes.jsonl',b''.join(encode(r)+b'\n' for r in rows))
    print('AUDIT', {k:audit[k] for k in ('E','P','stats','VAE','text','p_error')},len(rows))
    if sys.argv[2]=='preflight':return
    from workload import execute
    execute(audit,topology,rows,sys.argv[2])
if __name__=='__main__':start()
