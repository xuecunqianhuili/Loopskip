"""CPU-only signed verification of the original blocking scene after both official rows are committed."""
from verify_incident import p,sig,verify,folder,name
from pathlib import Path
import os,time
def main():
    out=p.R/'incident.json'
    def state(stage,**rest):p.write(out,dict(time=p.stamp(),stage=stage,sig=sig,scene=name,watcher=os.getpid(),**rest))
    try:
        while True:
            st=p.read(p.R/'baseline.json')
            p.require(st.get('sig',sig)==sig,'controller changed')
            if (folder/(name+'.json')).exists():
                verify()
                state('VERIFIED',proof=str(p.C/'incident_recovery.json'),sha256=p.sha(p.C/'incident_recovery.json'))
                return
            if st['stage'] in ('COMPLETE','UNSTABLE','BLOCKED','PAUSED'):
                state('STOPPED',controller_state=st['stage'])
                return
            p.require(Path('/proc',str(st['pid'])).is_dir(),'absent controller')
            state('WAITING',controller=st['pid'],phase=st.get('phase'),committed=st.get('committed',0))
            time.sleep(15)
    except Exception as e:
        state('ERROR',why=str(e)[:700])
        raise
if __name__=='__main__':
    with p.locked(p.R/'incident_watch.lock',False):main()
