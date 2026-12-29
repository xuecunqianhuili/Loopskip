"""Pre-compute secondary-only replay evidence alongside the primary gate.
The only authority to certify and score remains the original run supervisor.
"""
import signal,time,os
import run as c
from protocol import R,D,L,read,write,locked,require,stamp,cuda_query
def main():
    sid=read(R/'eval_E.json')['sig']
    status=R/'preflight.json'
    primary=L.load(c.root('cold',sid)/'primary.json')
    initial=read(R/'baseline.json')
    ctlpid=initial['pid']
    require(initial['sig']==sid and initial['phase']=='GATES','not in gates')
    require(c.validate(sid,False)['model']['candidate']=='E','wrong candidate')
    devices={i:d for i,d in c.render_map().items() if d!=primary}
    active={};hold={};peaks=c.previous_peaks(sid)
    def state(stage):
        data=dict(time=stamp(),pid=os.getpid(),sid=sid,stage=stage,scored=False,
                  workers={i:[s.proc.pid,s.job['kind'],s.job['cell'],s.peak_mib] for i,s in active.items()})
        write(status,data)
    try:
        while not c.interrupted():
            st=read(R/'baseline.json')
            if (st.get('sig')!=sid or st.get('pid')!=ctlpid or st['stage'] not in ('RUNNING','WAITING')
                or not os.path.exists('/proc/'+str(ctlpid))):break
            rows={g['id']:g for g in cuda_query()}
            for i,s in list(active.items()):
                if s.proc.poll() is None:
                    c.observe(s,rows.get(i),peaks)
                    c.release_pressure(devices[i],rows.get(i),[s],peaks,c.training_wait())
                if s.proc.poll() is not None:
                    del active[i]
                    if not s.finish():hold[i]=time.monotonic()+90
            if (c.gate(sid,primary)/'gate.json').exists():
                if not active:break
            elif not c.training_wait():
                for i,d in sorted(devices.items(),key=lambda pair:-rows[pair[0]]['free_mib']):
                    if i in active or time.monotonic()<hold.get(i,0) or len(active)>=4:continue
                    j=c.next_gate(sid,d,primary)
                    if j is None:continue
                    require(not j['timing'] and j['kind'] in ('step0','cold'),'secondary only')
                    # Wait for the primary to bind both immutable replay inputs.
                    scene=c.plan(sid)/'selftest'/(L.logid(j['cell'],0)+'.json')
                    if not scene.exists() or not (scene.parent/'003-001.json').exists():continue
                    L.load(scene)
                    j['lane']=0
                    if not c.admitted(j,rows.get(i),[],peaks):continue
                    if c.artifact(j).exists() or (c.gate(sid,primary)/'gate.json').exists():continue
                    try:active[i]=c.Service(j,None,peaks)
                    except BlockingIOError:hold[i]=time.monotonic()+15
            state('GATES')
            time.sleep(4)
        state('HANDOFF')
    except Exception as err:
        state('ERROR')
        raise
    finally:
        for s in active.values():s.stop('primary controller stopped')
        for s in active.values():s.finish()
if __name__=='__main__':
    signal.signal(signal.SIGINT,c.stopped);signal.signal(signal.SIGTERM,c.stopped)
    with locked(R/'preflight.lock',False):main()
