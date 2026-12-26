"""Retain the requested interim reports. The live file may continue after the cutoff."""
from report_c import *
def save_snapshot(offset):
    target=DEADLINE-offset
    mark=datetime.datetime.fromtimestamp(target,BJT).strftime('%H%M')
    path=RT/('snapshot_'+mark+'.json')
    if path.exists():return
    if time.time()>target+58:return
    time.sleep(max(0,target-time.time()))
    with (RT/'report.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        s=progress()
        out=report(s,False)
        if not (RT/'cutoff.json').exists():write(D/'RETURN_2200.md',out)
        write(RT/('snapshot_'+mark+'.md'),out)
        write(path,s)
        if offset==0 and not (RT/'cutoff.json').exists():write(RT/'cutoff.json',s)
        print(s['beijing'],s['formal_waves'],s['ETA'],s['verified'])
if __name__=='__main__':
    for seconds in (901,300,0):save_snapshot(seconds)
