"""Return on a milestone, stall, new anomaly, or the chosen elapsed time."""
from common24 import *
def count(name):
    p=Path('logs/'+name+'.jsonl')
    return p.stat().st_size if p.exists() else 0
def pulse():
    s=read('STATUS.json')
    print(now(),{k:s.get(k) for k in ('phase','elapsed_s','verified','S','F','D','five_paired','live_environments','peak','models','text','rate_h','eta','recent_h','decline','since_commit_s','quarantine')},flush=True)
    return s
if __name__=='__main__':
    end=time.time()+float(sys.argv[1])
    s=pulse()
    started=s.get('elapsed_s',0)
    ntarget=int(started//1200)+1
    d=s.get('D',0)
    issues=count('issues')
    while time.time()<end:
        time.sleep(min(15,max(.1,end-time.time())))
        s=read('STATUS.json')
        if (s['verified']==3600 or s.get('quarantine') or time.time()-s['ts']>90 or s.get('since_commit_s',0)>90 or
            count('issues')!=issues or s['elapsed_s']>=ntarget*1200 or not d and s['D'] or s.get('decline') or
            Path('checks/dispatch_closed.json').exists()):break
    pulse()
