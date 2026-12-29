"""Watch a single run. Restart only a dead, unlocked controller, never stop workers."""
from host24 import *
def follow():
    recovered=0
    last=0
    while not Path('checks/dispatch_closed.json').exists():
        if not Path('state/STOP').exists():
            p=get('state/controller.json')
            s=get('STATUS.json')
            check(s['run_id']==RUNID and p.get('signature',ident())==ident(),'signature')
            now_ts=time.time()
            if not p or not alive(p):
                with lock('control') as ok:
                    launch=ok and not (p and alive(p))
                if launch:
                    recovered+=1
                    log('logs/watch.jsonl',event='resume',controller=p,count=recovered)
                    subprocess.run(['./launch.sh','resume'],check=True,stdout=subprocess.DEVNULL)
                    time.sleep(30)
            elif now_ts-last>=45:
                last=now_ts
                lag=now_ts-s.get('ts',now_ts)
                problems=[]
                if lag>120:problems.append('controller lag')
                if s.get('since_commit_s',0)>220:problems.append('no recent commit')
                if s.get('quarantine'):problems.append('quarantine')
                if problems:
                    log('logs/watch.jsonl',event='inspection',issues=problems,status=s,lag=lag,cards=get('state/cards.json'))
        time.sleep(12)
    print(now(),'released')
if __name__=='__main__':
    with lock('watch') as ok:
        if ok:follow()
