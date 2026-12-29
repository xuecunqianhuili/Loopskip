from host24 import *
import episode24
def stage():
    jobs=get('state/jobs.json')
    cap.restore()
    while True:
        cards=sync(jobs)
        if Path('state/formal-controller').exists():return
        if not text24.live():time.sleep(2);continue
        models=[k for k,j in jobs.items() if j['kind']=='model']
        ready=[k for k in models if Path('state/'+k+'.ready').exists()]
        if not models and not list(Path('logs').glob('model-*.log')):start(jobs,'model',1,6500)
        if ready:
            if not list(Path('control/attempts').glob('*.json')):
                dispatch(jobs,ready[0],'P',0,[0],1)
            for i in [6,3,5,0,4,7]:
                if not list(Path('logs').glob(f'model-{i}-*.log')) and cards.get(i,{}).get('headroom',0)>9500:
                    start(jobs,'model',i,6500)
                    break
        print(now(),ready,len(active(jobs)),flush=True)
        time.sleep(2)
if __name__=='__main__':
    for _ in range(30):
        with lock('control') as ok:
            if ok:stage();break
        time.sleep(1)
