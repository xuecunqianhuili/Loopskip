from common24 import *
import capacity24 as cap,subprocess,render24,text24
def alive(j):
    return j.get('birth') and birth(j['pid'])==j['birth']
def active(jobs):
    a=[]
    for p in Path('state/dispatch').glob('*.json'):
        try:x=read(p)
        except FileNotFoundError:continue
        if x['token'] in jobs and x['pid']==jobs[x['token']]['pid']:a.append(x)
    return a
def sync(jobs):
    for k,j in list(jobs.items()):
        if not alive(j):
            log('logs/jobs.jsonl',token=k,job=j,event='exited')
            jobs.pop(k)
    put('state/jobs.json',jobs)
    a=active(jobs)
    cards={}
    for i in range(8):
        cards.update(cap.transaction([i],jobs,a,price))
    for i,g in cards.items():
        for k,j in jobs.items():
            if j['device']!=i:continue
            used=g['ours'].get(str(j['pid']),[0])[0]
            j.setdefault('device_peaks',{})[str(i)]=max(used,j.get('device_peaks',{}).get(str(i),0))
            if used and j['device_peaks'][str(i)]>=3500 and (Path('state/'+k+'.ready').exists() or any(x['token']==k for x in text24.live())):
                j['cost']=j['device_peaks'][str(i)]+(650 if j['kind']=='text' else 450)
        for child,(amount,pp) in g['ours'].items():
            if any(j['pid']==pp and j['kind']=='model' for j in jobs.values()):
                peaks=get('state/egl.json')
                if amount>peaks.get('peak',0):
                    put('state/egl.json',dict(peak=amount,pid=child,uuid=g['uuid'],at=now()))
    cap.persist()
    put('state/cards.json',cards)
    return cards
def price(a):
    return max(2600,a.get('cost',0),get('state/egl.json').get('peak',0)+300)
def start(jobs,kind,i,cost):
    token=f'{kind}-{i}-{time.time_ns()}'
    if not cap.transaction([i],jobs,active(jobs),price,{i:(token,cost)}):return False
    entry=kind
    if kind=='text' and any(j['kind']==kind and j['device']==i and j['args'][2]=='src/text24.py' for j in jobs.values()):
        entry='replica'
    args=[sys.executable,'-B',f'src/{entry}24.py',str(i),'resident']
    path=f'logs/{token}.log'
    with open(path,'a') as out:
        p=subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,
            CUDA_VISIBLE_DEVICES=DEV[i]['uuid'],R24_TOKEN=token),start_new_session=True)
    j=dict(pid=p.pid,birth=birth(p.pid),device=i,kind=kind,cost=cost,started=time.time(),log=path,signature=ident(),args=args)
    jobs[token]=j
    put('state/jobs.json',jobs)
    log('logs/jobs.jsonl',token=token,job=j,event='start')
    print(now(),token,j,flush=True)
    sync(jobs)
    return True
def prime():
    jobs=get('state/jobs.json')
    check(all(j['signature']==ident() for j in jobs.values()),'ownership')
    cap.restore()
    while True:
        cards=sync(jobs)
        if Path('state/transfer').exists():return
        def seen(kind,i):
            return any(j['kind']==kind and j['device']==i for j in jobs.values()) or any(Path('logs').glob(f'{kind}-{i}-*.log'))
        if not seen('text',2):start(jobs,'text',2,14600)
        for i in (1,6,3,5,0,4,7):
            if not render24.passed(DEV[i]) and not seen('render',i):start(jobs,'render',i,2650)
        print(now(),'live',list(jobs),'text ready',len(text24.live()),'ok',[i for i in range(8) if i!=2 and render24.passed(DEV[i])])
        time.sleep(4)
if __name__=='__main__':
    with lock('control') as ok:
        check(ok,'already running')
        prime()
def dispatch(jobs,k,route,cell,indices,renderer):
    j=jobs[k]
    check(alive(j) and read('state/'+k+'.ready')['producer_pid']==j['pid'],'dead or not admitted')
    attempt=k+'-'+str(time.time_ns())
    item=dict(route=route,cell=cell,indices=indices,renderer=renderer,shard=cell%16,attempt=attempt,dispatch_id=time.time_ns(),
          signature=ident(),token=k,pid=j['pid'],split='engineering' if route=='P' else 'official',started=time.time())
    if not cap.transaction([renderer],jobs,active(jobs),price,{renderer:('env-'+sig(item)[:32],price(item))}):return False
    put('control/attempts/'+attempt+'.json',item,True)
    put('state/dispatch/'+attempt+'.json',item,True)
    log('logs/dispatch.jsonl',**item)
    return True
