"""One-time bridge. Warm up compute under real UUID leases as the last draining lane exits."""
from common22 import *
import capacity22 as cap,ops22,subprocess,text22
from collections import Counter
def run():
    token=None
    nextjobs={}
    while not Path('state/idle_transition.json').exists():
        jobs=get('state/jobs.json')
        active=[]
        for f in Path('state/dispatch').glob('*.json'):
            try:active.append(read(f))
            except FileNotFoundError:pass
        if token and birth(nextjobs[token]['pid'])!=nextjobs[token]['birth']:
            nextjobs={};token=None
            put('state/prepared.json',{})
        jobs.update(nextjobs)
        values={}
        for i in range(8):
            d=cap.transaction([i],jobs,active,lambda a:2600)
            if d:values[i]=d[i]
        space={i:g['headroom'] for i,g in values.items()}
        print(time.time(),space,token,len(active),flush=True)
        put('state/switch_cards.json',dict(cards=values,ts=time.time(),lanes=len(active),jobs=jobs))
        if not token and not Path('state/STOP').exists():
            ids=[i for i in space if not any(i in cap.service_devices(j) and j['kind']=='text' for j in jobs.values())]
            options=ops22.text_options(ids,space,14600,10400,5900,4250,5312,2048,False)
            for mode,cost,devices in options:
                if not mode.startswith('lean'):continue
                if any(i!=2 and not __import__('render22').passed(DEV[i]) for i in devices):continue
                if len(devices)>1 and 2 in space and space[2]>=5900 and 2 not in devices:continue
                token='text-'+str(devices[0])+'-'+str(time.time_ns())
                costs=[cost] if isinstance(cost,int) else cost
                charge={i:(token,c) for i,c in zip(devices,costs)}
                if not cap.transaction(devices,jobs,active,lambda a:2600,charge):
                    token=None;continue
                args=['leantext22',','.join(map(str,devices))]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(DEV[i]['uuid'] for i in devices),R22_TOKEN=token)
                if len(devices)>1:
                    args.append(int(mode[4:]))
                    env['R22_T5_FIRST']=mode[4:]
                args.append('resident')
                path='logs/'+token+'.log'
                with open(path,'a') as out:
                    p=subprocess.Popen(['nice','-n','8',sys.executable,'-B','src/ops22.py',*map(str,args)],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                job=dict(pid=p.pid,birth=birth(p.pid),kind='text',cmd=args,device=devices[0],devices=devices,cost=max(costs),
                         device_costs={str(i):c for i,c in zip(devices,costs)},peak=0,started=time.time(),log=path,
                         collection=ident(),formal=None,ops=sig(fingerprint(['src/ops22.py','src/compute22.py','src/leantext22.py'])))
                nextjobs[token]=job
                put('state/prepared.json',nextjobs)
                log('logs/jobs.jsonl',event='start',token=token,job=job)
                print('started',job,flush=True)
                break
        cap.persist()
        time.sleep(4)
    print('idle handoff acknowledged',flush=True)
if __name__=='__main__':
    with lock('prime') as acquired:
        check(acquired,'priming')
        run()
