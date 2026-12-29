"""Reattach to live workers by PID and process start time. Hot reload scheduling without stopping jobs."""
from common20 import *
import traceback,importlib,collections,devices19,text20
def born(pid):
    try:
        f=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[-1].split()
        if f[0]!='Z':return f[19]
    except OSError:pass
class Control:
    def __init__(self):
        self.jobs=get('state/jobs.json');self.p={};self.bad={};self.last=0;self.hot=None
        self.proto=sha('plans/protocol.json')
        self.plan=sha('plans/demo.json')
        self.history=collections.defaultdict(collections.deque)
        put('state/identity.json',dict(protocol=self.proto,demo=self.plan),True)
        put('state/control.json',dict(pid=os.getpid(),start=time.time(),birth=born(os.getpid())))
    def spawn(self,key,cmd,i=None,need=0,**kw):
        if key in self.jobs or self.bad.get(key,0)>time.time():return False
        if i!=None and self.avail[i]<need:return False
        fp='logs/'+key+'.log'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEV[i]['uuid'] if i!=None else '',R20_JOB=key)
        with open(fp,'a') as out:
            p=subprocess.Popen([sys.executable,'-Bu','src/'+cmd[0]+'.py',*map(str,cmd[1:])],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        self.p[key]=p
        j=self.jobs[key]=dict(pid=p.pid,birth=born(p.pid),start=time.time(),idx=i,cmd=cmd,need=need,log=fp,**kw)
        if i!=None:self.avail[i]-=need
        log('logs/events.jsonl',dict(event='start',key=key,**j));put('state/jobs.json',self.jobs)
        print(now(),'start',key,p.pid,i)
        return True
    def tick(self):
        for k,j in list(self.jobs.items()):
            if k in self.p and self.p[k].poll()==None:continue
            if j['birth'] and born(j['pid'])==j['birth']:continue
            rc=self.p.pop(k).wait() if k in self.p else None
            if rc:self.bad[k]=time.time()+90
            log('logs/events.jsonl',dict(event='exit',key=k,end=time.time(),rc=rc,**j))
            print(now(),'exit',k,rc)
            del self.jobs[k];put('state/jobs.json',self.jobs)
        gs=devices19.inventory();self.gs=gs;self.avail={}
        peer=get(D.parent/'R19B/v2/STATUS.json')
        for g in gs:
            i=g['id'];use={j['pid']:int(j['memory'].split()[0]) for j in g['jobs']}
            held=[j for j in g['jobs'] if j['owner']=='R19B']
            req=[j for j in peer.get('active',[]) if any(a['uuid']==g['uuid'] for a in j.get('devices',[]))]
            # R19A sharing19 budget accounting, using the current B worker identities only.
            if len(req)==len(held) and all(j.get('device_policy')=='memory_shared_v1' for j in req):
                floors={'train':8000,'ahead':3100,'fill':5148,'text':12400}
                limits=[max(floors.get(j['kind'],8000),j.get('limit_mib') or 0,j.get('peak_mib') or 0) for j in req]
                b=sum(max(0,r-m) for r,m in zip(sorted(limits),sorted(use[j['pid']] for j in held)))
            else:b=sum(max(0,8000-use[j['pid']]) for j in held)
            # A B worker can be replaced between ticks. Respect its current envelope
            # and the peak of recent allocations while deciding on new launches.
            h=self.history[('B',i)]
            used_b=sum(use[j['pid']] for j in held)
            h.append((time.time(),used_b+b))
            while h[0][0]<time.time()-540:h.popleft()
            b=max(b,max(x[1] for x in h)-used_b)
            g['B_reserve_mib']=b
            own=[j for j in self.jobs.values() if j['idx']==i]
            ext=sum(use[j['pid']] for j in g['jobs'] if j['owner']=='external' and 'R20' not in j['cwd'] and 'R20' not in j['cmd'])
            q=self.history[i];q.append((time.time(),ext))
            while q[0][0]<time.time()-540:q.popleft()
            rem=max(x[1] for x in q)-ext
            self.avail[i]=g['free_mib']-max(2600,rem)-b-sum(max(0,j['need']-use.get(j['pid'],0)) for j in own)
            for j in own:j['peak']=max(j.get('peak',0),use.get(j['pid'],0))
        self.order=sorted(self.avail,key=lambda i:-self.avail[i])
        if Path('state/STOP').exists():return
        if not any(k.startswith('t5-') for k in self.jobs) and not Path('state/done.json').exists() and not Path('state/closed_requests').exists():
            for i in sorted(self.order,key=lambda i:i!=2):
                if self.spawn('t5-'+str(i),['text20',i],i,14600):break
        stats={}
        if Path('src/schedule20.py').exists():
            import schedule20
            if self.hot!=sha('src/schedule20.py'):
                importlib.reload(schedule20);self.hot=sha('src/schedule20.py')
            stats=schedule20.schedule(self)
        t=time.time()
        obj=dict(control=os.getpid(),time=now(),ts=t,protocol=self.proto,plan=self.plan,jobs=self.jobs,headroom_mib=self.avail,util=[g['util'] for g in gs],reserve_B_mib=[g['B_reserve_mib'] for g in gs],**stats)
        put('STATUS.json',obj)
        if t-self.last>=1200:
            log('logs/inspection.jsonl',obj);self.last=t
        if t-get('state/sample.json').get('ts',0)>=60:log('logs/samples.jsonl',obj);put('state/sample.json',{'ts':t})
if __name__=='__main__':
    with lock('control') as ok:
        if not ok:print('R20 already running');sys.exit()
        c=Control()
        while True:
            try:c.tick()
            except Exception:traceback.print_exc()
            if Path('state/done.json').exists() and not c.jobs:break
            time.sleep(8)
