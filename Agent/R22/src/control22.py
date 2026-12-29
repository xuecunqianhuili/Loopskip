"""R22 supervisor. Private process table, CUDA UUID claims, durable key receipts and rate samples."""
from common22 import *
import subprocess,traceback,statistics
from collections import deque,Counter
import jobs22,capacity22,render22,text22,report22,ops22
from report22 import utc

QUEUE=Path('state/dispatch')
CPU={'pack':['journal22','pack'],'fit':['fit22','fit'],'seal':['release22','freeze'],'certify':['release22','certify']}
INTERVAL=1200
MODEL=5000
LAYER=4250
T5=14600
EGL=2600
LANE_V1='3c1bcc5dd5d914c2d40ecc9cc2ba5cca5e3934fe1476ec6e2dc1c18789958c4b'

def egl_class(item):
    if item.get('mode') not in ('F','S'):return 0
    cell=item.get('cell',-1)
    return 2 if 6<=cell<24 else 1 if cell in (0,1,2,5) else 0

def layer_priority(item):
    # Only fixed reset ordinals and the intervention clock enter this order.
    # Prefer short fresh suffixes when every query stages all Wan layers.
    ids=item['indices']
    rows=jobs22.r.roots(item['cell'],item['split'])
    queries=sum(60-rows[i]['anchors'][item['j']] for i in ids)
    resets=ids[-1]+1-len(ids)
    return (-item['j'],ids[0]>=10,(queries+7*resets)/len(ids),-len(ids))

def egl_outstanding(charges,used):
    if not charges:return 0
    # NVML may publish a new child's PID well after the dispatch. Charge
    # every slot from the moment it is dispatched. For different classes on
    # one card, the worst assignment pairs bigger contexts with smaller caps.
    values=sorted(used,reverse=True)+[0]*len(charges)
    return sum(max(n,v+300)-v for n,v in zip(sorted(charges),values))

def alive(j):
    return bool(j.get('birth')) and birth(j['pid'])==j['birth']

def drain(k):
    return Path('state/drain-'+k)

class Supervisor:
    def __init__(self,formal,preloaded=None):
        QUEUE.mkdir(mode=0o700,exist_ok=True)
        self.formal=formal
        self.start=time.time()
        capacity22.restore()
        self.collection=freeze()
        self.retries=get('state/failed_keys.json')
        self.jobs=get('state/jobs.json')
        self.procs={}
        self.fail=get('state/retry.json')
        self.health=deque(maxlen=5)
        self.rate=deque()
        self.mem={i:deque(maxlen=4) for i in range(8)}
        self.last=0
        self.nlanes=0
        self.egl_budgets=[2600,2304,2048]
        self.low_since={}
        self.last_pressure={}
        self.same_start=0
        self.traffic=[]
        self.last_grow=0
        self.issue='logs/pressure.jsonl' if Path('logs/pressure.jsonl').exists() else ''
        for j in self.jobs.values():
            if alive(j):check(j['collection']==self.collection and j['formal']==self.formal,'different active task')
        self.ops=fingerprint(['src/'+k+'22.py' for k in ('control','capacity','report','ops','jobs','leantext','leases','compute')])
        self.monitor=time.monotonic()-10
        def pulse():
            if time.monotonic()-self.monitor>=8:
                self.reap()
                self.resources()
                self.monitor=time.monotonic()
        pulse()
        if preloaded is None:self.data=jobs22.Ledger(formal,pulse=pulse)
        else:
            check(formal is None and preloaded.formal is None,'preloaded collection')
            self.data=preloaded
            self.data.scan(pulse)
        self.reap()
        self.nlanes=len(self.active)
        self.last_grow=time.time() if self.active else 0
        self.done=self.data.official_done if formal else self.data.completed
        self.target=len(self.data.test if formal else self.data.work)
        self.throttled=0
        self.scale_note='resume'
        self.inspection_file=('state/inspection-'+formal+'.json') if formal else 'state/inspection.json'
        self.inspection=get(self.inspection_file)
        t=time.time()
        # Recover the previous window solely from verified receipt completion times.
        done=sorted(v for v in self.done.values() if v<=t)
        if done:
            import bisect
            for back in range(1190,0,-10):
                self.rate.append((t-back,bisect.bisect_right(done,t-back)))
        put('state/supervisor.json',dict(operations=self.ops,pid=os.getpid(),birth=birth(os.getpid()),start=self.start,
                                       collection=self.collection,formal=self.formal))
    def start_job(self,kind,args,i=None,cost=0,initial=None):
        k=kind+'-'+str(i)+'-'+str(time.time_ns())
        if self.fail.get(kind+str(i),0)>time.time():return False
        if kind in ('model','text') and self.ops['src/ops22.py']!=sha('src/ops22.py'):return False
        ids=[] if i is None else list(map(int,args[1].split(','))) if args[0]=='leantext22' else [i]
        costs={str(idx):int(cost[z] if isinstance(cost,list) else cost) for z,idx in enumerate(ids)}
        if ids:
            for idx in ids:
                assigned={v['kind'] for v in self.jobs.values() if idx in ops22.devices(v)}
                if assigned and not ((kind=='model' and assigned=={'text'}) or
                                     (kind=='text' and assigned=={'model'})):return False
                if self.space[idx]<costs[str(idx)]:return False
                if kind!='render' and not (idx==2 and kind=='text' and args[0]=='leantext22'):
                    check(render22.passed(DEV[idx]),'render required')
            plan={idx:(k,costs[str(idx)]) for idx in ids}
            if initial:
                first,w=initial
                check(kind=='model' and w in self.passed and not set(jobs22.assigned(first))&self.busy,'first stream')
                prior=plan.get(w,('first-'+k,0))
                plan[w]=(prior[0],prior[1]+self.price(first))
            if not capacity22.transaction(list(plan),self.jobs,self.active,self.price,plan):return False
        cmd=[sys.executable,'-B','src/'+args[0]+'.py',*map(str,args[1:])]
        if kind in ('text','model'):cmd=[sys.executable,'-B','src/ops22.py',*map(str,args)]
        path='logs/'+k+'.log'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(DEV[idx]['uuid'] for idx in ids),R22_TOKEN=k,
                 R22_EXPLICIT_EVAL=self.formal or '')
        if len(ids)==2:env['R22_T5_FIRST']=str(args[2])
        with open(path,'a') as f:
            p=subprocess.Popen(['nice','-n','8',*cmd],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        self.procs[k]=p
        self.jobs[k]=dict(pid=p.pid,birth=birth(p.pid),kind=kind,cmd=args,device=i,devices=ids,cost=max(costs.values(),default=0),device_costs=costs,peak=0,
                          started=time.time(),log=path,collection=self.collection,formal=self.formal)
        self.jobs[k]['ops']=sig(self.ops)
        put('state/jobs.json',self.jobs)
        if initial:
            item=dict(first,token=k,pid=p.pid,renderer=w,collection=self.collection,dispatch_id=time.time_ns())
            put(QUEUE/(k+'-'+str(item['dispatch_id'])+'.json'),item,True)
            self.active.append(item);self.busy.update(jobs22.assigned(item));self.lanes[k]+=1
            self.space[w]-=self.price(first)
            self.cards[w]['pending_ours']+=self.price(first)
            self.cards[w]['headroom']-=self.price(first)
            log('logs/dispatch.jsonl',item=item,assigned_while_loading=True)
        if ids:capacity22.transaction(list(plan),self.jobs,self.active,self.price)
        for idx in ids:
            self.space[idx]-=costs[str(idx)]
            self.claimed.add(idx)
        log('logs/jobs.jsonl',event='start',token=k,job=self.jobs[k])
        print(utc(),'start',k,p.pid,flush=True)
        return True
    def defer(self,item):
        name=ops22.defer(item,self.retries,time.time())
        if name:
            log('logs/deferred.jsonl',job=name,**self.retries[name])
            put('state/failed_keys.json',self.retries)
    def reap(self):
        for k,j in list(self.jobs.items()):
            if k in self.procs and self.procs[k].poll() is None:continue
            if alive(j):continue
            rc=self.procs.pop(k).wait() if k in self.procs else None
            issue=get('state/issue-'+k+'.json')
            if issue and 'job' in issue:self.defer(issue['job'])
            if rc or issue:
                self.issue=j['log'] if not issue else 'state/issue-'+k+'.json'
                self.fail[j['kind']+str(j['device'])]=time.time()+100
                put('state/retry.json',self.fail)
            log('logs/jobs.jsonl',event='exit',token=k,job=j,rc=rc,issue=bool(issue))
            del self.jobs[k]
            print(utc(),'exit',k,rc,flush=True)
        active=[]
        for f in QUEUE.glob('*.json'):
            try:item=read(f)
            except FileNotFoundError:continue
            if self.jobs.get(item['token'],{}).get('pid')==item['pid']:active.append(item)
            else:
                self.defer(item)
                f.unlink(missing_ok=True)
        self.active=active
        self.busy={q for a in active for q in jobs22.assigned(a)}
        self.lanes=Counter(x['token'] for x in active)
        self.claimed={i for j in self.jobs.values() for i in ops22.devices(j)}
    def stop(self,k):
        j=self.jobs[k]
        if j['kind']=='text':
            j.setdefault('stop_requested',time.time())
            for t in text22.live():
                if t['token']==k:
                    (Path(t['socket']).parent/('stop_text.'+t['instance'])).touch()
        else:drain(k).touch()
    def price(self,item):
        return self.egl_budgets[egl_class(item)]
    def resources(self):
        self.health.append(capacity22.idle())
        self.idle=statistics.mean(self.health)
        now=time.time()
        self.passed=[i for i,d in enumerate(DEV) if d in jobs22.r.protocol()['approved_devices'] and render22.passed(d)]
        self.models=[k for k,j in self.jobs.items() if j['kind']=='model']
        self.text=[k for k,j in self.jobs.items() if j['kind']=='text']
        self.ready=[k for k in self.models if not drain(k).exists() and get('state/'+k+'.ready').get('pid')==self.jobs[k]['pid']]
        self.live=[t for t in text22.live() if t['token'] in self.text and not self.jobs[t['token']].get('stop_requested')
                   and 'retiring' not in self.jobs[t['token']]]
        peaks=get('state/peaks.json')
        self.egl_peak=peaks.get('egl',0)
        self.egl_budgets=[max(2600,self.egl_peak+300),max(2304,peaks.get('family1',1967)+300),
                          max(2048,peaks.get('family2',1739)+300)]
        if sha('checks/eglprofile.json')!='a31b57e93b315d4796a074cd0ae7f0a36fa0cd601ced84af701931a53b6ef44b':
            self.egl_budgets=[self.egl_budgets[0]]*3
        self.cards={};self.space={}
        for i in range(8):
            locked=capacity22.transaction([i],self.jobs,self.active,self.price)
            if locked:g=locked[i]
            else:
                g=capacity22.sample(i,self.jobs)
                g['pending_ours']=sum(v['pending_mib'] for v in capacity22.charges(i,g,self.jobs,self.active,self.price).values())
                g['headroom']=g['usable']-g['pending_ours']
                g['lock_busy']=True
            self.cards[i]=g
            self.space[i]=g['headroom'] if locked else min(0,g['headroom'])
            for k,j in self.jobs.items():
                if i not in ops22.devices(j):continue
                used=g['ours'].get(str(j['pid']),[0])[0]
                j['peak']=max(used,j['peak'])
                observed=j.setdefault('device_peaks',{})
                observed[str(i)]=max(observed.get(str(i),0),used)
                role=j['cmd'][-1] if j['kind']=='text' else j['kind']
                if j['cmd'][0]=='leantext22':role='lean'+str(len(ops22.devices(j)))
                if role=='lean2':
                    count=int(j['cmd'][2])
                    if i!=j['device']:count=24-count
                    used-=(count-12)*368
                if role in ('model','layer','lean1','lean2','resident'):peaks[role]=max(peaks.get(role,0),used)
            workers={self.jobs[k]['pid'] for k in self.models}
            mem=[m for m,pp in g['ours'].values() if pp in workers]
            self.egl_peak=max([self.egl_peak,*mem])
            group={egl_class(a) for a in self.active if a['renderer']==i}
            if len(group)==1 and mem:
                key='family'+str(next(iter(group)))
                peaks[key]=max(peaks.get(key,0),max(mem))
            # A deficit prohibits additions on this device. Do not evict peers or
            # stop the policy. Retire at most the most recent local renderer at a
            # normal episode boundary after sustained, measured pressure.
            # A negative forecast already blocks new admissions. A change in
            # another owner's lease must not repeatedly empty a healthy card.
            if g['free']<capacity22.CUSHION:
                since=self.low_since.setdefault(i,now)
                if now-since>=30 and self.last_pressure.get(i,0)<since and now-self.last_pressure.get(i,0)>300:
                    streams=[a for a in self.active if a['renderer']==i and now-a['dispatch_id']/1e9<240]
                    if streams and not any(ops22.marker(a).exists() for a in streams):
                        a=max(streams,key=lambda x:x['dispatch_id'])
                        put(ops22.marker(a),dict(item=a,uuid=g['uuid'],ts=now),True)
                        log('logs/lane_yield.jsonl',device=i,token=a['token'],stream=sig(a),free=g['free'],guard=g['guard'])
                        self.last_pressure[i]=now
            else:self.low_since.pop(i,None)
        for k,j in self.jobs.items():
            if k in self.ready or any(x['token']==k for x in self.live):j['admitted']=True
            if 'retiring' in j and now>=j['retiring']['after']:
                Path(j['retiring']['stop']).touch()
                j.setdefault('stop_requested',now)
        peaks['egl']=self.egl_peak
        self.render_need=max(EGL,self.egl_peak+300)
        self.model_need=max(MODEL,peaks.get('model',0)+500)
        self.layer_need=max(3650,peaks.get('layer',0)+700)
        self.resident_need=max(12350,peaks.get('resident',0)+750)
        self.single_need=max(10400,peaks.get('lean1',0)+750)
        self.dual_need=max(5900,peaks.get('lean2',0)+700)
        capacity22.persist()
        put('state/peaks.json',peaks)
        put('state/jobs.json',self.jobs)
    def speed(self):
        now=time.time()
        n=len(self.done)
        self.rate.append((now,n))
        while self.rate and self.rate[0][0]<now-INTERVAL:self.rate.popleft()
        dt=now-self.rate[0][0]
        self.delta=n-self.rate[0][1]
        self.speed_h=round(self.delta*3600/dt,2) if dt>120 and self.delta else None
        # Intermittent progress remains visible, but cannot support a running ETA.
        self.eta=utc(now+(self.target-n)*3600/self.speed_h) if (
            self.speed_h and self.active and self.live and self.ready and self.delta>=5 and dt>=600) else None
        def rate(items):
            if len(items)<2 or items[-1][0]-items[0][0]<180:return None
            return (items[-1][1]-items[0][1])*3600/(items[-1][0]-items[0][0])
        a=rate([v for v in self.rate if 300<now-v[0]<600])
        b=rate([v for v in self.rate if now-v[0]<=300])
        self.previous_h=a
        self.latest_h=b
        self.decline=bool(a and b is not None and a>=120 and b<.70*a)
        if self.idle<.6 or (self.decline and self.idle<1.):
            self.throttled+=1
        else:self.throttled=0
    def retire_text(self,t):
        # A fresh resident endpoint is visible. Hide only our old advertisement while
        # leaving the socket up long enough for all existing transfers to complete.
        token=t['token']
        j=self.jobs[token]
        folder=Path(t['socket']).parent
        check(folder.resolve().is_relative_to(D/'state/text') and t['pid']==j['pid'],'text owner')
        marker=folder/'text_ready.json'
        if not alive(j) or get(marker)!=t:return
        stop=folder/('stop_text.'+t['instance'])
        if stop.exists():return
        j['retiring']=dict(after=time.time()+95,stop=str(stop))
        put('state/jobs.json',self.jobs)
        try:marker.rename(folder/('retired.'+t['instance']+'.json'))
        except FileNotFoundError:pass
        log('logs/text_change.jsonl',token=token,after=j['retiring']['after'])
    def schedule(self,stage,work):
        msg={'preflight':'先逐步复核早、中、晚的空干预和原 U。',
             'collect':'只派发未继承且尚无有效回执的 F、S 分叉。','reload':'封版后用新进程在隔离工程根运行 Adaptive。',
             'formal':'正在执行已显式指定的正式组。','READY_FOR_EVAL':'工程与训练验收通过。',
             'formal_done':'指定正式组已完成。','pack':'复核全部分叉轨迹与签名。','fit':'四路齐全，训练并校准 130 个参数。',
             'seal':'冻结部署配置、统计量与模型。','certify':'正在复核工程根的实际调用与决策。'}[stage]
        if Path('state/STOP').is_file():stage,work,msg='paused',[],'已按 R22 私有停止标记收束。'
        if not work:
            for k in self.models+self.text:self.stop(k)
            if stage in CPU and not self.jobs:self.start_job('cpu',CPU[stage])
            return stage,msg
        phase='collect' if stage in ('preflight','collect') else stage
        for k in self.models:
            if self.jobs[k]['cmd'][-1]!=phase:self.stop(k)
        room=sorted(self.passed,key=lambda i:-self.space[i])
        free=[i for i in room+[2] if all(j['kind']=='model' for j in self.jobs.values() if i in ops22.devices(j))]
        possible=[i for i in range(8) if DEV[i] in jobs22.r.protocol()['approved_devices'] and
                  i not in self.passed and i not in self.claimed and self.space[i]>=self.render_need]
        if possible and not any(j['kind']=='render' for j in self.jobs.values()) and self.idle>1.6:
            i=max(possible,key=self.space.get)
            self.start_job('render',['render22',i],i,EGL)
        options=ops22.text_options(free,self.space,self.resident_need,self.single_need,self.dual_need,
                                 self.layer_need,self.model_need,self.render_need,False)
        def useful(opt):
            mode,costs,ids=opt
            if 2 in ids and not mode.startswith('lean'):return False
            if self.models:return True
            pending=dict(zip(ids,costs if isinstance(costs,list) else [costs]))
            x={i:self.space[i]-pending.get(i,0) for i in room}
            return any(x[i]>=self.model_need and any(x[v]-self.model_need*(i==v)>=min(self.egl_budgets)
                          for v in room) for i in room)
        options=[opt for opt in options if useful(opt)]
        options.sort(key=lambda opt:(opt[0]=='layer',2 not in opt[2]))
        def bringup(option):
            mode,need,ids=option
            if len(ids)==2:args=['leantext22',','.join(map(str,ids)),int(mode[4:]),'resident']
            else:args=['leantext22',str(ids[0]),'resident'] if mode=='lean' else ['text22',ids[0],mode]
            return self.start_job('text',args,ids[0],need)
        if not self.text:
            for opt in options:
                if bringup(opt):return stage,msg+' 正在验证独立 B1 文本端点。'
            return stage,msg+' 本次尚无能容纳预测链路和一条环境的组合，逐卡差额见 STATUS.json。'
        if not self.live:return stage,msg+' 正在核验 B1 文本服务。'
        resident=[v for v in self.live if v['resident']]
        if len(self.live)>1 and resident:
            for t in self.live:
                if not t['resident']:self.retire_text(t)
        elif not resident and len(self.text)==1 and self.models:
            for opt in options:
                if opt[0]!='layer' and bringup(opt):break
        # Independent streams feed each model one request at a time. Fill
        # existing endpoints before allocating a replica; keep serving during
        # other GPUs' admissions. Never allocate a replica for a future phase.
        before=len(self.retries)
        candidates=ops22.candidates(self.data,work,self.busy,self.retries,time.time())
        if stage=='collect' and not resident:candidates.sort(key=layer_priority)
        if before!=len(self.retries):put('state/failed_keys.json',self.retries)
        if not candidates:return stage,msg
        old=len(self.active)
        # Use measured service time including wait. A new process only saves
        # work if the resident policy is already handling substantial traffic.
        traffic=get('state/dispatch_report.json')
        cheap=(time.time()-traffic.get('ts',0)<1500 and traffic.get('measured_requests',0)>=100
               and traffic.get('median_model_with_wait_ms',1e6)<250
               and traffic.get('median_text_with_wait_ms',1e6)<180)
        cap=(8 if cheap else 6) if resident else 4
        max_env=cap*len(room)
        # Low host idle alone does not imply poor marginal throughput. With a
        # saturated host, grow one stream at a time and compare signed commits.
        growing=bool(self.latest_h and (not self.previous_h or self.latest_h>=self.previous_h*.96))
        probe=not self.decline and time.time()-self.last_grow>=60 and (old<cap or growing)
        ample=self.idle>=.65 and self.throttled<4 and not (self.decline and self.idle<1.2)
        enough=ample or probe
        # One measured wave per tick; stop growth on sustained deterioration.
        wave=max(1,min(6,int(self.idle/1.25))) if enough else 0
        if old==0 or any(self.lanes[k]==0 for k in self.ready):wave=max(1,wave)
        limit=min(max_env,cap*len(self.ready))
        self.nlanes=max(old,min(limit,old+wave))
        self.scale_note='B1 load, recent verified rate, CPU and UUID memory'
        skipped=set()
        while len(self.active)<self.nlanes and candidates:
            workers=[k for k in self.ready if not drain(k).exists() and self.lanes[k]<cap]
            if not workers:break
            k=min(workers,key=lambda k:self.lanes[k])
            longstarts=sum(a['indices'][0]>=30 and not jobs22.receipt(jobs22.assigned(a)[0]).exists()
                           for a in self.active)
            selected=None
            for i in sorted(room,key=lambda i:-self.space[i]):
                if i in skipped:continue
                eligible=[x for x in candidates if self.space[i]>=self.price(x)]
                if not eligible:continue
                choice=eligible[0]
                if longstarts>=2:choice=next((x for x in eligible if x['indices'][0]<30),choice)
                elif stage=='collect' and longstarts==0 and len(self.active)>=13:
                    choice=next((x for x in eligible if x['indices'][0]>=30),choice)
                item=dict(choice,token=k,pid=self.jobs[k]['pid'],renderer=i,collection=self.collection,dispatch_id=time.time_ns())
                cost=self.price(item)
                charge={i:('env-'+sig(item)[:32],cost)}
                if not capacity22.transaction([i],self.jobs,self.active,self.price,charge):
                    skipped.add(i);continue
                put(QUEUE/(k+'-'+str(item['dispatch_id'])+'.json'),item,True)
                self.space[i]-=cost
                self.active.append(item);self.busy.update(jobs22.assigned(item));self.lanes[k]+=1
                self.cards[i]['pending_ours']+=cost
                self.cards[i]['headroom']-=cost
                log('logs/dispatch.jsonl',item=item)
                selected=choice;break
            if selected is None:break
            candidates.remove(selected)
        if len(self.active)!=old:
            self.last_grow=time.time()
            log('logs/scale.jsonl',target=self.nlanes,previous=old,active=len(self.active),idle_cores=self.idle,
                reason=self.scale_note,per_hour=self.speed_h,phase=stage,ready=len(self.ready),
                latest_h=self.latest_h,previous_h=self.previous_h,low_idle_probe=probe and not ample)
        need_more=not self.models or (stage in ('collect','formal') and self.ready and
             len(self.ready)==len(self.models) and len(self.active)>=(cap if cheap else min(cap,5))*len(self.ready)
             and resident and enough and len(self.active)<max_env)
        if candidates and need_more:
            for i in sorted(room,key=lambda i:-self.space[i]):
                if self.space[i]<self.model_need:continue
                places=sorted(room,key=lambda v:-(self.space[v]-self.model_need*(v==i)))
                initial=next(((a,v) for v in places for a in candidates if
                              self.space[v]-self.model_need*(v==i)>=self.price(a)),None)
                if self.models and not initial:continue
                if self.start_job('model',['fleet22',i,phase],i,self.model_need,initial):
                    self.cards[i]['pending_ours']+=self.model_need
                    self.cards[i]['headroom']-=self.model_need
                    return stage,msg+' 正在新增常驻策略并验收 61 条真实路径。'
        if not self.models:
            msg+=f' 策略新增需 {self.model_need} MiB，当前可用最多 {max(self.space[i] for i in room)} MiB。'
        elif not self.ready:msg+=' 正在核对 B1 策略容量和准入证据。'
        elif not enough:msg+=' 最近 CPU 或吞吐限制新增，保留运行中任务。'
        elif len(self.active)<self.nlanes:msg+=' 各卡增量余量见 STATUS.json。'
        return stage,msg
    def tick(self):
        self.reap()
        self.data.scan()
        stage,work=self.data.stage()
        self.resources()
        self.speed()
        stage,message=self.schedule(stage,work)
        now=time.time()
        live_pids={self.jobs[k]['pid'] for k in self.ready}
        observed=Counter((pp,i) for i,g in self.cards.items() for m,pp in g['ours'].values() if pp in live_pids)
        assigned=Counter((a['pid'],a['renderer']) for a in self.active)
        live_count=sum((observed & assigned).values())
        stats=dict(stage=stage,message=message,collection=self.collection,control=os.getpid(),birth=birth(os.getpid()),
                   gpus=self.cards,headroom=self.space,private_budget_mib={'text_layer':self.layer_need,'text_resident':self.resident_need,'text_cpu_lookup':self.single_need,'text_cpu_lookup_split':self.dual_need,'policy':self.model_need,'renderer':self.render_need},egl_peak=self.egl_peak,idle_cores=round(self.idle,2),
                   safety_mib=capacity22.CUSHION,shared_dispatch=True,period_s=15,formal_verified=len(self.data.official_done),formal_target=len(self.data.test),egl_classes=self.egl_budgets,
                   latest_h=self.latest_h,previous_h=self.previous_h,ready_policy=[self.jobs[k]['pid'] for k in self.ready],
                   target_lanes=self.nlanes,scale_note=self.scale_note,decline=self.decline,
                   partial_measured=self.data.progress(),ops=sig(self.ops),retry_keys=len(self.retries),verified=dict(self.data.counters),by_split_verified=dict(self.data.by_split),active_lanes=live_count,
                   assigned_lanes=len(self.active),warming_lanes=len(self.active)-live_count,
                   jobs=self.jobs,delta=self.delta,per_hour=self.speed_h,eta=self.eta,formal=self.formal,last_issue=self.issue)
        report22.write(stats)
        if now-self.last>=60:
            log('logs/samples.jsonl',sample=stats)
            self.last=now
        if now-self.inspection.get('ts',0)>=INTERVAL or stage in ('READY_FOR_EVAL','formal_done'):
            inspect=dict(ts=now,verified=len(self.done))
            gain=inspect['verified']-self.inspection.get('verified',0)
            log('logs/inspections.jsonl',unique_gain=gain,sample=stats)
            put(self.inspection_file,inspect)
            self.inspection=inspect
        return not self.jobs and stage in ('READY_FOR_EVAL','formal_done','paused')
    def loop(self):
        while True:
            start_tick=time.monotonic()
            try:
                if self.tick():return
            except Exception:
                problem=traceback.format_exc()
                print(utc(),problem,flush=True)
                put('state/exception.json',dict(error=problem,time=utc()))
                # Preserve all active workers across a failed resource probe.
                status=get('STATUS.json')
                status.update(stage='检查异常',control=os.getpid(),birth=birth(os.getpid()),verified=dict(self.data.counters),
                     jobs=self.jobs,collection=self.collection,active_lanes=len(getattr(self,'active',[])),
                     idle_cores=getattr(self,'idle',0),headroom=getattr(self,'space',{}) or {'unknown':0},
                     last_issue='state/exception.json',message='已停止新派发并自动复查。详见 state/exception.json。',formal=self.formal)
                report22.write(status)
            if get('state/transfer.json').get('source')==[os.getpid(),birth(os.getpid())]:
                return
            start=time.monotonic()
            while time.monotonic()-start_tick<14.6:
                time.sleep(1.)
                if len(list(QUEUE.glob('*.json')))!=len(self.active):break
                if any(not alive(j) for j in self.jobs.values()):break
                if any(k not in self.ready and not drain(k).exists() and Path('state/'+k+'.ready').exists()
                       for k in self.models):break
                if self.cards and any(capacity22.free_mib(i)-g['free']>=256 for i,g in self.cards.items()):break

if __name__=='__main__':
    with lock('control') as ok:
        if ok:
            arg=sys.argv[1:]
            check(not arg or (len(arg)==2 and arg[0]=='--formal' and arg[1] in ('Adaptive','Shuffle')),'arguments')
            Supervisor(arg[1] if arg else None).loop()
        elif len(sys.argv)==1 and Path('state/hot_controller.json').is_file():
            # The resident guardian stays available while a replacement is supervising.
            # If that supervisor fails, let the guardian restore the same collection.
            while True:
                owner=get('state/hot_controller.json')
                if not owner or not alive(owner):break
                time.sleep(5)
            if get('STATUS.json').get('stage') not in ('READY_FOR_EVAL','paused'):sys.exit(75)
