"""Real GR1 only. Replay the old commands strictly before t, then plan from this branch."""
from common22 import *
import socket,subprocess
from multiprocessing.connection import Connection
import numpy as np
import sim20 as r
import simroots20
from types import FunctionType

# Same private adapter, redirected without writing to R20 or changing its module globals.
private=FunctionType(simroots20.private.__code__,dict(vars(simroots20),ROOT=D),'private',(None,))
PHYSICAL=[0,1,2]+list(range(3,9))*4+[9,10,11]
FORK=('F','S','null','U')
ONLINE=('Adaptive','Shuffle')

@contextlib.contextmanager
def stream(dev,rows):
    check(dev in r.protocol()['approved_devices'],'renderer')
    row=rows[0]
    start=row['ordinal']
    stop=rows[-1]['ordinal']+1
    ids=[v['ordinal'] for v in rows]
    sparse=ids!=list(range(start,stop))
    check(ids==sorted(set(ids)) and (not sparse or row['split'] in ('train','dev')) and
          all(v['task']==row['task'] and v['seed']==row['seed'] for v in rows),'reset order')
    with tempfile.TemporaryDirectory(dir=D/'tmp',prefix='gr1-') as temp:
        env=private(temp,dev)
        env.update(SIM_SPARSE=str(int(sparse)),SIM_ARCHIVE='0',SIM_CELL=str(row['cell']),SIM_SEED=str(row['seed']))
        scratch=Path(temp)
        put(scratch/'expected.json',{v['ordinal']:v for v in rows})
        x,y=socket.socketpair()
        args=['bash','-c',r.SCRIPT,'r22sim',str(D/'src/bridge22.py'),str(scratch/'src/bridge.py'),
              str(y.fileno()),'gr1',row['task'],'tabletop',str(stop),str(start),'full']
        proc=subprocess.Popen(args,env=env,cwd=temp,pass_fds=[y.fileno()])
        y.close()
        link=Connection(x.detach())
        try:yield link,scratch
        finally:
            link.close()
            try:rc=proc.wait(timeout=65)
            except subprocess.TimeoutExpired:
                proc.terminate()
                rc=proc.wait(timeout=30)
            if not sys.exc_info()[0]:check(rc==0,('simulator exit',rc))

def probe(dev):
    from worker import describe
    row=r.roots(0,'engineering')[0]
    ref=signed(r.out(row,'mother'))
    with stream(dev,[row]) as (link,_):
        tag,n,cmd,obs,text,info=r.recv(link)
        check(tag=='plan' and not cmd and n==row['ordinal'],'probe')
        w=info.pop('witness')
        scene=r.scene(row,obs,text,info)
        check(sig(scene)==ref['scene_digest'] and w==ref['plans'][0]['witness'] and
              describe('gr1',obs)==ref['plans'][0]['raw_sha256'],'GR1 render/observation')
        link.send(None)
        check(r.recv(link)==('done',),'drain')
    return obs,text,scene

def slots(route):
    check(type(route)==int and 0<=route<=60,'route index')
    u=PATHS[(route-1)%20+1] if route else ()
    a=u if route<=20 or route>40 else ()
    b=[k for k in range(1,7) if k not in u or route>40]
    return [[0,1,2]+[i+2 for i in a]+list(range(21,30)),
            [0,1,2]+[i+2 for i in b]+list(range(9,30))]

def check_decision(m,request):
    route=m['route']
    schedule=slots(route)
    check(m['slots']==schedule and m['physical']==[[PHYSICAL[i] for i in z] for z in schedule] and
          m['depths']==list(map(len,schedule)) and m['budget']==m['calls']==sum(m['depths']),'executed plan')
    check(m['t5_calls']==m['prefills']==m['action_executions']==1 and m['graph_replays']==int(route==0) and m['seconds']>0 and len(m['noise'])==64,'B1')
    if request==0:
        check(route==0,'P42 requested')
        return
    u=m['u']
    check(1<=u<=20 and len(m['h'])==64 and len(m['scores'])==20 and
          np.isfinite([m['score'],m['gate'],m['gap'],*m['h'],*m['scores']]).all() and
          u==1+np.argmax(m['scores']),'raw U / gate')
    if request in (-2,'F','S'):
        check(route==u+{-2:0,'F':20,'S':40}[request],'intervention route')
    else:
        eta=np.float32(m['eta'])
        q=[m['q42'],np.float32(m['q39'])+eta,np.float32(m['q45'])-eta]
        check(q[0]==max(0,m['gate']),'standard score')
        check(np.isfinite(q).all() and m['adaptive']==(42,39,45)[np.argmax(q)],'FP32 decision')
        requested=m['adaptive'] if request=='Adaptive' else request[1]
        check(m['budget']==requested and route=={39:u+20,42:u if m['gate']>0 else 0,45:u+40}[requested],'online route')

def file_for(mode,row,j):
    key=r.key(row)
    if row['split']=='official':return D/'collection/formal'/mode/(key+'.json')
    if row['split']=='engineering':return D/'collection/engineering'/mode/(key+'.json')
    if mode in ('null','U'):return D/'collection/checks'/mode/(key+'-'+str(j)+'.json')
    check(mode in ('F','S') and 0<=j<3,'branch')
    return D/'collection'/mode/(key+'-'+str(j)+'.json')

def tracefile(h):
    check(len(h)==64 and all(c in '0123456789abcdef' for c in h),'trace hash')
    return D/'collection/traces'/(h+'.json')

def request_at(mode,t,n,deck=None):
    if mode=='Shuffle':return ('Shuffle',int(deck[n]))
    if mode=='Adaptive':return mode
    return {'F':'F','S':'S','U':-2,'null':0}[mode] if n==t else 0

def check_trace(d,trace,row):
    check(d['root']==row['root_key'] and d['id']==r.key(row) and d['task']==row['task'] and
          d['cell']==row['cell'] and d['split']==row['split'] and d['ordinal']==row['ordinal'],'identity')
    check(trace['trial']==row['ordinal'] and trace['cell']==row['cell'] and trace['mode']=='fast'
          and trace['poses']['0']['initial_id']==row['initial_id'],'native reset')
    check(d['steps']==trace['steps']==len(trace['controls'])==720 and
          len(d['plans'])==len(trace['plans'])==60 and trace['termination']==d['termination']=='horizon'
          and trace['counts']['real']>=60 and trace['counts']['deferred']>0,'horizon')
    check([a['command'] for a in trace['controls']]==d['commands'],'command hash')
    ok=False
    tokens=set()
    for n,m in enumerate(d['plans']):
        w=m['witness']
        check(w['clock'][0]==12*n==m['step'] and w['remaining']==720-12*n and m['executed']==12
              and ok==w['prefix_success'] and m['noise']==d['plans'][0]['noise'],'state timeline')
        check(m['replay']==(n<d['t']),'replay extent')
        if not m['replay']:
            check_decision(m,request_at(d['mode'],d['t'],n,d.get('deck')))
            token=m['remote_text']
            uid=token['instance'],token['request_id']
            check(uid not in tokens,'text reused')
            tokens.add(uid)
        for item in trace['controls'][12*n:12*n+12]:
            reward=float.fromhex(item['reward_hex'])
            check(np.isfinite(reward),'reward')
            ok |= reward>0
    check(type(d['success'])==bool and ok==d['success']==trace['success'],'native reward')
    check(len(tokens)==d['queries']==60-max(0,d['t']),'query count')

def compare(d,trace,row,a,mother=None,baseline=None,proposal=None):
    mode,t,j=d['mode'],d['t'],d['j']
    check(t==row['anchors'][j] and 0<=j<3,'anchor index')
    mom=mother or signed(r.out(row,'mother'))
    base=baseline or r.retrace(mom)
    check(d['mother_digest']==sha(r.out(row,'mother')) and d['scene_digest']==mom['scene_digest'],'root')
    cut=720 if mode=='null' else 12*t
    check(trace['controls'][:cut]==base['controls'][:cut],'per-step prefix')
    for n,p in enumerate(d['plans']):
        ref=mom['plans'][n]
        check(p['noise']==ref['noise'],'seed')
        if n<=t or mode=='null':
            check(p['witness']==ref['witness'] and all(p[k]==ref[k] for k in
                  ('raw_sha256','state','image','noise')),'intervention witness')
        if n<t or mode=='null':check(r.model_io(p)==r.model_io(ref),'P42 mismatch')
    if mode=='null':
        check(trace['plans']==base['plans'] and d['success']==mom['success'],'P42 replay')
        return
    u=proposal or signed(r.out(row,'u',j))
    p=d['plans'][t]
    check(d['u_digest']==sha(r.out(row,'u',j)) and all(p[k]==u['plans'][t][k]
          for k in ('x','u','scores','score','gap','h')),'selector / feature')
    check(p['u']==a['u'] and p['gate']==a['g'] and p['h']==a['h'] and a['root']==row['root_key']
          and a['t']==t and a['A']==mom['success'] and a['B']==u['success'],'sealed gate')
    if mode=='U':
        ref=r.retrace(u)
        check(trace['controls']==ref['controls'] and trace['plans']==ref['plans'] and
            d['success']==u['success'] and all(r.model_io(x)==r.model_io(y) and x['witness']==y['witness']
            for x,y in zip(d['plans'],u['plans'])),'U replay')
    else:check(not a['inherited_prefix'],'duplicate inherited label')

class Episode(r.Episode):
    def __init__(self,row,mode,j,dev,att,anchor=None,counts=None):
        # Reuse the exact R20 archive loader and 29-D controller receipt checker.
        base=dict(protocol=sha(OLD/'plans/protocol.json'),bridge=sha(OLD/'src/simbridge20.py'))
        super().__init__(row,'null' if mode in FORK else 'formal',j,base,dev)
        self.mode,self.att,self.a=mode,att,anchor
        self.deck=None
        if mode=='Shuffle':
            from budget22 import deck
            self.deck=deck(r.key(row),counts)[:60].tolist()
        if mode in FORK:
            check(row['split'] in ('train','dev') and self.anchor==anchor['t'] and
                  anchor['root']==row['root_key'],'unregistered fork')
            if mode in ('F','S'):check(not anchor['inherited_prefix'],'not a real branch')
            self.proposal=signed(r.out(row,'u',j))
            self.baseline=r.retrace(self.mom)
        else:check(mode in ONLINE and row['split'] in ('official','engineering'),'online scope')
    def plan(self,obs,text,info,predict):
        from worker import describe,native
        n=len(self.plans)
        w=info.pop('witness')
        check(0<=n<60 and n*12==len(self.sent)==w['clock'][0] and w['remaining']==720-12*n,'clock')
        if n==0:
            self.s=r.scene(self.row,obs,text,info)
            check(not w['prefix_success'],'reset')
            if self.mom:check(sig(self.s)==self.mom['scene_digest'],'changed scene')
        check(info['initial_id']==self.s['initial_id'] and text==self.s['instruction'],'scene drift')
        raw=describe('gr1',obs)
        if self.mom and (n<=self.anchor or self.mode=='null'):
            ref=self.mom['plans'][n]
            check(w==ref['witness'] and raw==ref['raw_sha256'] and self.sent[-12:]==
                  self.mom['commands'][max(0,12*n-12):12*n],('state/input drift',n))
        if n<self.anchor:
            cmd={k:v[n] for k,v in self.prefix.items()}
            meta=dict(r.model_io(ref),replay=True,seconds=0.)
        else:
            req=request_at(self.mode,self.anchor,n,self.deck)
            cmd,meta=predict(req,obs,text)
            meta=dict(meta,replay=False)
            check_decision(meta,req)
            if n==self.anchor and self.mode!='null':
                check(meta['x']==self.proposal['plans'][n]['x'] and meta['gate']==self.a['g']
                    and meta['u']==self.a['u'] and meta['h']==self.a['h'],'anchor inference')
        check(set(cmd)==set(meta['action']) and all(np.isfinite(v).all() and v.dtype==np.float32
              and hashlib.sha256(v.tobytes()).hexdigest()==meta['action'][k]['sha256'] for k,v in cmd.items()),'command')
        self.expected=native('gr1',cmd,self.s)
        self.plans.append(dict(meta,raw_sha256=raw,witness=w,step=n*12,executed=12))
        return cmd

    def finish(self,trace,result,started):
        row=self.row
        success,steps,term=result
        d=dict(self.att,root=row['root_key'],id=r.key(row),cell=row['cell'],task=row['task'],
            split=row['split'],ordinal=row['ordinal'],mode=self.mode,j=self.j,t=self.anchor,scene_digest=sig(self.s),
            steps=steps,success=success,termination=term,plans=self.plans,commands=self.sent,
            queries=sum(not p['replay'] for p in self.plans),sim_trace=sig(trace),hardware=self.dev,
            producer_pid=os.getpid(),birth=birth(os.getpid()),episode_s=time.monotonic()-started,finished=time.time())
        if self.deck is not None:d['deck']=self.deck
        check_trace(d,trace,row)
        if self.mom:
            d.update(mother_digest=self.mother_digest,u_digest=sha(r.out(row,'u',self.j)),anchor_sha256=sig(self.a))
            compare(d,trace,row,self.a,self.mom,self.baseline,self.proposal)
        if row['split']=='official':
            import episodes19 as e
            rec=e.layout(r.G)[50*row['cell']+row['index']]
            check(rec['task']==row['task'] and rec['noise_seed']==42 and rec['env_seed']==0,'formal layout')
            d.update(pairing_key=e.pair(rec,self.s),trial=e.trial(rec,self.s))
        save(tracefile(d['sim_trace']),trace)
        p=file_for(self.mode,row,self.j)
        save(p,d)
        log('logs/commits.jsonl',path=str(p.relative_to(D)),sha256=sha(p),pid=os.getpid(),
            gpu=self.dev['id'],mode=self.mode,seconds=d['episode_s'],queries=d['queries'])

def run(dev,rows,mode,j,predict,att,anchors,counts=None,stop=lambda:False):
    from service19 import harness
    c=rows[0]['cell']
    check(c in harness.shard(list(range(24)),16,c%16),'harness shard')
    with stream(dev,rows) as (link,temp):
        for row in rows:
            a=anchors.get(r.key(row)+'-'+str(j))
            ep=Episode(row,mode,j,att['model_device'],att,a,counts)
            started=time.monotonic()
            while True:
                tag,n,commands,*payload=r.recv(link)
                check(n==row['ordinal'],'reset ordinal')
                ep.consumed(commands)
                if tag=='commit':
                    ep.finish(read(temp/'checks'/f'trace-{n}.json'),payload,started)
                    link.send('ack')
                    break
                check(tag=='plan','protocol')
                if not ep.plans and stop():
                    link.send(None)
                    check(r.recv(link)==('done',),'drain')
                    return
                link.send(ep.plan(*payload,predict))
        check(r.recv(link)==('done',),'extra trial')
