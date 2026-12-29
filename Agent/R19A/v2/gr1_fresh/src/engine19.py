"""A single leased E server, independent native environments, only B1 calls.
The input is not consumed until its own new T5 response is ready. No response is reusable.
"""
from base19 import *
import sys,contextlib,threading,socket,copy,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from multiprocessing.connection import Connection
import torch
import episodes19 as e, service19 as native, request19 as req, resident19 as resident, textserver19, parallel19
from paths19 import describe
G=e.G
F=A/'checks'/G
SCRIPT=A/'src/simfast19.py'
clock=time.perf_counter

class InputText:
    """One ephemeral input to one policy call, prepared concurrently with other lanes."""
    cache_dir=None
    def __init__(self):
        self.client=textserver19.Client()
        self.memo={}
        self.pending=None
    def prepare(self,prompt):
        check(not self.memo and not self.client.memo and self.pending is None,'previous text unconsumed')
        try:self.pending=(prompt,self.client(prompt))
        finally:self.client.memo.clear()
    def __call__(self,prompt):
        check(not self.memo and self.pending and self.pending[0]==prompt,'wrong request prompt')
        self.memo[prompt]=self.pending[1]
        self.pending=None
        return self.memo[prompt]

class Lane:
    def __init__(self,model,mutex,job,index,remote):
        self.engine=engine=copy.copy(model)
        engine.graphs={}
        engine.server=native.harness.NativeB1(engine.dispatch)
        engine.ep=copy.copy(engine.ep)
        engine.ep.base=copy.copy(engine.ep.base)
        self.remote=remote
        if remote:
            engine.text=engine.ep.base.text=req.RequestText(InputText())
        self.job=job
        self.index=index
        self.mutex=mutex
        self.receipt=None
        self.trace={}
        self.episode='prefight'
    def predict(self,obs,text):
        j=self.job;c=j['case']
        start=clock()
        if self.remote:
            self.engine.text.src.prepare(native.DEFAULT_PROMPT.format(task=text))
        ready=clock()
        with self.mutex:
            t=clock()
            self.engine.episode=self.episode
            graph=self.engine.graphs.get(c)
            before=graph.count if graph else 0
            cmd,meta=self.engine.predict(c,obs,text)
            # Official CPU packaging and the audited command hashes already require the result.
            # No all-stream device fence before, inside, or after a closed-loop request.
            check(self.engine.graphs[c].count==before+1 and meta['t5_calls']==1,'not one complete graph')
            if self.remote:
                check(self.engine.text.src.pending is None and not self.engine.text.memo,'unconsumed encoding')
                meta['remote_text']=self.engine.text.src.client.last
            if self.receipt:meta.update(lane=self.index,lane_receipt=self.receipt)
            meta.update(queue_s=t-ready,prepare_text_s=ready-start,service_s=clock()-t,seconds=clock()-start)
            return cmd,meta
    def proof(self,gate,inputs):
        tests=[]
        for spec,data in inputs:
            cmd,meta=self.predict(*data)
            target=spec['test']['paths'][self.job['case']]['io']
            check(all(meta[k]==v for k,v in target.items()),'fresh deployment command mismatch')
            tests.append(sig(target))
        return tests

@contextlib.contextmanager
def stream(dev,j,mode):
    task=e.layout(G)[j['cell']*50]['task']
    with tempfile.TemporaryDirectory(dir=A/'tmp',prefix='gr1-') as path:
        root=Path(path)
        env=e.sim(G).prepare(root,dev)
        x,y=socket.socketpair()
        script='set -eu; source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"'
        args=['bash','-c',script,'R19A-sim',str(SCRIPT),mode,str(j['cell']),str(root/'src/bridge.py'),
              str(y.fileno()),'gr1',task,'tabletop',str(j['stop']),str(j['start']),'full']
        p=subprocess.Popen(args,cwd=path,env=env,pass_fds=[y.fileno()])
        y.close();link=Connection(x.detach())
        try:yield link,root
        finally:
            link.close()
            try:rc=p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.terminate();rc=p.wait(timeout=15)
            if not sys.exc_info()[0]:check(rc==0,f'simulator exited {rc}')

def trial_range(dev,lane,gate,mode,pilot=False):
    torch.cuda.set_device(0)
    j=lane.job;cell=j['cell'];c=j['case'];lo=j['start'];hi=j['stop']
    check(0<=lo<hi<=50 and cell in native.harness.shard(list(range(24)),16,cell%16),'cell assignment')
    b=e.binding(G,c);rows=e.layout(G)[cell*50:cell*50+50]
    if not pilot:
        write(e.dest(G,c)/'signature.json',b,seal=True)
        for r in rows[:lo]:e.validate(G,c,r,b)
        check(not any(e.row_path(G,c,e.key(r)).is_file() for r in rows[lo:]),'gap or duplicate')
    begin=clock()
    last_done=begin
    diagnostic=[]
    evidence=A/'results'/G/c/'traces'
    token=os.environ['R19A_LEASE']
    with stream(dev,j,mode) as (link,root):
        i=lo;plans=[];sent=[];expected=None
        while True:
            at=clock()
            if not link.poll(750 if i==lo and not plans else 180):raise TimeoutError('simulator response timeout')
            event=link.recv();arrived=clock()
            if plans:simulation+=arrived-at
            if event[0]=='done':
                check(i==hi and not plans,'short stream')
                break
            tag,n,commands,*payload=event
            check(n==i and i<hi,'ordinal')
            r=rows[i];k=e.key(r)
            if expected is None:check(not commands,'unexpected control')
            else:
                check(0<len(commands)<=len(expected) and (tag=='commit' or len(commands)==len(expected)),'command count')
                for qi,(trial_id,x) in enumerate(commands):
                    check(trial_id==i and x.dtype==expected.dtype and x.shape==expected[qi].shape and x.tobytes()==expected[qi].tobytes(),'actual controller command')
                    sent.append(describe(x)['sha256'])
                plans[-1]['executed']=len(commands);expected=None
            if tag=='commit':
                success,steps,termination=payload
                finish=clock()
                trace=read(root/'checks'/('trace-'+str(i)+'.json'))
                check(all(trace[z]==v for z,v in dict(mode=mode,trial=i,cell=cell,success=success,steps=steps,termination=termination).items()),'trace identity')
                check(len(trace['controls'])==steps and len(trace['plans'])==len(plans),'trace coverage')
                check(trace['poses']['0']['initial_id']==s['initial_id'],'pose drift')
                elapsed=finish-start
                value=dict(sig=sig(b),domain=G,route='E-'+c,id=k,cell=cell,task=r['task'],mode=r['condition'],trial_index=i,trial=e.trial(r,s),
                           pairing_key=e.pair(r,s),scene_digest=sig(s),commands=sent,plans=plans,steps=steps,queries=len(plans),success=success,
                           termination=termination,planning_s=sum(x['seconds'] for x in plans),episode_s=elapsed,
                           finished=now(),finished_s=time.time(),setup_s=setup,simulation_wait_s=simulation,hardware=dev,producer_pid=os.getpid(),
                           gate=sig(gate),graph_replays=lane.engine.graphs[c].count-before,sim_trace=sig(trace),render_mode=mode,
                           server_nonce=lane.receipt,round='gr1_fresh')
                check(steps==len(sent) and 0<steps<=r['limit'] and type(success) is bool and value['queries']==value['graph_replays'],'commit')
                if pilot:
                    diagnostic.append((value,trace))
                else:
                    # The trace is content addressed so an interrupted write cannot block the same original trial.
                    ep=e.row_path(G,c,k)
                    check(not ep.exists(),'duplicate attempt')
                    e.freeze(evidence/(sig(trace)+'.json'),trace)
                    e.freeze(ep,value)
                    e.validate(G,c,r,b)
                    print(now(),'committed',G,c,k,steps,'setup %.4f sim %.4f model %.4f save %.4f'%(setup,simulation,value['planning_s'],clock()-finish),flush=True)
                    (PARENT/'control/wake').touch()
                last_done=clock()
                i+=1;plans=[];sent=[]
                link.send('ack')
                continue
            check(tag=='plan','event')
            obs,text,meta=payload
            if not plans:
                if not pilot and ((A/'control/drain'/token).exists() or (A/'control/STOP').exists()):
                    link.send(None);check(link.recv()==('done',),'drain mismatch')
                    print(now(),'safe release',token,c,i,flush=True)
                    break
                setup=arrived-last_done;simulation=0.
                s=e.check_first(G,r,obs,text,meta)
                if i<5:
                    # Existing gated inputs are immutable, compare in-memory observation byte identities.
                    arch=e.inputs_path(G,k)
                    check(arch.is_file() and sha(arch)==read(arch.with_suffix('.json'))['sha256'] and
                          e.raw('gr1',obs)==s['initial_obs'],'bad archived input')
                lane.episode=k
                before=lane.engine.graphs[c].count
                start=clock()
            check(meta['initial_id']==s['initial_id'] and text==s['instruction'] and meta['scene_seed']==s['scene_seed'],'identity')
            rawsha=e.raw('gr1',obs)
            cmd,meta=lane.predict(obs,text)
            plans.append(dict(raw_sha256=rawsha,**meta))
            expected=e.native('gr1',cmd,s)
            link.send(cmd)
    return diagnostic

def hardware(j):
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    check(j['domain']==G and os.environ.get('R19A_LEASE') and j['stage'] in ('pilot','score'),'scope')
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,'physical device')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==uid)
    gate=read(F/'gates'/(uid+'.json'))
    primary=read(F/'gate.json')
    check(gate['status']=='PASS' and gate['device']==dev and gate['weight']==model(G) and
          gate['code']==e.binding(G,'F60')['code'] and gate['protocol_sha256']==sha(e.protocol(G)) and
          all(gate[k]==primary[k] for k in ('tests','noise','backend','bad_scene_replay')),'hardware gate')
    reqproof=signed(F/'request_gates'/(uid+'.json'))
    check(reqproof['status']=='PASS' and reqproof['entry']==sha(A/'src/request19.py') and
          reqproof['actual']==sig(gate) and reqproof['reference']==sig(primary) and reqproof['tests']==sig(gate['tests']),'T5 proof')
    return dev,gate

def diagnostic(j,dev,gate,engine,inputs):
    """Unscored complete native versus optimized trajectory on the same UUID."""
    item=dict(domain=G,stage='pilot',start=j['start'],stop=j['stop'],case=j['case'],cell=j['cell'])
    lane=Lane(engine,threading.Lock(),item,0,j.get('remote'))
    name=f"{j['cell']:03}-{j['start']:03}"
    out=A/'checks'/G/'pilot'/j['pilot_id']
    try:
        proof=lane.proof(gate,inputs)
        records={}
        for mode in j['modes']:
            [(val,trace)]=trial_range(dev,lane,gate,mode,True)
            e.freeze(out/(mode+'.json'),dict(scored=False,job=j,io_proof=proof,trajectory=val,trace=trace,
                  code=parallel19.binding(),device=dev))
            old=signed(PARENT/'results'/G/item['case']/'rows'/(name+'.json'))
            equality={z:old[z]==val[z] for z in ('trial','scene_digest','success','steps','termination','commands','queries')}
            equality['policy_io']=all(all(a[z]==b[z] for z in ('noise','action','chunk','image','state','raw_sha256','executed'))
                                      for a,b in zip(old['plans'],val['plans'],strict=True))
            print(now(),mode,'pilot',name,'seconds',val['episode_s'],'archive',equality,flush=True)
            check(all(equality.values()),'pilot vs prior trajectory mismatch')
            records[mode]=(val,trace)
        if set(records)=={'native','fast'}:
            one,two=(records[m][1] for m in ('native','fast'))
            equal={k:one[k]==two[k] for k in ('cell','trial','steps','success','termination','poses','controls','plans')}
            check(all(equal.values()),'native vs fast trajectory mismatch '+str(equal))
        else:equal={}
        e.freeze(out/'pass.json',dict(status='PASS',time=now(),scored=False,job=j,device=dev,archive=equality,equal=equal,
                code=parallel19.binding(),runs={m:sha(out/(m+'.json')) for m in records}))
    finally:lane.engine.close()

def main(j):
    dev,gate=hardware(j)
    uid=dev['uuid']
    if j.get('remote'):
        service=textserver19.ready()
        check(service and service['instance']==j['text_instance'],'T5 service changed before launch')
    else:check(j.get('resident') is True,'no streaming scoring')
    engine=(req.Engine if j.get('remote') else resident.Engine)(G)
    check(engine.key==gate['backend'],'backend drift')
    inputs=[(t,resident.fetch(G,t)) for t in gate['tests']]
    lanes=[]
    try:
        if j['stage']=='pilot':return diagnostic(j,dev,gate,engine,inputs)
        release=parallel19.release()
        check(j['release']==sig(release),'stale deployment')
        items=j['items']
        check(len(set((a['case'],a['cell']) for a in items))==len(items)>0,'overlap')
        mutex=threading.Lock()
        lanes=[Lane(engine,mutex,x,i,j.get('remote')) for i,x in enumerate(items)]
        tested={str(l.index):l.proof(gate,inputs) for l in lanes}
        torch.cuda.synchronize()
        doc=dict(code=parallel19.binding(),release=j['release'],mode=release['mode'],uid=uid,gate=sig(gate),tests=tested,
             items=items,resident=bool(j.get('resident')),remote=bool(j.get('remote')),text_instance=j.get('text_instance'),
             text_server=service if j.get('remote') else None,time=now(),pid=os.getpid(),B=1)
        receipt=sig(doc)
        e.freeze(F/'lanes'/(receipt+'.json'),doc)
        for l in lanes:l.receipt=receipt
        print(now(),'admitted GR1 B1 streams',receipt,len(lanes),flush=True)
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures=[pool.submit(trial_range,dev,l,gate,release['mode']) for l in lanes]
            for future in as_completed(futures):
                if future.exception():
                    f=A/'control/drain'/os.environ['R19A_LEASE']
                    f.parent.mkdir(exist_ok=True);f.touch()
                    traceback.print_exception(future.exception())
                    future.result()
    finally:
        for l in lanes:l.engine.close()
        engine.close()
if __name__=='__main__':main(json.loads(sys.argv[1]))
