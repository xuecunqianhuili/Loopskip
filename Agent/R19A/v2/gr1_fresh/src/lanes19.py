"""Several independent simulator processes; one serialized B1 forward per request."""
from base19 import *
import threading,sys,torch,copy
from concurrent.futures import ThreadPoolExecutor
import request19 as req, episodes19 as e, resident19 as resident, service19 as native

class Lane:
    def __init__(self,engine,mutex,item,ordinal):
        # Only parameters and the strictly serialized, non-memoizing encoder are shared.
        # Each simulator gets its own native B1 session, graph buffers and replay counters.
        self.engine=local=copy.copy(engine)
        local.graphs={}
        local.server=native.harness.NativeB1(local.dispatch)
        self.graphs=local.graphs
        self.key=local.key
        self.item=item
        self.mutex=mutex
        self.index=ordinal
        self.proof=None
        self.episode='admission'
    def predict(self,c,obs,text):
        t=time.perf_counter()
        with self.mutex:
            queued=time.perf_counter()-t
            check(c==self.item['case'],'lane route')
            self.engine.episode=self.episode
            out,meta=self.engine.predict(c,obs,text)
            torch.cuda.synchronize()
            if self.proof:
                meta.update(lane=self.index,lane_receipt=self.proof,queue_s=queued)
            return out,meta
    def check(self,t,observation):
        c=self.item['case']
        _,meta=self.predict(c,*observation)
        ref=t['test']['paths'][c]['io']
        check(all(meta.get(k)==v for k,v in ref.items()) and meta['t5_calls']==1,'multi-simulator control mismatch')
        return sig(ref)

def main(job):
    d=job['domain'];u=os.environ['CUDA_VISIBLE_DEVICES'];items=job['items']
    check(d==e.G and job['stage']=='score' and os.environ.get('R19A_LEASE') and len(items)>1,'scope')
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==u,'hardware')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==u)
    check(len({(x['case'],x['cell']) for x in items})==len(items) and
          all(x['domain']==d and x['stage']=='score' for x in items),'overlapping lanes')
    e.layout(d)
    engine=(resident.Engine if job.get('resident') else req.Engine)(d)
    lanes=[]
    try:
        req.migration(d,dev,engine,False)
        gate=read(A/'checks'/d/'gates'/(u+'.json'))
        check(gate['device']==dev and gate['backend']==engine.key and gate['code']==e.binding(d,'F60')['code'] and
              gate['protocol_sha256']==sha(e.protocol(d)) and gate['weight']==model(d),'gate provenance')
        inputs=[(t,resident.fetch(d,t)) for t in gate['tests']]
        mutex=threading.Lock()
        lanes=[Lane(engine,mutex,item,i) for i,item in enumerate(items)]
        # All graph captures finish before any simulator thread can synchronize CUDA.
        for lane in lanes:lane.check(*inputs[0])
        def run(lane,admit):
            torch.cuda.set_device(0)
            tests=[lane.check(*x) for x in inputs]
            lane.proof=admit(lane.index,tests)
            e.run(lane.item,dev,lane)
        # Each actor must pass both CPU input / native command checks before any formal step.
        tests={}
        receipt=None
        def seal():
            nonlocal receipt
            doc=dict(entry=sha(Path(__file__)),uid=u,gate=sig(gate),items=items,tests=tests,
                     resident=bool(job.get('resident')),time=now(),pid=os.getpid(),B=1)
            receipt=sig(doc)
            e.freeze(A/'checks'/d/'lanes'/(receipt+'.json'),doc)
            print(now(),'independent simulators admitted',receipt,len(lanes),flush=True)
        barrier=threading.Barrier(len(lanes),action=seal,timeout=180)
        def admit(i,results):
            tests[str(i)]=results
            barrier.wait()
            return receipt
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures=[pool.submit(run,x,admit) for x in lanes]
            errors=[]
            for future in futures:
                try:future.result()
                except Exception as exc:errors.append(exc)
            if errors:raise next((x for x in errors if not isinstance(x,threading.BrokenBarrierError)),errors[0])
    finally:
        for lane in lanes:lane.engine.close()
        engine.close()
if __name__=='__main__':main(json.loads(sys.argv[1]))
