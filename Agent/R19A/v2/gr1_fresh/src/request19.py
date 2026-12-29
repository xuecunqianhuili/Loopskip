"""Launch the signed E evaluator with the original prompt encoder evaluated on every request."""
from base19 import *
import sys,torch
from service19 import Engine as NativeEngine,DEFAULT_PROMPT,describe
import episodes19 as e

class RequestText:
    def __init__(self,orig):
        self.src=orig
        check(orig.cache_dir is None and not orig.memo,'external or preloaded text')
        self.calls=0
    @property
    def memo(self):return self.src.memo
    def __call__(self,prompt):
        check(not self.memo and self.src.cache_dir is None,'cross-request text')
        try:
            out=self.src(prompt)
            check(len(self.memo)==1 and self.memo[prompt] is out,'not a fresh T5 invocation')
            self.calls+=1
            return out
        finally:self.memo.clear()

class Engine(NativeEngine):
    def __init__(self,domain,profile=False):
        super().__init__(domain,profile)
        self.text=self.ep.base.text=RequestText(self.ep.base.text)
        self.request_src=sha(Path(__file__))
    def predict(self,c,obs,text,timed=False,audit=False):
        n=self.text.calls
        cmd,meta=super().predict(c,obs,text,timed=timed,audit=audit)
        check(self.text.calls==n+1 and not self.text.memo,'request T5 count')
        if not timed and not audit:
            meta.update(t5_calls=1,request_src=self.request_src)
        return cmd,meta

def historical(engine):
    f=A/'checks/robocasa_gr1/static_instruction_equivalence.json'
    old=e.recovery.frozen()
    texts=sorted(set(x['trial']['instruction'] for x in old.values())|
        {signed(p)['trial']['instruction'] for c in ['P42','BS2-42'] for p in
         (A/'results/robocasa_gr1'/c/'rows').glob('000-00[01].json')})
    if f.exists():
        doc=signed(f)
        check(doc['texts']==texts and doc['source']==e.recovery.source() and doc['weight']==model(e.G)
              and doc['entry']==engine.request_src,'legacy equivalence receipt')
        return
    proof=[]
    for text in texts:
        prompt=DEFAULT_PROMPT.format(task=text)
        # The official PromptEncoder memo is populated only by direct assignment of this tuple.
        x=[describe(v) for v in engine.text(prompt)]
        y=[describe(v) for v in engine.text(prompt)]
        check(x==y and not engine.text.memo,'native immutable instruction mismatch')
        proof.append(dict(prompt=sig(prompt),independent=x,repeat=y))
    doc=dict(texts=texts,source=e.recovery.source(),weight=model(e.G),entry=engine.request_src,proof=proof,
      original_prompt_encoder=sha(ROOT/'third_git/LoopedWAM/src/loopedwam/data/text.py'),direct_encodes=2*len(texts))
    e.freeze(f,doc)
    print(now(),'instruction equivalence',len(texts),flush=True)

def migration(d,dev,engine,fresh):
    folder=A/'checks'/d
    g=read(folder/'gates'/(dev['uuid']+'.json'))
    ref=read(folder/'gate.json')
    keys=('domain','status','weight','protocol_sha256','code','backend','noise','tests','bad_scene_replay')
    check(all(ref[k]==g[k] for k in keys) and g['status']=='PASS','cross-UUID replay mismatch')
    out=folder/'request_gates'/(dev['uuid']+'.json')
    rec=dict(domain=d,uuid=dev['uuid'],reference=sig(ref),actual=sig(g),entry=engine.request_src,
      tests=sig(g['tests']),status='PASS',text='fresh native T5 on every request')
    if not out.exists():
        if not fresh:
            check(d==e.G,'missing fresh gate')
            import numpy as np
            for t in g['tests']:
                k=t['id'];p=e.inputs_path(d,k)
                check(read(p.with_suffix('.json'))['sha256']==sha(p),'archived input')
                obs={}
                with np.load(p,allow_pickle=False) as data:
                    for name in data:
                        a=obs;*dirs,last=name.split('/')
                        for b in dirs:a=a.setdefault(b,{})
                        a[last]=data[name]
                check(e.raw(e.B[d],obs)==signed(e.scene_path(d,k))['initial_obs'],'input')
                q=engine.gate(obs,t['test']['instruction'])
                check(q==t['test'],'no-memo replay differs from official graph')
        e.freeze(out,rec)
    check(signed(out)==rec,'fresh gate changed')
    if d==e.G:historical(engine)

def main(j):
    d=j['domain'];uid=os.environ['CUDA_VISIBLE_DEVICES']
    check(os.getenv('R19A_LEASE') and torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,'lease')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==uid)
    check(d in TOTAL and j['stage'] in ('score','gate'),'bad scope')
    if d==e.T:e.dev200.envelope(j)
    e.sim(d).protocol()
    engine=Engine(d)
    try:
        fresh=j['stage']=='gate'
        if fresh:e.gate(d,dev,engine)
        migration(d,dev,engine,fresh)
        if fresh:return
        if d==e.T:
            for task in j['items']:
                check(e.dev200.lock_split()==j['dev200'],'split changed')
                check(task==e.dev200.batch()[0],'out-of-order pair')
                e.run(dict(j,**task),dev,engine)
        else:e.run(j,dev,engine)
    finally:engine.close()
if __name__=='__main__':main(json.loads(sys.argv[1]))
