"""One exclusive GPU, B1, cold setup outside timing, paired interleaving and independent replay."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

D=Path(__file__).resolve().parent
A=D.parent
sys.path.insert(0,str(A/'src'))
sys.path.insert(0,str(A/'analysis19'))
from base19 import CASES,check,model,now,read,sha,sig,write
from exclusive19 import Contention,Exclusive
from stats19 import timing
import numpy as np

COUNT={'libero':120,'robotwin':100,'robocasa_gr1':120}
DIM={'libero':7,'robotwin':14,'robocasa_gr1':29}
PREFIX={'libero':10,'robotwin':24,'robocasa_gr1':12}
WARM=20
clock=time.perf_counter_ns


def order(j):
    """Four-treatment Williams design, reversed pairs and balanced directed neighbors."""
    base=((0,1,3,2),(2,3,1,0),(1,2,0,3),(3,0,2,1))[j%4]
    return [CASES[(i+j//4)%4] for i in base]


def check_orders(n):
    check(n>0 and n%4==0,'round count')
    rows=[order(i) for i in range(n)]
    for pos in range(4):
        check(Counter(r[pos] for r in rows)==dict.fromkeys(CASES,n//4),'imbalanced positions')
    directed=Counter((x,y) for r in rows for x,y in zip(r,r[1:]))
    check(len(directed)==12 and set(directed.values())=={n//4},'imbalanced order')
    check(all(rows[j]==rows[j-1][::-1] for j in range(1,n,2)),'pair reversal')


def array(x):
    a=np.asarray(x)
    check(a.dtype.kind in 'biuf' and np.isfinite(a).all(),'invalid sensor')
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())


def raw_inputs(domain,obs):
    if domain=='libero':
        return {k:array(v) for k,v in dict(agentview=obs['images']['agentview'],
                wrist=obs['images']['wrist'],state=obs['states']).items()}
    if domain=='robotwin':
        return {**{k:array(obs['observation'][k]['rgb']) for k in ('head_camera','left_camera','right_camera')},
                'joints':array(obs['joint_action']['vector'])}
    from loopedwam.data.robocasa_gr1 import GR1_GROUPS
    return {k:array(obs[k]) for k in ['video.ego_view',*['state.'+name for name,_ in GR1_GROUPS]]}


def inputs(domain):
    if domain=='libero':
        import r19lib
        records=read(A/'libero/b1_inputs.json')['inputs']
        xs=[dict(input_id=f"{r['suite']}/{r['task_id']}/{r['episode']}",mode=r['suite'],
            task=r['task'],obs=obs,text=obs['task_description'])
            for r,obs in zip(records,r19lib.load_inputs(),strict=True)]
    else:
        from episodes19 import b1_inputs
        xs=list(b1_inputs(domain))
    check(len(xs)==COUNT[domain],('denominator',domain,len(xs)))
    rows=[]
    for j,x in enumerate(xs):
        check(isinstance(x['text'],str) and x['text'].strip(),'empty instruction')
        row=dict(index=j,input_id=str(x['input_id']),mode=str(x['mode']),task=str(x['task']),
                 text=x['text'],sensors=raw_inputs(domain,x['obs']))
        row['input_sha256']=sig(dict(sensors=row['sensors'],text=row['text']))
        rows.append(row)
    check(len({r['input_id'] for r in rows})==len(rows),'duplicate B1 identity')
    counts=Counter((r['mode'],r['task']) for r in rows)
    if domain=='robotwin':
        check(Counter(m for m,t in counts)=={'clean':50,'randomized':50} and
              len({t for m,t in counts})==50 and set(counts.values())=={1},'mode coverage')
    elif domain=='libero':
        check(Counter(m for m,t in counts)=={k:10 for k in ('libero_spatial','libero_object','libero_goal','libero_10')}
              and set(counts.values())=={3},'suite coverage')
    else:
        check(len(counts)==24 and set(counts.values())=={5},'tabletop coverage')
    return xs,rows


def source(domain,uid):
    paths=[Path(__file__).resolve(),D/'exclusive19.py',A/'src/paths19.py',A/'analysis19/stats19.py']
    if domain=='libero':
        paths.extend([A/'libero/r19lib.py',A/'libero/env.sh',A/'libero/b1_inputs.json',A/'libero/protocol.json'])
    else:
        paths.extend([A/'src/service19.py',A/'src/episodes19.py',A/'handoff'/f'{domain}.protocol.json'])
    gate=A/'checks'/domain/'gate.json'
    doc=read(gate)
    check(doc['status']=='PASS' and doc['domain']==domain and doc['weight']==model(domain),'CUDA gate required')
    if domain=='libero':
        check(doc['source_sha256']==sha(A/'src/paths19.py') and doc['B']==4,'LIBERO source')
    else:
        local=A/'checks'/domain/'gates'/(uid+'.json')
        device=read(local)
        check(device['status']=='PASS' and device['weight']==model(domain) and device['device']['uuid']==uid,'per-device gate')
        check(device['protocol_sha256']==sha(A/'handoff'/f'{domain}.protocol.json'),'protocol drift')
        for name,h in device['code'].items():
            check(sha(A/'src'/name)==h,'gate source drift')
        paths.append(local)
    paths.append(gate)
    return {str(p):sha(p) for p in paths}


def check_inputs(domain):
    """CPU verification only, including the serving adapter. No model or GPU creation."""
    import torch
    check(not torch.cuda.is_initialized(),'CPU only')
    check_orders(COUNT[domain])
    check_orders(WARM)
    xs,rows=inputs(domain)
    if domain=='libero':
        import r19lib
        r19lib.configure()
    else:
        import policy13 as p
    for x in xs:
        if domain=='libero':
            im,state,c,mask,z=r19lib.prepare([x['obs']])
            assert z.shape==(1,32,7) and c.shape==(1,128,4096) and mask.shape==(1,128)
            assert im.shape==(1,3,224,448) and state.shape==(1,8)
        else:
            im,state=p.prepare('twin' if domain=='robotwin' else 'gr1',x['obs'],x['text'],torch.device('cpu'))
            check(im.shape==((3,384,320) if domain=='robotwin' else (3,256,256)),'camera layout')
            check(state.shape==(DIM[domain],),'state layout')
    check(not torch.cuda.is_initialized(),'CPU check used CUDA')
    result=dict(domain=domain,status='INPUTS_VERIFIED',n=len(rows),inputs_sha256=sig(rows),
                order='balanced four-condition Williams design',code=sha(__file__))
    write(D/'checks'/f'{domain}.json',result)
    print(result)


class Markers:
    """Events are recorded only in the second, separately instrumented pass."""
    def __init__(self,torch):
        self.torch=torch
        self.events={}

    def mark(self,name):
        event=self.torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[name]=event

    def segments(self,keys):
        return {right:self.events[left].elapsed_time(self.events[right]) for left,right in zip(keys,keys[1:])}


IN_GRAPH=['vision_condition','schedule','action_0','solver_0','action_1','solver_1']


@contextmanager
def vae_timing(parent,markers):
    original=parent.encode_image
    def tracked(*args,**kwargs):
        markers.mark('before_vae')
        result=original(*args,**kwargs)
        markers.mark('vae')
        return result
    with patch.object(parent,'encode_image',tracked):
        yield


def enrich(ms):
    ms.update(action=ms['action_0']+ms['action_1'],vision_including_vae=ms['vision_condition']+ms['vae'],
              schedule_and_solver=ms['schedule']+ms['solver_0']+ms['solver_1'])
    check(all(math.isfinite(v) and v>=0 for v in ms.values()),'negative elapsed time')
    return ms


class Runner:
    def __init__(self,domain,uid):
        import torch
        import paths19
        self.torch=torch
        self.describe=paths19.describe
        self.command=paths19.command
        self.domain=domain
        self.lib=domain=='libero'
        if self.lib:
            import r19lib
            r19lib.configure()
            self.adapter=r19lib
        check(torch.cuda.device_count()==1,'need exactly one visible GPU')
        torch.cuda.set_device(0)
        props=torch.cuda.get_device_properties(0)
        check('GPU-'+str(props.uuid)==uid,'physical UUID mismatch')
        self.hardware=dict(uuid=uid,name=props.name,compute=[props.major,props.minor],
                           torch=str(torch.__version__),cuda=torch.version.cuda)
        if self.lib:
            self.engine=paths19.LiberoE()
            self.text=r19lib.text_source()[0]
            self.backend='easywam resident, eager, torch SDPA, FP32 weights/BF16 autocast'
        else:
            from service19 import Engine
            self.engine=Engine(domain)
            self.text=self.engine.ep.base.text
            self.backend=self.engine.backend
            gate=read(A/'checks'/domain/'gates'/(uid+'.json'))
            check(gate['backend']==self.engine.key,'graph backend drift')
        self.noise=self.describe(torch.randn((1,32,DIM[domain]),dtype=torch.float32,
                              generator=torch.Generator(device='cpu').manual_seed(42)))

        if not self.lib:
            check(gate['noise']==self.noise['sha256'],'noise gate')

    def memoize(self,xs,watch):
        from loopedwam.data.text import DEFAULT_PROMPT
        entries={}
        for j,x in enumerate(xs):
            watch.check()
            prompt=DEFAULT_PROMPT.format(task=x['text'])
            c,m=self.text(prompt)
            check(prompt in self.text.memo and c.shape==(128,4096) and m.shape==(128,),'T5 memo')
            entries[prompt]=[self.describe(c),self.describe(m)]
            if j%10==9:print(now(),'T5',j+1,len(xs),flush=True)
        self.torch.cuda.synchronize()
        check(set(entries)<=self.text.memo.keys(),'missing embedding')
        return entries

    def close(self):
        if not self.lib:self.engine.close()

    def replay(self):
        if not self.lib:
            self.close()
            self.engine.profile=True

    def sample(self,case,x,replay):
        torch=self.torch
        markers=Markers(torch) if replay else None
        obs,text=x['obs'],x['text']
        if not self.lib:
            self.engine.episode=str(x['input_id'])
        guard=(vae_timing(self.engine.net.parent,markers) if replay and not self.lib else nullcontext())
        with guard:
            torch.cuda.synchronize()
            start=clock()
            if replay:markers.mark('start_host')
            if self.lib:
                args=self.adapter.prepare([obs])
                if replay:markers.mark('preprocessing_text_noise')
                raw=self.engine.plan(case,args,mark=markers.mark if replay else None)
                if replay:markers.mark('return_cpu')
                cmd=self.adapter.commands(raw)[:,:10]
            else:
                cmd,_=self.engine.predict(case,obs,text,timed=True)
            if replay:markers.mark('postprocess')
            torch.cuda.synchronize()
            stop=clock()
        if self.lib:
            tensors=args
            normalized_or_raw=raw
        else:
            g=self.engine.graphs[case]
            tensors=[g.inputs[k] for k in ('first_frame_latents','proprio','context','context_mask','noise')]
            normalized_or_raw=g.output
        # All hashing, equality checks and file operations are outside the timed region.
        desc=[self.describe(t) for t in tensors]
        check(desc[-1]==self.noise,'seed-42 noise mismatch')
        evidence=dict(args_sha256=sig(desc),noise_sha256=desc[-1]['sha256'],
                      output=self.describe(normalized_or_raw),command=self.command(cmd))
        sample=dict(case=case,start_ns=start,stop_ns=stop,ms=(stop-start)*1e-6,**evidence)
        if replay:
            if self.lib:
                pieces=markers.segments(['start_host','preprocessing_text_noise','input','vae',
                                         *IN_GRAPH,'return_cpu','postprocess'])
            else:
                # The host stream explicitly waits on the graph stream before returning the CPU action.
                markers.events.update(g.events)
                pieces=markers.segments(['start_host','before_vae','vae','start',*IN_GRAPH,'postprocess'])
                pieces['preprocessing_text_noise']=pieces.pop('before_vae')
                pieces['input']=pieces.pop('start')
            sample['modules_ms']=enrich(pieces)
        return sample


def phase(runner,xs,identities,watch,folder,replay):
    n=len(xs)
    check_orders(n)
    check_orders(WARM)
    name='replay' if replay else 'plain'
    results=[]
    with (folder/(name+'.jsonl')).open('x') as f:
        for warm,count in [(True,WARM),(False,n)]:
            for j in range(count):
                # All four paths consume this same original observation, including during warm-up.
                x=xs[j]
                samples=[]
                for case in order(j):
                    watch.check()
                    s=runner.sample(case,x,replay)
                    watch.check()
                    samples.append(s)
                check(len({s['args_sha256'] for s in samples})==1,'model inputs differ by path')
                r=dict(phase=name,warmup=warm,identity=identities[j],uuid=watch.uid,
                       index=j,order=order(j),samples=samples)
                print(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False),file=f,flush=True)
                if not warm:results.append(r)
                if (j+1)%10==0:
                    os.fsync(f.fileno())
                    print(now(),name,'warm' if warm else 'formal',j+1,'/',count,flush=True)
    return results


def combine(plain,replay,n):
    check(len(plain)==len(replay)==n,'phase size')
    groups=[]
    records=[]
    for j,(a,b) in enumerate(zip(plain,replay,strict=True)):
        check(a['index']==b['index']==j and a['identity']==b['identity'] and a['uuid']==b['uuid'],'pair')
        check(a['order']==b['order']==order(j),'interleaving')
        check(not a['warmup'] and not b['warmup'],'warmup leakage')
        check(len(a['samples'])==len(b['samples'])==4,'missing path')
        values={}
        for c,x,y in zip(order(j),a['samples'],b['samples'],strict=True):
            check(c==x['case']==y['case'],'path mismatch')
            for key in ['args_sha256','noise_sha256','output','command']:
                check(x[key]==y[key],('instrumentation changed result',j,c,key))
            check(x['ms']==(x['stop_ns']-x['start_ns'])*1e-6>0 and 'modules_ms' not in x,'plain timer')
            values[c]=dict(total_ms=x['ms'],modules_ms=y['modules_ms'])
            records.append(dict(**a['identity'],uuid=a['uuid'],order=order(j),position=order(j).index(c),
                     command_match=True,output_match=True,**x,**values[c],replay_ms=y['ms'],
                     replay_start_ns=y['start_ns'],replay_stop_ns=y['stop_ns']))
        groups.append(values)
    return groups,records


def require_lease(uid):
    """Confirm a lock FD inherited from the task's supervising process."""
    check(os.environ.get('R19A_LEASE') and uid.startswith('GPU-') and ',' not in uid,'missing lease')
    p=A/'control/gpu_locks'/(uid+'.lock')
    held=False
    for fd in Path('/proc/self/fd').iterdir():
        try:
            if os.path.samefile(fd,p):
                fcntl.flock(int(fd.name),fcntl.LOCK_EX|fcntl.LOCK_NB)
                held=True
        except FileNotFoundError:
            pass
    check(held,'supervisor lock FD missing')


def seal(folder,domain,source_shas,uid,metadata):
    check(source(domain,uid)==source_shas,'input code changed')
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}
    doc=dict(status='ACCEPTED',domain=domain,n=COUNT[domain],uuid=uid,B=1,N=2,H=32,E=PREFIX[domain],
               ordered_cases=CASES,case_order='four-period Williams design',warmup_per_path=20,
               prefill='T5 prompt embeddings preloaded, per-call memo lookup included',
               wall='Synchronized B1 from raw observation through CPU control command. No simulator.',
               modules='Second replay uses CUDA events. Aggregate rows overlap components. Plain time has no markers.',
               weight=model(domain),source=source_shas,files=files,metadata=metadata,time=now())
    doc['signature_sha256']=sig(doc)
    write(folder/'acceptance.json',doc,seal=True)


def verify(domain):
    folder=D/domain
    doc=read(folder/'acceptance.json')
    signature=doc.pop('signature_sha256')
    check(sig(doc)==signature and doc['domain']==domain and doc['status']=='ACCEPTED','signed timing')
    for name,h in doc['files'].items():
        check(sha(folder/name)==h,('file changed',name))
    check(doc['weight']==model(domain) and doc['source']==source(domain,doc['uuid']),'provenance mismatch')
    _,rows=inputs(domain)
    check(rows==read(folder/'inputs.json'),'input archive changed')
    samples=[json.loads(l) for l in (folder/'occupancy.jsonl').read_bytes().splitlines()]
    check({s['source'] for s in samples}=={'NVML','nvidia-smi XML'},'incomplete ownership coverage')
    check(all(s['uuid']==doc['uuid'] and all(j['pid']==doc['metadata']['pid'] for j in s['jobs']) for s in samples),
          'foreign device context')
    check(len((folder/'raw.jsonl').read_bytes().splitlines())==4*COUNT[domain],'incomplete raw archive')
    print(now(),domain,'B1 verified',signature,flush=True)


def measure(domain,uid,folder):
    origin=source(domain,uid)
    xs,identities=inputs(domain)
    write(folder/'inputs.json',identities,seal=True)
    with Exclusive(uid,folder) as watch:
        runner=Runner(domain,uid)
        try:
            watch.verify_context()
            prompts=runner.memoize(xs,watch)
            write(folder/'prompts.json',prompts,seal=True)
            metadata=dict(hardware=runner.hardware,noise=runner.noise,backend=runner.backend,pid=os.getpid(),
                          embeddings=len(prompts),started=now(),lease=os.environ['R19A_LEASE'])
            watch.verify_context()
            plain=phase(runner,xs,identities,watch,folder,False)
            runner.replay()
            watch.verify_context()
            replay=phase(runner,xs,identities,watch,folder,True)
            watch.verify_context()
            metadata['finished']=now()
        finally:
            runner.close()
    groups,records=combine(plain,replay,COUNT[domain])
    write(folder/'raw.jsonl',''.join(json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n'
                                  for r in records),seal=True)
    result=timing(domain,groups,folder)
    check(result['status']=='COMPLETE','statistics failed')
    seal(folder,domain,origin,uid,metadata)


def main(domain):
    uid=os.environ.get('CUDA_VISIBLE_DEVICES','')
    require_lease(uid)
    final=D/domain
    final.mkdir(exist_ok=True)
    with (D/(domain+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (final/'acceptance.json').exists():
            verify(domain)
            return
        folder=D/'attempts'/domain/f'{time.time_ns()}-{os.getpid()}'
        folder.mkdir(parents=True)
        try:
            measure(domain,uid,folder)
        except BaseException as exc:
            retry=isinstance(exc,Contention)
            write(folder/'interrupted.json',dict(status='CONTENDED' if retry else 'FAILED',
                  uuid=uid,domain=domain,time=now(),trace=traceback.format_exc()))
            if retry:
                print(now(),'B1 attempt excluded',str(exc),flush=True)
                raise SystemExit(75) from exc
            raise
        # Keep archived inputs untouched. Publish the acceptance marker last.
        doc=read(folder/'acceptance.json')
        for name in [*sorted(doc['files']),'acceptance.json']:
            p=folder/name
            temp=final/('.commit-'+str(os.getpid())+'-'+name)
            os.link(p,temp)
            os.replace(temp,final/name)
        fd=os.open(final,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        verify(domain)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('domain',choices=tuple(COUNT))
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--verify',action='store_true')
    action.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args()
    if args.verify:verify(args.domain)
    elif args.check_inputs:check_inputs(args.domain)
    else:main(args.domain)
