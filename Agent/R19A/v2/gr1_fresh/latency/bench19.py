"""Exclusive paired B1 including a fresh native T5 encode in every request."""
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
from base19 import CASES,R13,check,model,now,read,sha,sig,signed,write
import placement19
from exclusive19 import Contention,Exclusive
from stats19 import timing
import numpy as np

COUNT={'robotwin':100,'robocasa_gr1':120}
DIM={'robotwin':14,'robocasa_gr1':29}
PREFIX={'robotwin':24,'robocasa_gr1':12}
WARM=20
T5_POLICY='Native T5 encoding once per request, including warm-up and replay. No cross-request memo.'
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
    if domain=='robotwin':
        return {**{k:array(obs['observation'][k]['rgb']) for k in ('head_camera','left_camera','right_camera')},
                'joints':array(obs['joint_action']['vector'])}
    from loopedwam.data.robocasa_gr1 import GR1_GROUPS
    return {k:array(obs[k]) for k in ['video.ego_view',*['state.'+name for name,_ in GR1_GROUPS]]}


def inputs(domain):
    from episodes19 import b1_inputs
    xs=list(b1_inputs(domain))
    check(len(xs)==COUNT[domain],('denominator',domain,len(xs)))
    rows=[]
    for j,x in enumerate(xs):
        check(isinstance(x['text'],str) and x['text'].strip(),'empty instruction')
        check(all(isinstance(x[k],str) and x[k].strip() for k in ('input_id','mode','task')),'input identity')
        row=dict(index=j,input_id=x['input_id'],mode=x['mode'],task=x['task'],
                 text=x['text'],sensors=raw_inputs(domain,x['obs']))
        row['input_sha256']=sig(dict(sensors=row['sensors'],text=row['text']))
        rows.append(row)
    check(len({r['input_id'] for r in rows})==len(rows),'duplicate B1 identity')
    counts=Counter((r['mode'],r['task']) for r in rows)
    if domain=='robotwin':
        check(Counter(m for m,t in counts)=={'clean':50,'randomized':50} and
              len({t for m,t in counts})==50 and set(counts.values())=={1},'mode coverage')
    else:
        check(Counter(m for m,t in counts)=={'tabletop':24} and set(counts.values())=={5},'tabletop coverage')
    return xs,rows


def placement(domain,uid,recorded=None):
    """Select once per run. A later receipt must not alter a sealed layer-wise run."""
    check(domain in COUNT and uid.startswith('GPU-') and Path(uid).name==uid,'device identity')
    path=placement19.receipt(domain,uid)
    check(path==A/'checks'/domain/'resident_v1'/(uid+'.json'),'placement source')
    present=path.is_file() if recorded is None else recorded['receipt'] is not None
    mode='layer-wise'
    decision='no_receipt'
    receipt=None
    if present:
        proof=placement19.approved(domain,uid)
        data=signed(path)
        # approved() is cached for the ledger. Recheck both live digests at sealing.
        check(proof['resident_gate']==sha(path) and data['binding']==placement19.binding(domain,uid)
              and proof['placement_src']==data['binding']['script'],'placement evidence changed')
        staged,fast=data['staged_s'],data['resident_s']
        check(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in staged+fast),
              'invalid placement diagnostic')
        receipt=dict(path=str(path),sha256=proof['resident_gate'],approved=proof,
                     staged_mean_s=sum(staged)/len(staged),resident_mean_s=sum(fast)/len(fast))
        if sum(fast)<sum(staged):
            mode='resident_v1'
            decision='resident_faster'
        else:
            decision='layer_wise_at_least_as_fast'
    module='resident19' if mode=='resident_v1' else 'request19'
    result=dict(domain=domain,uuid=uid,mode=mode,decision=decision,receipt=receipt,
                engine=module+'.Engine',engine_sha256=sha(A/'src'/(module+'.py')))
    if recorded is not None:
        check(recorded==result,'different T5 placement or receipt')
    return result


def source(domain,uid,choice=None):
    selected=placement(domain,uid,choice)
    paths=[Path(__file__).resolve(),D/'exclusive19.py',A/'src/paths19.py',A/'analysis19/stats19.py']
    paths.extend([A/'src/placement19.py',R13/'src/policy13.py'])
    if selected['receipt'] is not None:
        paths.extend([Path(selected['receipt']['path']),A/'src/resident19.py'])
    protocol=A/domain/'protocol.json'
    spec=read(protocol)
    check(spec['status']=='READY' and (spec['H'],spec['E'],spec['N'],spec['B'])==(32,PREFIX[domain],2,1),
          'unapproved protocol')
    if domain=='robotwin':
        check(spec['split']=='dev200_v1' and spec['denominator']==200
              and spec['manifest_sha256']==sha(spec['manifest']),'Dev200 manifest drift')
        paths.append(Path(spec['manifest']))
    paths.extend([A/'src/request19.py',A/'src/service19.py',A/'src/episodes19.py',protocol])
    gate=A/'checks'/domain/'gate.json'
    doc=read(gate)
    check(doc['status']=='PASS' and doc['domain']==domain and doc['weight']==model(domain),'CUDA gate required')
    local=A/'checks'/domain/'gates'/(uid+'.json')
    device=read(local)
    check(device['status']=='PASS' and device['domain']==domain and device['weight']==model(domain)
          and device['device']['uuid']==uid,'per-device gate')
    check(device['protocol_sha256']==doc['protocol_sha256']==sha(protocol),'protocol drift')
    for name,h in device['code'].items():
        check(sha(A/'src'/name)==h,'gate source drift')
    request_gate=A/'checks'/domain/'request_gates'/(uid+'.json')
    req=signed(request_gate)
    check(req['domain']==domain and req['uuid']==uid and req['status']=='PASS'
          and req['reference']==sig(doc) and req['actual']==sig(device)
          and req['entry']==sha(A/'src/request19.py') and req['tests']==sig(device['tests']),
          'fresh T5 gate missing or changed')
    paths.extend([local,gate,request_gate])
    return {str(p):sha(p) for p in paths}


def check_inputs(domain):
    """CPU verification only, including the serving adapter. No model or GPU creation."""
    import torch
    check(not torch.cuda.is_initialized(),'CPU only')
    check_orders(COUNT[domain])
    check_orders(WARM)
    xs,rows=inputs(domain)
    import policy13 as p
    for x in xs:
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


def t5_count(proxy):
    check(len(proxy.memo)==0,'T5 memo was not empty at request boundary')
    n=proxy.calls
    check(type(n) is int and n>=0,'invalid T5 count')
    return n


def t5_record(before,after):
    check(after==before+1,'expected one native T5 encode per request')
    return dict(before=before,after=after,empty_before=True,empty_after=True)


@contextmanager
def module_timing(parent,proxy,markers):
    original=parent.encode_image
    encode=type(proxy).__call__
    def text(instance,*args,**kwargs):
        if instance is not proxy:return encode(instance,*args,**kwargs)
        markers.mark('before_t5')
        result=encode(instance,*args,**kwargs)
        markers.mark('t5')
        return result
    def tracked(*args,**kwargs):
        markers.mark('before_vae')
        result=original(*args,**kwargs)
        markers.mark('vae')
        return result
    with patch.object(parent,'encode_image',tracked),patch.object(type(proxy),'__call__',text):
        yield


def enrich(ms):
    ms.update(action=ms['action_0']+ms['action_1'],vision_including_vae=ms['vision_condition']+ms['vae'],
              schedule_and_solver=ms['schedule']+ms['solver_0']+ms['solver_1'])
    check(all(math.isfinite(v) and v>=0 for v in ms.values()),'negative elapsed time')
    return ms


def engine_class(mode):
    if mode=='resident_v1':
        from resident19 import Engine
    else:
        check(mode=='layer-wise','unapproved T5 mode')
        from request19 import Engine
    return Engine


class Runner:
    def __init__(self,domain,uid,choice):
        import torch
        import paths19
        self.torch=torch
        self.describe=paths19.describe
        self.command=paths19.command
        self.domain=domain
        check(torch.cuda.device_count()==1,'need exactly one visible GPU')
        torch.cuda.set_device(0)
        props=torch.cuda.get_device_properties(0)
        check('GPU-'+str(props.uuid).removeprefix('GPU-')==uid,'physical UUID mismatch')
        self.hardware=dict(uuid=uid,name=props.name,compute=[props.major,props.minor],
                           torch=str(torch.__version__),cuda=torch.version.cuda)
        self.mode=placement(domain,uid,choice)['mode']
        self.engine=engine_class(self.mode)(domain)
        if self.mode=='resident_v1':
            check(self.engine.proof==choice['receipt']['approved'],'resident engine proof mismatch')
        check(self.engine.request_src==sha(A/'src/request19.py'),'T5 implementation drift')
        self.text=self.engine.ep.base.text
        self.check_engine()
        check(t5_count(self.text)==0,'T5 ran before the first request')
        self.backend=self.engine.backend
        gate=read(A/'checks'/domain/'gates'/(uid+'.json'))
        check(gate['backend']==self.engine.key,'graph backend drift')
        self.noise=self.describe(torch.randn((1,32,DIM[domain]),dtype=torch.float32,
                              generator=torch.Generator(device='cpu').manual_seed(42)))

        check(gate['noise']==self.noise['sha256'],'noise gate')

    def check_engine(self):
        expected='resident' if self.mode=='resident_v1' else 'layer-wise'
        check(self.engine.ep.t5==expected and self.text is self.engine.text is self.engine.ep.base.text,
              'T5 placement or request proxy changed')

    def close(self):
        self.engine.close()

    def replay(self):
        self.close()
        self.engine.profile=True

    def sample(self,case,x,replay):
        torch=self.torch
        markers=Markers(torch) if replay else None
        obs,text=x['obs'],x['text']
        self.engine.episode=str(x['input_id'])
        guard=module_timing(self.engine.net.parent,self.text,markers) if replay else nullcontext()
        self.check_engine()
        before=t5_count(self.text)
        with guard:
            torch.cuda.synchronize()
            start=clock()
            if replay:markers.mark('start_host')
            cmd,_=self.engine.predict(case,obs,text,timed=True)
            if replay:markers.mark('postprocess')
            torch.cuda.synchronize()
            stop=clock()
        t5=t5_record(before,t5_count(self.text))
        self.check_engine()
        g=self.engine.graphs[case]
        tensors=[g.inputs[k] for k in ('first_frame_latents','proprio','context','context_mask','noise')]
        normalized_or_raw=g.output
        # All hashing, equality checks and file operations are outside the timed region.
        desc=[self.describe(t) for t in tensors]
        check(desc[-1]==self.noise,'seed-42 noise mismatch')
        evidence=dict(args_sha256=sig(desc),noise_sha256=desc[-1]['sha256'],
                      output=self.describe(normalized_or_raw),command=self.command(cmd))
        sample=dict(case=case,start_ns=start,stop_ns=stop,ms=(stop-start)*1e-6,t5=t5,
                    placement=self.mode,**evidence)
        if replay:
            # The host stream waits on the graph stream before returning the CPU action.
            markers.events.update(g.events)
            pieces=markers.segments(['start_host','before_t5','t5','before_vae','vae','start',*IN_GRAPH,'postprocess'])
            pieces['preprocessing']=pieces.pop('before_t5')
            pieces['noise_and_image_transfer']=pieces.pop('before_vae')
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
        for k in ('args_sha256','noise_sha256'):
            check(len({x[k] for x in a['samples']+b['samples']})==1,('paired input mismatch',j,k))
        values={}
        for c,x,y in zip(order(j),a['samples'],b['samples'],strict=True):
            check(c==x['case']==y['case'],'path mismatch')
            for key in ['args_sha256','noise_sha256','output','command','placement']:
                check(x[key]==y[key],('instrumentation changed result',j,c,key))
            check(x['ms']==(x['stop_ns']-x['start_ns'])*1e-6>0 and 'modules_ms' not in x,'plain timer')
            check(y['ms']==(y['stop_ns']-y['start_ns'])*1e-6>0 and y['modules_ms'],'replay timer')
            values[c]=dict(total_ms=x['ms'],modules_ms=y['modules_ms'])
            records.append(dict(**a['identity'],uuid=a['uuid'],order=order(j),position=order(j).index(c),
                     command_match=True,output_match=True,**x,**values[c],replay_ms=y['ms'],
                     replay_start_ns=y['start_ns'],replay_stop_ns=y['stop_ns'],replay_t5=y['t5']))
        groups.append(values)
    return groups,records


def require_lease(uid):
    """Confirm a lock FD inherited from the task's supervising process."""
    check(os.environ.get('R19A_LEASE') and uid.startswith('GPU-') and ',' not in uid,'missing lease')
    from resources19 import LOCKS
    p=LOCKS/(uid+'.lock')
    held=False
    for fd in Path('/proc/self/fd').iterdir():
        try:
            if os.path.samefile(fd,p):
                # Re-flocking an unlocked FD could accidentally acquire a new lease.
                info=(Path('/proc/self/fdinfo')/fd.name).read_text()
                held=any(line.startswith('lock:') and line.split()[2:5]==['FLOCK','ADVISORY','WRITE']
                         for line in info.splitlines())
                if held:break
        except FileNotFoundError:
            pass
    check(held,'supervisor lock FD missing')


def seal(folder,domain,source_shas,uid,metadata):
    choice=metadata['t5_placement']
    check(source(domain,uid,choice)==source_shas,'input code changed')
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}
    proto=A/domain/'protocol.json'
    doc=dict(status='ACCEPTED',domain=domain,protocol_sha256=sha(proto),n=COUNT[domain],uuid=uid,B=1,N=2,H=32,E=PREFIX[domain],
               ordered_cases=CASES,case_order='four-period Williams design',warmup_per_path=20,
               t5=T5_POLICY,cross_request_cache=False,placement=choice['mode'],
               wall='Synchronized B1 from raw observation through CPU control command. No simulator.',
               modules='Second replay uses CUDA events. Aggregate rows overlap components. Plain time has no markers.',
               weight=model(domain),source=source_shas,files=files,metadata=metadata,time=now())
    if domain=='robotwin':
        dev=read(proto)
        doc.update(benchmark='RoboTwin-Dev200',official_full=False,development_subset=True,
                   split=dev['split'],manifest_sha256=dev['manifest_sha256'])
    doc['signature_sha256']=sig(doc)
    write(folder/'acceptance.json',doc,seal=True)


def audit_phases(folder,rows,uid,mode):
    def records(name):
        return [json.loads(line) for line in (folder/(name+'.jsonl')).read_bytes().splitlines()]
    by_pass=[]
    t5_calls=0
    for name in ('plain','replay'):
        series=records(name)
        check(len(series)==WARM+len(rows),'wrong phase size')
        for k,group in enumerate(series):
            warm=k<WARM
            j=k if warm else k-WARM
            check(group['index']==j and group['identity']==rows[j] and group['phase']==name
                  and group['warmup'] is warm and group['uuid']==uid and group['order']==order(j)
                  and [x['case'] for x in group['samples']]==order(j),'timing series order or identity')
            for sample in group['samples']:
                check(sample['placement']==mode,'mixed T5 placement')
                check(sample['t5']==t5_record(t5_calls,t5_calls+1),'non-contiguous T5 counter')
                if name=='replay':check(sample['modules_ms']['t5']>0,'missing T5 module time')
                t5_calls+=1
        by_pass.append(series[WARM:])
    groups,raw=combine(*by_pass,len(rows))
    check(records('raw')==raw and records('timing_groups')==groups,'archived B1 values disagree')
    return t5_calls


def verify(domain,folder=None):
    folder=folder or D/domain
    doc=read(folder/'acceptance.json')
    signature=doc.pop('signature_sha256')
    check(sig(doc)==signature and doc['domain']==domain and doc['status']=='ACCEPTED','signed timing')
    for name,h in doc['files'].items():
        check(sha(folder/name)==h,('file changed',name))
    choice=doc['metadata']['t5_placement']
    check(doc['metadata']['hardware']['uuid']==doc['uuid'] and doc['placement']==choice['mode']
          and doc['weight']==model(domain) and doc['source']==source(domain,doc['uuid'],choice),
          'provenance mismatch')
    gate=read(A/'checks'/domain/'gates'/(doc['uuid']+'.json'))
    check(doc['protocol_sha256']==gate['protocol_sha256'] and doc['ordered_cases']==CASES
          and (doc['B'],doc['H'],doc['E'],doc['N'],doc['n'],doc['warmup_per_path'])
          ==(1,32,PREFIX[domain],2,COUNT[domain],WARM),'B1 configuration changed')
    check(sig(doc['metadata']['backend'])==gate['backend']
          and doc['metadata']['noise']['sha256']==gate['noise'],'B1 backend or noise changed')
    _,rows=inputs(domain)
    check(rows==read(folder/'inputs.json'),'input archive changed')
    samples=[json.loads(l) for l in (folder/'occupancy.jsonl').read_bytes().splitlines()]
    check({s['source'] for s in samples}=={'NVML','nvidia-smi XML'},'incomplete ownership coverage')
    check(all(s['uuid']==doc['uuid'] and all(j['pid']==doc['metadata']['pid'] for j in s['jobs']) for s in samples),
          'foreign device context')
    check({s['source'] for s in samples if s['jobs']}=={'NVML','nvidia-smi XML'},'missing owner evidence')
    check(doc['t5']==T5_POLICY and doc['cross_request_cache'] is False,'wrong timing protocol')
    check(audit_phases(folder,rows,doc['uuid'],doc['placement'])==doc['metadata']['t5_calls']==2*len(CASES)*(WARM+len(rows)),
          'T5 request count mismatch')
    print(now(),domain,'B1 verified',signature,flush=True)


def measure(domain,uid,folder):
    choice=placement(domain,uid)
    origin=source(domain,uid,choice)
    xs,identities=inputs(domain)
    write(folder/'inputs.json',identities,seal=True)
    with Exclusive(uid,folder) as watch:
        runner=Runner(domain,uid,choice)
        try:
            watch.verify_context()
            metadata=dict(hardware=runner.hardware,noise=runner.noise,backend=runner.backend,pid=os.getpid(),t5_placement=choice,
                          started=now(),lease=os.environ['R19A_LEASE'])
            plain=phase(runner,xs,identities,watch,folder,False)
            runner.replay()
            watch.verify_context()
            replay=phase(runner,xs,identities,watch,folder,True)
            watch.verify_context()
            metadata['t5_calls']=t5_count(runner.text)
            check(metadata['t5_calls']==2*len(CASES)*(WARM+len(xs)),'unexpected T5 calls')
            metadata['finished']=now()
        finally:
            runner.close()
    groups,records=combine(plain,replay,COUNT[domain])
    write(folder/'raw.jsonl',''.join(json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n'
                                  for r in records),seal=True)
    result=timing(domain,groups,folder)
    check(result['status']=='COMPLETE' and result['input_coverage_verified'] and
          result['inputs_sha256']==sha(folder/'inputs.json'),'statistics or manifest verification failed')
    seal(folder,domain,origin,uid,metadata)
    verify(domain,folder)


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
