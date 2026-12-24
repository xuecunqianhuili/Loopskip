"""One resident policy, four private harness clients and a synchronous wave barrier."""
from protocol09 import *
from protocol09 import validate as validate09
import protocol11 as protocol
from devices import rendering, require, gl_uuid, now
from types import SimpleNamespace
from contextlib import contextmanager
import asyncio, multiprocessing as mp, traceback, io, signal, ctypes
from common import LOG
from monitor09 import log
import numpy as np


def follow_parent(expected):
    """Linux PR_SET_PDEATHSIG plus explicit check for the fork-to-prctl race."""
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGTERM,0,0,0)!=0:
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err))
    if os.getppid()!=int(expected):
        raise SystemExit(75)


def controlled_exit(signum,frame):
    signal.signal(signum,signal.SIG_IGN)
    raise SystemExit(75)


class Journal:
    def __init__(self,folder,gpu):
        self.path=folder/f'gpu{gpu}_events.jsonl'
        self.state=dict(pid=os.getpid(),gpu=int(os.environ['R08_GPU']),worker=gpu,wave=None)
    def event(self,phase,**details):
        if 'wave' in details: self.state['wave']=details['wave']
        log(self.path,dict(self.state,phase=phase,utc=now(),stamp_ns=time.time_ns(),**details))


def classify_slot_error(exc,procs,journal):
    if isinstance(exc,(EOFError,BrokenPipeError,ConnectionResetError)):
        for proc in procs: proc.join(.25)
    codes=[proc.exitcode for proc in procs]
    # Spawn/import failures use nonzero positive exit codes. They require diagnosis,
    # while a killed slot or an interrupted pipe is a retriable infrastructure event.
    pipe_error=isinstance(exc,(EOFError,BrokenPipeError,ConnectionResetError))
    killed=any(rc is not None and rc<0 for rc in codes)
    positive=any(rc not in (None,0,75) and rc>0 for rc in codes)
    retry=pipe_error and (killed or not positive)
    journal.event('client_failure',exit_codes=codes,pipe_error=pipe_error,retriable=retry,
                  exception=repr(exc),trace=traceback.format_exc())
    return retry


class PipeConnection:
    """A SyncEpisodeRunner connection. Only one physical action is returned to each step."""
    def __init__(self,pipe,bench,s):
        self.pipe,self.bench,self.s=pipe,bench,s
        self.step=0
        self.times=[]

    async def start_episode(self,payload):
        assert payload['task']['episode_idx']==self.s['episode']
        state=np.asarray(self.bench._env.get_sim_state(),dtype='<f8')
        self.state=state.tolist()
        assert raw_sha(self.state,'<f8')==self.bench.initial_hash
        assert state.ndim==1 and np.isfinite(state).all()

    async def act(self,obs):
        assert obs['physical_step']==self.step
        j=self.step%8
        if not j:
            start=time.perf_counter_ns()
            self.pipe.send(('obs',obs))
            self.chunk=self.pipe.recv()
            self.times.append([start,time.perf_counter_ns()])
            assert self.chunk.shape==(8,7) and self.chunk.dtype==np.float32
        self.step+=1
        return dict(actions=self.chunk[j].copy())

    async def end_episode(self,result):
        assert self.step==result['steps']==len(self.bench.actions)
        m=result['metrics']
        assert m['initial_state_sha256']==self.bench.initial_hash
        assert m['action_sha256']==raw_sha(self.bench.actions)


def simulate(pipe,slot,parent_pid):
    follow_parent(parent_pid)
    # EGL import order is the same as R08. No CUDA policy in this process.
    rendering()
    from fullbench import ResumeBenchmark
    class TimedBenchmark(ResumeBenchmark):
        def reset(self,task):
            obs=super().reset(task)
            self.start_ns=time.perf_counter_ns()
            self.stop_ns=None
            return obs

        def step(self,action):
            result=super().step(action)
            if result.done or len(self.actions)==MAX_STEPS[self.suite]:
                self.stop_ns=time.perf_counter_ns()
            return result

    from vla_eval.runners import SyncEpisodeRunner
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    runner=SyncEpisodeRunner()
    bench=None
    task_key=None
    try:
        while True:
            s=pipe.recv()
            if s is None: break
            assert s['slot']==slot
            suite,t,e=key(s)
            if task_key!=(suite,t) or e<=bench.last:
                if bench is not None: bench.cleanup()
                bench=TimedBenchmark(suite=suite,task_id=t,seed=42,prefix=8,
                        fast_render=True,max_steps=MAX_STEPS[suite],videos=0,video_root=REC)
                task=bench.get_tasks()[0]
                task_key=(suite,t)
            conn=PipeConnection(pipe,bench,s)
            result=asyncio.run(runner.run_episode(bench,dict(task,episode_idx=e),conn,
                max_steps=MAX_STEPS[suite]))
            m=result['metrics']
            assert gl_uuid()==MAP[int(os.environ['R08_GPU'])]['visible']
            assert bench.stop_ns and bench.start_ns < bench.stop_ns
            pipe.send(('end',dict(instruction=task['name'],initial_state=conn.state,initial_state_sha256=m['initial_state_sha256'],
                commands=bench.actions,steps=result['steps'],action_sha256=m['action_sha256'],
                success=bool(m['success']),terminal='success' if m['success'] else 'timeout',
                episode_ns=[bench.start_ns,bench.stop_ns],request_ns=conn.times,
                request_ms=[(b-a)*1.e-6 for a,b in conn.times],planning_s=sum(b-a for a,b in conn.times)*1.e-9,
                wall_s=(bench.stop_ns-bench.start_ns)*1.e-9)))
    except BaseException:
        try: pipe.send(('error',traceback.format_exc()))
        finally: raise
    finally:
        if bench is not None: bench.cleanup()
        pipe.close()


@contextmanager
def clients(journal):
    ctx=mp.get_context('spawn')
    pipes=[]
    procs=[]
    try:
        for i in range(4):
            parent,child=ctx.Pipe()
            proc=ctx.Process(target=simulate,args=(child,i,os.getpid()))
            proc.start()
            child.close()
            pipes.append(parent)
            procs.append(proc)
            journal.event('client_spawn',slot=i,child_pid=proc.pid)
        yield pipes,procs
        for pipe in pipes: pipe.send(None)
        for proc in procs:
            proc.join(120)
            if proc.exitcode is not None and proc.exitcode<0:
                raise EOFError('client exited by signal')
            assert proc.exitcode==0,proc.exitcode
    except BaseException as exc:
        if classify_slot_error(exc,procs,journal): raise SystemExit(75) from exc
        raise
    finally:
        for pipe in pipes: pipe.close()
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(20)
                if proc.is_alive(): proc.kill()
            proc.join()
        journal.event('clients_closed',exit_codes=[p.exitcode for p in procs])


def benchmark_input(obs):
    return dict(agentview=np.stack([o['images']['agentview'] for o in obs]),
                wrist=np.stack([o['images']['wrist'] for o in obs]),
                states=np.stack([o['states'] for o in obs]),
                tasks=np.asarray([o['task_description'] for o in obs]))


def save_inputs(obs,wave):
    v=benchmark_input(obs)
    p=C/f'b1_{wave}.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as saved:
            assert all(np.array_equal(saved[k],a) for k,a in v.items())
    else:
        buf=io.BytesIO()
        np.savez(buf,**v)
        atomic(p,buf.getvalue(),raw=True)


def make_server(policy):
    from adapter.harness import WAMServer
    class Server(WAMServer):
        def _record(self,obs,trace,raw,telemetry):
            out=super()._record(obs,trace,raw,telemetry)
            trace[-1].update(raw_plan_sha256=raw_sha(raw),raw_plans=raw.tolist(),
                camera_sha256={v:hashlib.sha256(obs['images'][v].tobytes()).hexdigest() for v in ('agentview','wrist')},
                proprio_sha256=raw_sha(obs['states'],'<f8'))
            return out
    server=Server(policy,batch_size=4,wait_ms=15)
    assert server.query_graphs is None and server.action_ensemble=='newest'
    return server


def execute(server,meta,top,wave,pipes,on_first=None,sync=None,journal=None):
    slots=wave['slots']
    rows=[dict(**meta,**top,**s,wave=wave['wave'],plans=[],batch_ms=[],batch_ns=[]) for s in slots]
    server.sessions={i:key(s) for i,s in enumerate(slots)}
    server.policy.slots={k:i for i,k in server.sessions.items()}
    server.traces={k:[] for k in server.sessions.values()}
    for pipe,s in zip(pipes,slots,strict=True): pipe.send(s)
    pending=list(range(4))
    j=0
    while pending:
        live,inputs=[],[]
        if journal: journal.event('waiting',plan=j,pending=pending)
        for i in pending:
            if not pipes[i].poll(1500): raise TimeoutError(f"slot {i} timed out at plan {j}")
            event,data=pipes[i].recv()
            if event=='end':
                assert j>0
                rows[i].update(data)
                if journal: journal.event('slot_end',slot=i,steps=data['steps'],terminal=data['terminal'],
                                          action_sha256=data['action_sha256'])
                continue
            if event=='error': raise RuntimeError(data)
            assert event=='obs' and data['physical_step']==j*8
            inputs.append(data)
            live.append(i)
        if not live: break
        if j==0:
            assert live==[0,1,2,3]
            if on_first: on_first(inputs, wave['wave'])
        if sync: sync()
        t0=time.perf_counter_ns()
        outputs=server.predict_batch(inputs,[SimpleNamespace(session_id=i) for i in live])
        if sync: sync()
        t1=time.perf_counter_ns()
        ms=(t1-t0)*1.e-6
        for i,out in zip(live,outputs,strict=True):
            event=server.traces[server.sessions[i]][-1]
            assert event['active_slots']==live and event['slot']==i and event['inference_batch']==4
            assert (event['K'],event['H'],event['E'],event['N'])==(meta['K'],8,8,meta['N'])
            assert (event['video_depth'],event['action_blocks'])==(30,meta['action_blocks'])
            assert event['route']==meta['path'] and event['d']==meta['d']
            rows[i]['batch_ns'].append([t0,t1])
            rows[i]['plans'].append(out['actions'].tolist())
            rows[i]['batch_ms'].append(ms)
            pipes[i].send(out['actions'])
        if journal: journal.event('dispatched',plan=j,active=live,
                         hashes=[raw_sha(x['actions']) for x in outputs])
        pending=live
        j+=1
    for i,row in enumerate(rows):
        trace=server.traces[server.sessions[i]]
        for field in ('raw_plan_sha256','rgb_sha256','active_slots','camera_sha256','raw_plans','proprio_sha256'):
            row[field]=[r[field] for r in trace]
        for field in ('visual_slots','physical_ids','core'):
            row[field]=list(trace[0][field])
            assert all(list(ev[field])==row[field] for ev in trace)
        row['vision_calls']=sum(r['video_depth'] for r in trace)
        row['action_calls']=sum(r['action_blocks'] for r in trace)
        row['loop_calls']=sum(r['K']*r['N'] for r in trace)
        row['first_frame_sha256']=row['rgb_sha256'][0]
        row['requests']=len(trace)
        row['plan_sha256']=[raw_sha(p) for p in row['plans']]
    validate(rows,meta,wave,top)
    return rows


TIMING=('request_ms','batch_ms','wall_s','episode_ns','batch_ns','request_ns','planning_s')


def fixed(rows):
    return [{k:v for k,v in r.items() if k not in TIMING} for r in rows]


def validate(rows,meta,wave,top):
    validate09(rows,meta,wave,top)
    phys=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
    for r in rows:
        n=r['requests']
        assert r['instruction'] and n>0
        assert r['visual_slots']==meta['action_slots']*meta['N']
        assert r['physical_ids']==[phys[i] for i in r['visual_slots']]
        assert r['core']==([6,3] if meta['path']=='B' else [6]*meta['K'])
        assert len(r['visual_slots'])==meta['action_blocks']==(sum(r['core'])+6)*meta['N']
        assert r['vision_calls']==30*n and r['action_calls']==meta['action_blocks']*n
        assert r['loop_calls']==meta['K']*meta['N']*n
        assert n==len(r['request_ns'])==len(r['batch_ns'])==len(r['proprio_sha256'])==len(r['camera_sha256'])
        assert all(set(view)=={'agentview','wrist'} and all(len(v)==64 for v in view.values()) for view in r['camera_sha256'])
        a,b=r['episode_ns']
        assert r['wall_s']==(b-a)*1.e-9 and 0<r['planning_s']<=r['wall_s']
        assert r['planning_s']==sum(y-x for x,y in r['request_ns'])*1.e-9
        assert [raw_sha(u) for u in r['raw_plans']]==r['raw_plan_sha256']
        raw=np.asarray(r['raw_plans'],dtype='<f4')
        assert raw.shape==(n,8,7) and np.isfinite(raw).all()
        raw[...,6]=np.sign(1-2*raw[...,6])
        assert np.array_equal(raw,np.asarray(r['plans'],dtype='<f4'))
        for j,((x,y),(t,u)) in enumerate(zip(r['request_ns'],r['batch_ns'],strict=True)):
            assert a<=x<=t<u<=y<=b
            assert r['request_ms'][j]==(y-x)*1.e-6 and r['batch_ms'][j]==(u-t)*1.e-6
            assert all(rows[i]['batch_ns'][j]==[t,u] for i in r['active_slots'][j])
            a=y


def committed(case,stage,meta,pl,w):
    entry=read(wave_path(case,stage,w))
    assert entry.pop('entry_sha256')==canonical(entry)
    assert canonical(entry['rows'])==entry['sha256'] and entry['execution']['signature']==meta
    wave=pl['protocol']['waves'][w]
    top=pl['protocol']['topology'][wave['worker']]
    assert entry['execution']['topology']==top and entry['peak_GiB']>0
    validate(entry['rows'],meta,wave,top)
    return entry['rows']


def run(case,stage,attempt,journal):
    import torch
    g=int(os.environ['R08_GPU'])
    journal.event('verify_protocol')
    pl=protocol.verified()
    journal.event('check_device',protocol_sha256=pl['protocol_sha256'])
    require(g)
    import random
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    rendering()
    from paths11 import Resident
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    meta=protocol.spec(case,pl)
    p=pl['protocol']
    logical=int(os.environ['R11_WORKER'])
    top=p['topology'][logical]
    assert top['gpu']==g and g!=7
    assert os.environ['CUDA_VISIBLE_DEVICES']==top['uuid'] and top['egl']==int(os.environ['MUJOCO_EGL_DEVICE_ID'])
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==top['uuid']
    assert meta==read(RESULTS/case/'spec.json')
    assert stage in ('repeatA','repeatB','formal')
    if stage=='formal':
        gate=read(C/f'G3_{case}.json')
        assert gate['status']=='PASS' and gate['spec']==meta
    selected=[w for w in p['waves'] if w['worker']==logical and (stage=='formal' or w['wave'] in p['repeat'])]
    todo=[]
    for w in selected:
        if wave_path(case,stage,w['wave']).exists():
            committed(case,stage,meta,pl,w['wave'])
        else: todo.append(w)
    if not todo: return
    journal.event('load_model',wave=todo[0]['wave'],remaining=[w['wave'] for w in todo])
    policy=Resident(case,protocol.model_path(meta['model']),8,8,meta['N'],noise_seed=meta['noise_seed'],route=meta['path'])
    server=make_server(policy)
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert not any(any(k in name.lower() for k in ('lora','future_head','aux_head'))
                   for name,_ in policy.net.named_parameters())
    with clients(journal) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),clients=[proc.pid for proc in procs],attempt=attempt,
                  started=now(),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  topology=top,signature=meta)
        for wave in todo:
            w=wave['wave']
            print(now(),case,stage,'start',w,flush=True)
            journal.event('wave_start',wave=w,slots=wave['slots'])
            t0=time.monotonic()
            rows=execute(server,meta,top,wave,pipes,save_inputs if case=='C3_S42' and stage!='formal' and w in (0,62,248) else None,torch.cuda.synchronize,journal)
            entry=dict(rows=rows,sha256=canonical(rows),execution=info,end=now(),wave_s=time.monotonic()-t0,
                       peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            entry['entry_sha256']=canonical(entry)
            atomic(wave_path(case,stage,w),entry)
            journal.event('committed',wave=w,sha256=entry['sha256'])
            print(now(),case,stage,'committed',w,'steps',[r['steps'] for r in rows],flush=True)


def main(case,stage,attempt,parent_pid):
    assert case in protocol.CASES and stage in ('repeatA','repeatB','formal') and attempt.isdigit()
    folder=LOG/'eval'/case/os.environ['R11_PHASE']/attempt
    gpu=int(os.environ['R11_WORKER'])
    journal=Journal(folder,gpu)
    signal.signal(signal.SIGTERM,controlled_exit)
    try:
        journal.event('startup',case=case,stage=stage,attempt=attempt,parent_pid=int(parent_pid))
        follow_parent(parent_pid)
        run(case,stage,attempt,journal)
        journal.event('complete')
    except BaseException as exc:
        journal.event('interrupted',exception=repr(exc),trace=traceback.format_exc())
        raise


if __name__=='__main__':
    main(*sys.argv[1:])
