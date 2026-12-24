"""One resident policy, four private harness clients and a synchronous wave barrier."""
from protocolf import *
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
        self.state=dict(pid=os.getpid(),gpu=gpu,wave=None)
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
        self.request_start_ns,self.request_end_ns=[],[]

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
            stop=time.perf_counter_ns()
            self.request_start_ns.append(start)
            self.request_end_ns.append(stop)
            self.times.append((stop-start)*1.e-6)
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
    from vla_eval.runners import SyncEpisodeRunner
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    class TimedBenchmark(ResumeBenchmark):
        """Stamp a real slot locally. Stop at its own terminal step, before the next barrier."""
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
    runner=SyncEpisodeRunner()
    bench=None
    task_key=None
    try:
        while True:
            s=pipe.recv()
            if s is None: break
            assert s['slot']==slot
            suite,t,e=key(s)
            t0=time.perf_counter()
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
            pipe.send(('end',dict(initial_state=conn.state,initial_state_sha256=m['initial_state_sha256'],
                commands=bench.actions,steps=result['steps'],action_sha256=m['action_sha256'],
                success=bool(m['success']),terminal='success' if m['success'] else 'timeout',
                request_ms=conn.times,wall_s=time.perf_counter()-t0,
                start_ns=bench.start_ns,end_ns=bench.stop_ns,
                request_start_ns=conn.request_start_ns,request_end_ns=conn.request_end_ns,
                episode_s=(bench.stop_ns-bench.start_ns)*1.e-9,
                planning_s=(sum(conn.request_end_ns)-sum(conn.request_start_ns))*1.e-9)))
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


def save_inputs(obs):
    v=benchmark_input(obs)
    p=C/'b1_inputs.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as saved:
            assert all(np.array_equal(saved[k],a) for k,a in v.items())
    else:
        buf=io.BytesIO()
        np.savez(buf,**v)
        atomic(p,buf.getvalue(),raw=True)


class CallTrace:
    """Observe the actual physical blocks visited by the resident's native B4 call.

    LoopMoT does not call block.forward. Its attention IO builder receives the real
    block object on every visit, including repeats. These process-local wrappers
    inspect identity and shape only, without touching tensors or the model files.
    """
    def __init__(self,policy):
        self.policy=policy
        net=policy.net
        pm,am=net.parent.mot,net.student
        assert pm is not am
        video,action=pm.mixtures['video'],am.mixtures['action']
        ids=lambda expert:{id(block):i for i,block in enumerate(expert.blocks)}
        vi,ai=ids(video),ids(action)
        assert len(vi)==len(ai)==12
        v_io,a_io=pm._build_expert_attention_io,am._build_expert_attention_io
        orig_prefill,orig_velocity=pm.prefill_video_cache_tensor,net.velocity

        def record_video(expert,block,x,*args,**kwargs):
            assert expert is video and len(x)==self.batch and not self.actions
            self.video.append(vi[id(block)])
            return v_io(expert,block,x,*args,**kwargs)

        def record_action(expert,block,x,*args,**kwargs):
            assert expert is action and len(x)==self.batch
            self.actions[-1].append(ai[id(block)])
            return a_io(expert,block,x,*args,**kwargs)

        def prefill(tokens,*args,**kwargs):
            self.prefills+=1
            self.batch=len(tokens)
            return orig_prefill(tokens,*args,**kwargs)

        def velocity(z,*args,**kwargs):
            assert not kwargs.get('teacher',False) and z.shape==(self.batch,8,7)
            self.horizon=z.shape[1]
            self.actions.append([])
            self.loops.append(kwargs['loops'])
            self.stride.append(kwargs['d'])
            return orig_velocity(z,*args,**kwargs)

        pm._build_expert_attention_io=record_video
        am._build_expert_attention_io=record_action
        pm.prefill_video_cache_tensor=prefill
        net.velocity=velocity

    def begin(self):
        self.video,self.actions,self.loops,self.stride=[],[],[],[]
        self.batch=self.prefills=self.horizon=0

    def finish(self):
        assert self.loops and len(set(self.loops))==len(set(self.stride))==1
        assert self.loops==[a.count(3) for a in self.actions]
        record=dict(Kv=self.video.count(3),Ka=self.loops[0],N=len(self.actions),
                    d=self.stride[0],H=self.horizon,E=self.policy.exec_prefix,batch=self.batch,
                    video_depth=len(self.video),action_blocks=sum(map(len,self.actions)),
                    video_rounds=self.video.count(3),action_rounds=sum(self.loops),
                    video_prefills=self.prefills,velocity_calls=len(self.loops),
                    video_order=self.video,action_order=self.actions)
        assert record==EXPECTED_TRACE,record
        return record


def make_server(policy):
    from adapter.harness import WAMServer
    class Server(WAMServer):
        def _record(self,obs,trace,raw,telemetry):
            out=super()._record(obs,trace,raw,telemetry)
            trace[-1]['raw_plan_sha256']=raw_sha(raw)
            return out
    server=Server(policy,batch_size=4,wait_ms=15)
    assert server.query_graphs is None and server.action_ensemble=='newest'
    server.observer=CallTrace(policy)
    return server


def execute(server,meta,top,wave,pipes,on_first=None,sync=None,journal=None):
    slots=wave['slots']
    rows=[dict(**meta,**top,**s,wave=wave['wave'],plans=[],batch_ms=[],call_trace=[]) for s in slots]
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
            if on_first: on_first(inputs)
        if sync: sync()
        server.observer.begin()
        t0=time.perf_counter_ns()
        outputs=server.predict_batch(inputs,[SimpleNamespace(session_id=i) for i in live])
        if sync: sync()
        ms=(time.perf_counter_ns()-t0)*1.e-6
        record=server.observer.finish()
        for i,out in zip(live,outputs,strict=True):
            event=server.traces[server.sessions[i]][-1]
            assert event['active_slots']==live and event['slot']==i and event['inference_batch']==4
            assert (event['K'],event['H'],event['E'],event['N'])==(4,8,8,5)
            assert (event['video_depth'],event['action_blocks'])==(30,150)
            rows[i]['plans'].append(out['actions'].tolist())
            rows[i]['batch_ms'].append(ms)
            rows[i]['call_trace'].append(record)
            pipes[i].send(out['actions'])
        if journal: journal.event('dispatched',plan=j,active=live,call_trace=record,batch_ms=ms,
                         hashes=[raw_sha(x['actions']) for x in outputs])
        pending=live
        j+=1
    for i,row in enumerate(rows):
        trace=server.traces[server.sessions[i]]
        for field in ('raw_plan_sha256','rgb_sha256','active_slots'):
            row[field]=[r[field] for r in trace]
        row['first_frame_sha256']=row['rgb_sha256'][0]
        row['requests']=len(trace)
        row['plan_sha256']=[raw_sha(p) for p in row['plans']]
    validate(rows,meta,wave,top)
    timing(rows)
    return rows


def run(case,stage,attempt,journal):
    import torch
    g=int(os.environ['R08_GPU'])
    journal.event('verify_protocol')
    pl=verified()
    journal.event('check_device',protocol_sha256=pl['protocol_sha256'])
    require(g)
    rendering()
    from inference import Resident
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    meta=spec(case,pl)
    p=pl['protocol']
    top=next(t for t in p['topology'] if t['gpu']==g)
    assert os.environ['CUDA_VISIBLE_DEVICES']==top['uuid'] and top['egl']==int(os.environ['MUJOCO_EGL_DEVICE_ID'])
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==top['uuid']
    assert meta==read(RESULTS/case/'spec.json')
    assert stage in ('repeatA','repeatB','formal')
    if stage=='formal':
        gate=read(C/f'repeat_{case}.json')
        assert gate['status']=='PASS' and gate['spec']==meta
    selected=[w for w in p['waves'] if w['gpu']==g and (stage=='formal' or w['wave'] in p['repeat'])]
    todo=[]
    for w in selected:
        if wave_path(case,stage,w['wave']).exists():
            committed(case,stage,meta,pl,w['wave'])
        else: todo.append(w)
    if not todo: return
    journal.event('load_model',wave=todo[0]['wave'],remaining=[w['wave'] for w in todo])
    policy=Resident(case,model_path(meta['model']),8,8,5,noise_seed=meta['noise_seed'])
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
            rows=execute(server,meta,top,wave,pipes,save_inputs if case=='F3_42' and stage!='formal' and w==0 else None,torch.cuda.synchronize,journal)
            entry=dict(rows=rows,sha256=canonical(rows),execution=info,end=now(),wave_s=time.monotonic()-t0,
                       peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            atomic(wave_path(case,stage,w),entry)
            journal.event('committed',wave=w,sha256=entry['sha256'])
            print(now(),case,stage,'committed',w,'steps',[r['steps'] for r in rows],flush=True)


def main(case,stage,attempt,parent_pid):
    assert case in CASES and stage in ('repeatA','repeatB','formal') and attempt.isdigit()
    folder=LOG/'eval'/case/stage/attempt
    gpu=int(os.environ['R08_GPU'])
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
