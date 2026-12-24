"""One resident policy, four private harness clients and a synchronous wave barrier."""
from proto14 import *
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
            self.reset_start_ns=time.perf_counter_ns()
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
                        fast_render=True,max_steps=MAX_STEPS[suite],videos=0,video_root=D/'recordings')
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
                reset_start_ns=bench.reset_start_ns,start_ns=bench.start_ns,end_ns=bench.stop_ns,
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
            assert expert is video and len(x)==self.batch and not self.actions[0]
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


        pm._build_expert_attention_io=record_video
        pm.prefill_video_cache_tensor=prefill
        am._build_expert_attention_io=record_action
    def begin(self):
        self.batch=self.prefills=0
        self.actions=[[]]
        self.video=[]
    def finish(self):
        p=self.policy
        assert self.batch==4 and self.prefills==1 and self.video==ORDER
        assert self.actions[0]==[j for i,j in p.calls]
        assert [i for i,j in p.calls]==sum(self.trace['steps_slots'],[])
        assert self.actions[0]==sum(self.trace['action_order'],[])
        return self.trace


def make_server(policy):
    from adapter.harness import WAMServer
    class Server(WAMServer):
        def _record(self,obs,trace,raw,telemetry):
            out=super()._record(obs,trace,raw,telemetry)
            trace[-1]['raw_plan_sha256']=raw_sha(raw)
            trace[-1]['proprio_sha256']=raw_sha(obs['states'])
            trace[-1]['input_sha256']=canonical([trace[-1]['rgb_sha256'],raw_sha(obs['states']),obs['task_description'],obs['physical_step'],obs['contact_delta']])
            return out
    server=Server(policy,batch_size=4,wait_ms=15)
    assert server.query_graphs is None and server.action_ensemble=='newest'
    server.observer=CallTrace(policy)
    return server


def execute(server,meta,top,wave,pipes,on_first=None,sync=None,journal=None):
    slots=wave['slots']
    rows=[dict(**meta,**top,**s,wave=wave['wave'],plans=[],batch_ms=[],call_trace=[],service_start_ns=[],service_end_ns=[]) for s in slots]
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
        t1=time.perf_counter_ns()
        ms=(t1-t0)*1.e-6
        record=server.observer.finish()
        for i,out in zip(live,outputs,strict=True):
            event=server.traces[server.sessions[i]][-1]
            assert event['active_slots']==live and event['slot']==i and event['inference_batch']==4
            assert (event['K'],event['H'],event['E'],event['N'])==(meta['K'],8,8,meta['N'])
            assert (event['video_depth'],event['action_blocks'])==(30,meta['action_blocks'])
            assert event['steps_slots']==meta['steps_slots'] and event['schedule']==meta['schedule']
            rows[i]['service_start_ns'].append(t0)
            rows[i]['service_end_ns'].append(t1)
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
        for field in ('input_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256','rgb_sha256','active_slots'):
            row[field]=[r[field] for r in trace]
        row['first_frame_sha256']=row['rgb_sha256'][0]
        row['requests']=len(trace)
        row['plan_sha256']=[raw_sha(p) for p in row['plans']]
    validate(rows,meta,wave,top)

    return rows


def run(case,stage,attempt,parent,fd):
    from multiprocessing.connection import Connection
    import fcntl
    signal.signal(signal.SIGTERM,controlled_exit)
    follow_parent(int(parent))
    g=int(os.environ['R08_GPU'])
    lock=open(D/f'runtime/gpu{g}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    control=Connection(int(fd))
    journal=Journal(LOGS/case/stage/attempt,g)
    physical=P['topology'][g]
    before=occupancy(g)
    journal.event('admission',placement=physical,before=before)
    if before.get('available_mib',0)<10600: raise SystemExit(75)
    import torch
    require(g)
    rendering()
    from paths14b import Resident,WEIGHT
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    meta=make(case)
    assert meta==read(RES/case/'spec.json')
    assert read(CHECK/'step0.json')['status']=='PASS'
    signed=PL/'frozen.json'
    assert digest(signed)==signed.with_suffix('.sha256').read_text().split()[0]
    assert read(signed)['signatures'][case]==meta['signature_sha256']
    if stage=='formal':
        gate=read(CHECK/f'repeat_{case}.json')
        assert gate['spec']==meta and gate['status']=='PASS' and gate['differences']==0
    else:
        assert stage in ('repeatA','repeatB','replay')
    cross=CHECK/f'gpu{g}.json'
    assert read(cross)['status']=='PASS' and read(cross)['device']==physical
    assert digest(WEIGHT)==meta['model_sha256']
    policy=Resident(case=case,route=meta['route'])
    from step0b import gate as verify_card
    certificate=verify_card(policy,g)
    assert policy.route==case and policy.spec['steps_slots']==meta['steps_slots']
    assert read(certificate)['status']=='PASS'
    server=make_server(policy)
    server.observer.trace=expected(meta)
    with clients(journal) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),attempt=attempt,stage=stage,physical=physical,
                  clients=[proc.pid for proc in procs],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  signature=meta,path_check_file=certificate.name,path_check_sha256=digest(certificate),cross_sha256=digest(cross),started=now(),before=before)
        control.send(-2)
        while True:
            w=control.recv()
            if w==-1:break
            assert w in (range(500) if stage=='formal' else REPEATS)
            path=target(case,stage,w)
            assert not path.exists()
            b=P['waves'][w]
            top=P['topology'][b['worker']]
            journal.event('wave_start',wave=w,logical=top,physical=physical)
            start=time.time_ns()
            first=[]
            capture=case=='F60' and stage=='formal' and any(s['episode'] in (0,17,34) for s in b['slots'])
            rows=execute(server,meta,top,b,pipes,first.extend if capture else None,torch.cuda.synchronize,journal)
            for row in rows:row['physical']=physical
            import protocolf
            protocolf.EXPECTED_TRACE=expected(meta)
            timing(rows)
            finish=time.time_ns()
            x=dict(rows=rows,sha256=canonical(rows),execution=dict(info,topology=top),end=now(),
              start_unix_ns=start,end_unix_ns=finish,wave_s=(finish-start)*1.e-9,
              peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
              memory_free_MiB=torch.cuda.mem_get_info()[0]//2**20)
            if capture:
                from workerf import benchmark_input
                v=benchmark_input(first)
                npz=CHECK/f'first/wave_{w:03d}.npz'
                if npz.exists():
                    with np.load(npz,allow_pickle=False) as saved:
                        assert all(np.array_equal(saved[k],a) for k,a in v.items())
                else:
                    buf=io.BytesIO()
                    np.savez(buf,**v)
                    atomic(npz,buf.getvalue(),raw=True)
            atomic(path,x)
            journal.event('committed',wave=w,sha256=x['sha256'],free=x['memory_free_MiB'])
            control.send(w)
    control.close()
if __name__=='__main__':run(*sys.argv[1:])
