"""Isolated CPU fixtures for the fixed-mapping launcher. Never spawn or access a GPU."""
import os,sys,json,tempfile,contextlib,io,subprocess,time
from types import SimpleNamespace
from pathlib import Path

assert not os.environ.get('CUDA_VISIBLE_DEVICES')
sys.dont_write_bytecode=True
import common,protocol09 as p9,protocolf as pf,evalf as ef,rollingf as roll
from common import read, save, digest, canonical
ROOT=common.OUT
TARGET=ROOT/'checks'/'rolling_test.json'
SOURCES=[Path(roll.__file__),Path(ef.__file__),Path(p9.__file__),Path(pf.__file__),
         ROOT/'src/workerf.py',ROOT/'plans/evalf.json',ROOT/'plans/waves.json',Path(__file__).resolve()]
sources=lambda:{str(k.relative_to(ROOT)):digest(k) for k in SOURCES}
before=sources()
case='F3_42' # Synthetic historical fallback takes the same formal scheduling branch.
meta=dict(case=case,model='F3',env_seed=42,noise_seed=42,synthetic_only=True)
plan=read(ROOT/'plans/waves.json')
waves,topology=plan['protocol']['waves'],plan['protocol']['topology']
ev=read(ROOT/'plans/evalf.json')
assert len(waves)==500 and [v['gpu'] for v in topology]==list(range(8))
assert canonical(plan['protocol'])==ev['protocol_sha256']
assert ev['adapter_sha256']==canonical(ev['code'])
assert all(digest(ROOT/k)==h for k,h in ev['code'].items())

def no_external(event,args):
    if event in ('subprocess.Popen','os.posix_spawn','os.kill','os.killpg','os.system','os.fork','os.exec',
                 'socket.connect','socket.bind','os.spawn'):
        raise RuntimeError('External effect forbidden during synthetic test')
sys.addaudithook(no_external)

class Clock:
    def __init__(self):
        self.origin_ns=time.time_ns()
        self.t=0
    def time_ns(self):return self.origin_ns+int(self.t*1.e9)
    def monotonic(self):return self.t
    def sleep(self,s):self.t+=s
clock=Clock()

def synth(w):
    wave=waves[w];top=topology[wave['worker']]
    out=[]
    for s in wave['slots']:
        i=s['slot']
        count=2 if i==3 else 1
        commands=[[0.]*7 for _ in range(8)]
        requests=[commands]*count
        a=[10**10*j+1000 for j in range(count)];b=[x+10**9 for x in a]
        state=[float(w),float(i),float(s['episode'])]
        state_sha=p9.raw_sha(state,'<f8')
        steps=[1,3,8,9][i]
        row=dict(**meta,**top,**s,wave=w,requests=count,steps=steps,commands=(commands*count)[:steps],
          plans=requests,success=True,terminal='success',active_slots=[[0,1,2,3],[3]][:count],
          initial_state=state,initial_state_sha256=state_sha,first_frame_sha256=state_sha,
          plan_sha256=[p9.raw_sha(v) for v in requests],raw_plan_sha256=[p9.raw_sha(v) for v in requests],
          rgb_sha256=[state_sha]*count,request_start_ns=a,request_end_ns=b,start_ns=1,end_ns=b[-1]+1,
          request_ms=[1000.]*count,batch_ms=[920.]*count,wall_s=99.,episode_s=b[-1]*1.e-9,
          planning_s=count,call_trace=[pf.EXPECTED_TRACE]*count)
        row['action_sha256']=p9.raw_sha(row['commands'])
        out.append(row)
    return out

def commit(stage,w,attempt,pid):
    path=ef.wave_path(case,stage,w)
    assert path.is_relative_to(tmp) and not path.exists()
    rows=synth(w)
    top=topology[waves[w]['worker']]
    x=dict(signature=meta,topology=top,worker_pid=pid,clients=[10*pid+j for j in range(4)],attempt=attempt)
    ef.atomic(path,dict(rows=rows,execution=x,sha256=canonical(rows),peak_GiB=1.,synthetic_only=True))

def simulate_repeats(lock):
    for stage in ('repeatA','repeatB'):
        for idx,w in enumerate(plan['protocol']['repeat']):
            attempt=str(1+idx+100*(stage=='repeatB'))
            pid=1000+int(attempt)
            path=roll.LOG/'eval'/case/stage/attempt/'execution.json'
            save(path,dict(manager=pid+500,attempt=attempt,planned={str(waves[w]['gpu']):[w]},
                           adapter_sha256=ev['adapter_sha256'],elapsed=5.))
            commit(stage,w,attempt,pid)
    ef.restart_check(case,plan,meta,lock.fileno())
    assert read(roll.C/f'restart_{case}.json')['status']=='PASS'

def ready():
    if trial=='staggered':
        return [0,1]+([2,3] if clock.t>=60 else [])+([4,5] if clock.t>=120 else [])
    if trial in ('bad','infra'):return [6]
    if trial=='blocked':return []
    return list(range(8))

def resources():
    return dict(eligible=ready(),exclusive=[],devices=[dict(i=i,free_MiB=12288 if i in ready() else 12287) for i in range(8)])

launched=[];committed=set()
class SyntheticProcess:
    def __init__(self,cmd,*,stdout,stderr,env,start_new_session,pass_fds):
        assert stdout is stderr and start_new_session and pass_fds==(lk.fileno(),)
        self.g=env['synthetic_gpu']
        assert self.g in ready() and not env['CUDA_VISIBLE_DEVICES']
        self.attempt=cmd[4]
        assert cmd==[sys.executable,'src/workerf.py',case,'formal',self.attempt,str(os.getpid())]
        self.pid=100000+len(launched)
        assert all(a['attempt']!=self.attempt or a['g']!=self.g for a in launched)
        self.ids=[w['wave'] for w in waves if w['gpu']==self.g and w['wave'] not in committed]
        assert self.ids
        self.start=clock.t
        self.result={'infra':75,'bad':1}.get(trial,0)
        self.end=self.start+(20 if self.result else [145,95,75,100,75,100,160,190][self.g])
        self.returncode=None
        launched.append(dict(attempt=self.attempt,g=self.g,begin=self.start,end=self.end,
                             waves=self.ids,pid=self.pid,rc=self.result))
    def poll(self):
        if self.returncode is not None or clock.t<self.end:return self.returncode
        partial=0 if self.result==1 else 5 if self.result==75 else len(self.ids)
        for w in self.ids[:partial]:
            assert w not in committed
            commit('formal',w,self.attempt,self.pid)
            committed.add(w)
        self.returncode=self.result
        return self.returncode
    def wait(self,timeout=None):
        assert self.returncode is not None
        return self.returncode

def check_saved():
    return {w:(digest(f),f.stat().st_ino,f.stat().st_mtime_ns) for w in committed
            for f in (ef.wave_path(case,'formal',w),)}

def launch(trial_name,rc=0):
    global trial
    trial=trial_name
    kept=check_saved()
    slots=len(launched)
    try:
        roll.start(case,ef,lk,plan)
    except SystemExit as er:
        assert rc==75 and er.code==75
    except RuntimeError as er:
        assert rc==1 and 'Genuine evaluation fault' in str(er)
    else:assert rc==0
    assert all(check_saved_path(w)==v for w,v in kept.items())
    if len(launched)>slots:
        receipt=ef.attempts(case,'formal')[-1]
        data=read(receipt)
        assert data['status']==('INTERRUPTED' if rc else 'COMPLETE')
        assert data['preserved']=={str(w):v[0] for w,v in kept.items()}
        assert set(data['uncommitted'])==set(range(500))-committed
        assert all(data['planned'][str(x['g'])]==x['waves'] for x in launched[slots:])
        if rc:assert data['infrastructure_failure']==(rc==75)
        # The publication code measures wall time from the receipt's durable last update.
        os.utime(receipt,ns=(clock.time_ns(),clock.time_ns()))
        return data

def check_saved_path(w):
    f=ef.wave_path(case,'formal',w)
    return digest(f),f.stat().st_ino,f.stat().st_mtime_ns

def reject_tamper(path,key,broken):
    original=path.read_bytes()
    st=path.stat()
    record=read(path);record[key]=broken
    save(path,record)
    n=len(launched)
    try:
        roll.start(case,ef,lk,plan)
    except AssertionError:pass
    else:raise AssertionError('Tampering not detected for '+key)
    assert n==len(launched)
    path.write_bytes(original)
    os.utime(path,ns=(st.st_atime_ns,st.st_mtime_ns))

def union(intervals):
    result=0;last=0
    for begin,end in sorted(intervals):
        result+=max(0,end-max(begin,last))
        last=max(last,end)
    return result

def sandbox():
    global trial,lk
    assert tmp.is_relative_to(ROOT/'runtime') and tmp.stat().st_mode&0o077==0
    for name in ('runtime','logs','plans','results','checks','recordings'):
        (tmp/name).mkdir()
    for mod in (ef,pf,p9,roll):
        for key,sub in [('OUT',''),('RUN','runtime'),('LOG','logs'),('RESULTS','results'),
                        ('C','checks'),('REC','recordings'),('EVAL_PLAN','plans/evalf.json')]:
            setattr(mod,key,tmp/sub)
    for mod in (ef,roll):
        mod.time=clock
        mod.subprocess=SimpleNamespace(Popen=SyntheticProcess,TimeoutExpired=subprocess.TimeoutExpired)
        mod.resources=resources
    ef.env_for=lambda x:dict(synthetic_gpu=x[0],CUDA_VISIBLE_DEVICES='')
    ef.spec=lambda c,p:meta
    save(ef.EVAL_PLAN,ev)
    save(tmp/'plans/design.json',read(ROOT/'plans/design.json'))
    save(ef.C/'eval_prepared.json',dict(plan_sha256=digest(ef.EVAL_PLAN)))
    save(ef.RESULTS/case/'spec.json',meta)
    save(ef.LOG/'stagef.json',dict(stage='WAIT_HISTORY'))
    with (roll.RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk)
        with (roll.RUN/'eval.lock').open('a+') as other:
            try:ef.claim(other)
            except SystemExit as ex:assert ex.code==75
            else:raise AssertionError('Duplicate scheduler did not defer')
        assert roll.waiting() is None
        simulate_repeats(lk)
        save(ef.C/f'reuse_{case}.json',dict(reused=True))
        assert roll.waiting() is None
        save(ef.C/f'reuse_{case}.json',dict(reused=False))
        assert roll.waiting()==case
        trial='blocked'
        assert not roll.eligible(plan,case)
        launch('blocked')
        assert not launched and not ef.attempts(case,'formal')
        trial='staggered'
        assert roll.eligible(plan,case)==[0,1]
        reject_tamper(ef.C/f'restart_{case}.json','status','FAIL')
        first=launch('staggered')
        assert [a['gpus'] for a in first['admissions']]==[[0,1],[2,3],[4,5]]
        assert [a['sec'] for a in first['admissions']]==[0,60,120]
        assert len(committed)==sum(w['gpu']<6 for w in waves)
        entry=ef.attempts(case,'formal')[0]
        trial='complete'
        assert roll.eligible(plan,case)==[6,7]
        reject_tamper(ef.wave_path(case,'formal',0),'sha256','bad')
        reject_tamper(entry,'adapter_sha256','bad')
        clock.sleep(35)
        launch('bad',1)
        clock.sleep(15)
        infra=launch('infra',75)
        assert len(committed)==first['waves']+5
        clock.sleep(100)
        final=launch('complete')
        assert [int(g) for g in final['planned']]==[6,7]
        assert final['planned']['6']==infra['planned']['6'][5:]
        assert len(committed)==500
        assert not roll.eligible(plan,case)
        n=len(launched)
        launch('complete')
        assert n==len(launched)
        net=union((x['begin'],x['end']) for x in launched)
        summed=sum(x['end']-x['begin'] for x in launched)
        assert summed>net==ef.span(case,'formal')
        assert clock.t==net+150
        for rec in ef.attempts(case,'formal'):
            data=read(rec)
            for x in launched:
                if x['attempt']!=data['attempt']:continue
                proc=data['processes'][str(x['g'])]
                assert proc['pid']==x['pid']
                assert proc['cmd']==[sys.executable,'src/workerf.py',case,'formal',data['attempt'],str(data['manager'])]
                if 'start_s' in proc:
                    assert proc['end_s']-proc['start_s']==x['end']-x['begin']
        ef.publish(case,meta,plan,None)
        assert roll.waiting() is None
        run=read(ef.RESULTS/case/'run.json')
        assert run['wall_s']==run['net_execution_s']==net
        assert abs(run['full_elapsed_s']-clock.t)<1e-6 and abs(run['interruption_s']-150)<1e-6
        assert run['episodes']==2000 and run['waves']==500
        assert run['episodes_sha256']==digest(ef.RESULTS/case/'episodes.jsonl')
        assert all(read(tmp/x)['adapter_sha256']==ev['adapter_sha256'] for x in run['attempts'])
        return dict(lock_contention_deferred=True,history_fallback_only=True,no_admission_no_launch=True,
            admissions=first['admissions'],preserved_after_first=len(first['uncommitted']) and first['waves'],
            prior_incomplete_worker_waves=5,corruption_rejected=['restart','wave_sha256','adapter_sha256'],
            noninfra_failure_classified=True,infrastructure_exit_75=True,relaunch_no_duplicates=True,
            formal_fallback_all_ready=True,synthetic_wave_count=len(committed),synthetic_rows=run['episodes'],
            worker_seconds=summed,interval_union_s=net,manager_net_execution_s=run['net_execution_s'],
            full_elapsed_s=run['full_elapsed_s'],gap_s=run['interruption_s'],start_stop_sampled_on_poll_boundary=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'runtime',prefix='rolling_cpu_fixture_') as folder:
        tmp=Path(folder)
        with contextlib.redirect_stdout(io.StringIO()):outcome=sandbox()
    assert not tmp.exists() and before==sources()
    if 'torch' in sys.modules:assert not sys.modules['torch'].cuda.is_initialized()
    result=dict(status='PASS',synthetic_only=True,scoreable_trials=0,spawned_processes=0,
        cuda_initialized=False,private_workspace_removed=True,sources=before,source_sha256=before['src/rollingf.py'],
        tested='rollingf.waiting/eligible/start with isolated fake workers and clock, native committed/restart/launch/publish',
        skipped='live controller, real processes, actual GPU and real environment selfchecks',**outcome)
    save(TARGET,result)
    print(json.dumps(result,ensure_ascii=False))
