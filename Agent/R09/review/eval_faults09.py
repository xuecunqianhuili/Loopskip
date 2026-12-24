"""CPU isolation tests. Fixture-only manager and children under runtime, never a CUDA client."""
from common import *
import eval09 as e, history09 as h, worker09 as w
import signal, time, sqlite3, tempfile, subprocess, multiprocessing as mp, contextlib
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np

THIS=Path(__file__).resolve()
assert not os.environ['CUDA_VISIBLE_DEVICES']

def fake_slot(pipe,i,manager):
    w.follow_parent(manager)
    pipe.send('ready')
    pipe.recv()


def test_slots(root):
    result={}
    for fault in ('killed','positive'):
        journal=w.Journal(root,0)
        journal.event('wave_start',wave=33)
        if fault=='positive':
            broken=SimpleNamespace(join=lambda t:None,exitcode=1)
            assert not w.classify_slot_error(EOFError(),[broken],journal)
            assert not w.classify_slot_error(AssertionError(),[broken],journal)
            result['reject_positive_child_code']=True
            continue
        with patch.object(w,'simulate',fake_slot):
            try:
                with w.clients(journal) as (pipes,procs):
                    assert all(q.recv()=='ready' for q in pipes)
                    procs[1].kill()
                    assert pipes[1].poll(10)
                    pipes[1].recv()
                    raise AssertionError('missing EOF')
            except SystemExit as exc:
                assert exc.code==75
                assert all(not proc.is_alive() for proc in procs)
                events=[json.loads(l) for l in journal.path.read_text().splitlines()]
                failure=next(x for x in events if x['phase']=='client_failure')
                assert failure['exit_codes'][1]==-9 and failure['wave']==33 and failure['pipe_error']
                result['killed_slot_eof']=exc.code
            else: raise AssertionError('failed to defer')
    return result


def stub(case,stage,attempt,journal):
    journal.event('wave_start',wave=0)
    time.sleep(30)
    raise AssertionError('worker orphan')


def controller(root):
    e.OUT=root
    e.LOG=root/'logs'
    start=subprocess.Popen
    def launch(cmd,**kw):
        assert cmd[1]=='src/worker09.py'
        return start([sys.executable,str(THIS),'worker',str(root),*cmd[2:]],**kw)
    with (root/'runtime/eval.lock').open('a+') as lock:
        e.claim(lock)
        gpu_env=dict(os.environ,R08_GPU='0',CUDA_VISIBLE_DEVICES='')
        signal.signal(signal.SIGTERM,e.controlled_exit)
        with patch.object(e,'admit',lambda *a:None),patch.object(e,'env_for',lambda _:gpu_env), \
             patch.object(e,'wave_path',lambda *a:root/'unused.json'),patch.object(subprocess,'Popen',launch):
            e.launch('B0_42','formal',[0],dict(protocol=dict(waves=[dict(gpu=0)])),lock.fileno())


def test_controller(root,kill):
    (root/'runtime').mkdir(parents=True)
    (root/'logs').mkdir()
    lockpath=root/'runtime/eval.lock'
    proc=subprocess.Popen([sys.executable,str(THIS),'controller',str(root)],start_new_session=True)
    with patch.object(e,'OUT',root), patch.object(e,'LOG',root/'logs'):
        try:
            for _ in range(120):
                items=list((root/'logs/eval').glob('*/*/*/gpu0_events.jsonl'))
                if items and 'wave_start' in items[0].read_text(): break
                assert proc.poll() is None
                time.sleep(.1)
            else: raise AssertionError('no start')
            with lockpath.open('a+') as other:
                try: e.claim(other)
                except SystemExit as exc: assert exc.code==75
                else: raise AssertionError('duplicate admission')
            if kill: proc.kill()
            else: proc.terminate()
            assert proc.wait(15)==(-9 if kill else 75)
            for _ in range(100):
                with lockpath.open('a+') as fresh:
                    try: e.claim(fresh)
                    except SystemExit as exc:
                        assert exc.code==75
                        time.sleep(.1)
                        continue
                    e.recover_orphans()
                    break
            else: raise AssertionError('orphan holds lock')
            evt=[json.loads(l) for l in items[0].read_text().splitlines()]
            assert evt[-1]['phase']=='interrupted' and '75' in evt[-1]['exception']
            job=read(items[0].parent/'execution.json')
            assert job['elapsed']>0 and job['planned']=={'0':[0]}
            if kill:
                assert job['status']=='ORPHANED' and job['orphan_elapsed_s']>0
            else:
                assert job['status']=='INTERRUPTED' and job['uncommitted']==[0]
            return dict(manager_code=proc.returncode,worker=evt[-1]['exception'],
                        last_wave=evt[-1]['wave'],recovered=job['status'],lock_wait=75,elapsed=job['elapsed'])
        finally:
            if proc.poll() is None: proc.kill();proc.wait()


def test_hist(root):
    audit,previous=h.historical()
    assert read(C/'r08_eval_audit.json')==audit
    by_key={h.key(x):x for x in previous}
    top,waves,repeat=e.build(list(range(8)))
    p=dict(topology=top,waves=waves,repeat=repeat)
    plan=dict(protocol=p,protocol_sha256=canonical(p),topology_sha256=canonical(top))
    spec=dict(case='B0_42',env_seed=42,noise_seed=42,model_sha256=BASE_SHA,
              protocol_sha256=plan['protocol_sha256'],topology_sha256=plan['topology_sha256'])
    save(root/'results/B0_42/spec.json',spec)
    gate=dict(status='PASS',spec=spec,differences=0,padding_gpus=list(range(8)),
              waves=[dict(wave=i,workers=[1,2],attempts=['a','b']) for i in repeat])
    path=root/'checks'
    rows=[]
    for item in waves:
        a=[dict(by_key[h.key(slot)],**spec) for slot in item['slots']]
        for i,r in enumerate(a):
            r.update(gpu=item['gpu'],worker=item['worker'],slot=i,wave=item['wave'],
                active_slots=[[j for j,x in enumerate(a) if x['requests']>k] for k in range(r['requests'])])
        rows.extend(a)
    # Read the true commands for the single probe record, perturb one command in memory only.
    r=rows[0]
    folder=R08/'recordings'/h.HIST/r['suite']/f"task{r['task_id']:02d}"
    (db,)=folder.glob('recording-*.sqlite')
    with contextlib.closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
        sid,eid=c.execute('SELECT sid,eid FROM episode_results WHERE episode_id=?',(r['episode'],)).fetchone()
        r['commands']=[json.loads(f[0])['action'] for f in c.execute(
            'SELECT fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id',(sid,eid))]
    def test(expected):
        save(path/'r08_eval_audit.json',audit)
        save(path/'repeat_B0_42.json',gate)
        with patch.object(h,'C',path),patch.object(h,'historical',lambda:(audit,previous)):
            try: got=h.compare(rows,plan)
            except AssertionError:
                assert expected=='REJECTED'
                got=read(path/'history_42.json')
            assert got['mode']==expected
            return got
    test('EXACT')
    r['commands'][3][0]+=0.125
    r['action_sha256']=w.raw_sha(r['commands'])
    v=test('NEW_BASELINE')
    assert v['changed_episodes']==1 and v['details'][0]['diagnosis']['first_command_step']==3
    for field in ('initial_state_sha256','first_frame_sha256'):
        h0=r[field]
        r[field]='0'*64
        test('REJECTED')
        r[field]=h0
    gate['differences']=1
    test('REJECTED')
    gate['differences']=0
    audit['r08_protocol']=plan['protocol_sha256']
    test('REJECTED')
    return dict(exact=True,trajectory_change_step=3,only_on_distinct_schedule=True,
                refused_state=True,refused_frame=True,refused_repeat_failure=True,refused_same_protocol=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]=='worker':
            w.LOG=Path(sys.argv[2])/'logs'
            w.run=stub
            w.main(*sys.argv[3:])
        elif sys.argv[1]=='controller':
            controller(Path(sys.argv[2]))
        else: raise ValueError(sys.argv)
    else:
        with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='eval_faults_') as d:
            root=Path(d)
            result=dict(slots=test_slots(root),sigterm=test_controller(root/'term',False),
                        sigkill=test_controller(root/'kill',True),history=test_hist(root/'history'),
                        status='PASS',real_episodes=0,fixture_only=True)
            print(result)
            save(C/'eval_faults.json',result)
