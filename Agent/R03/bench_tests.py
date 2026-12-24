"""CPU fixtures by default. --gpu-reset enables the real model on two historical inputs.
No simulator or network. The harness callbacks receive observations in memory.
"""
import anyio,hashlib,json,sqlite3,tempfile,time,os,sys,argparse
import numpy as np
from types import SimpleNamespace
import r03_bench as bench
from pathlib import Path
from unittest.mock import patch
from vla_eval import __version__
from vla_eval.recording import RecordingStore
from vla_eval.orchestrator import Orchestrator
from bench_records import native,save,status,export,recover
from r03_bench import CutoffRunner,jobs_from,parse_deadline,stopping

def cutoff(root):
    fake=type('Store',(),dict(claim=lambda *args:1))()
    r=object.__new__(CutoffRunner)
    r._store=fake
    r.config={'output_dir':str(root)}
    async def bypass(self,cfg):return self._store.claim('x',1,None,2)
    with patch.object(Orchestrator,'_run_benchmark',bypass):
        r.deadline=time.time()+10
        assert anyio.run(r._run_benchmark,{})==1
        r.deadline=time.time()-1
        assert anyio.run(r._run_benchmark,{}) is None
        assert r._store.claim()==1

def main(root):
    cutoff(root)
    assert parse_deadline('2026-12-15T23:35:00Z')==1797377700.
    save(root/'jobs.json',[dict(policy=p,suite='libero_spatial',task=t,init=0) for t in (0,1) for p in ('J','D1')])
    jobs=jobs_from(root/'jobs.json')
    assert [j['policy'] for j in jobs]==['J','D1','J','D1']
    assert bench.queue_order(list(range(6)),4,'dynamic')==[0,4,1,2,5,3]
    assert bench.queue_order(jobs,2,'fifo')==jobs
    rand=dict(jobs[0],policy='Rand')
    assert np.array_equal(bench.random_stream(rand).random(20),bench.random_stream(rand).random(20))
    assert bench.random_stream(rand).random()!=bench.random_stream(dict(rand,init=1)).random()
    plan=dict(eval_id='unit',name='unit',jobs=jobs,queue=jobs,start=time.time(),harness=__version__,H=32,E=10,N=2,reset='sequence',
              max_steps={'libero_spatial':400,'libero_object':400},batch=2,shards=2,threads=6,wait_ms=1500)
    save(root/'plan.json',plan)
    (root/'traces').mkdir()
    assert status(root)['missing']==4
    db=root/'recording-unit.sqlite';entry='unit-R03Queue'
    s=RecordingStore(db)
    s.set_run_metadata('unit',{})
    s.upsert_eval_metadata(entry,'R03Queue',dict(benchmark='R03Queue',harness_version=__version__,mode='sync',config={}))
    s.seed_queue(entry,list(range(4)))
    for idx,st in enumerate(['fail','error']):
        job=jobs[idx]
        s.upsert_episode_result(sid='fixture',eid=f'e{idx}',eval_id=entry,task_name=job['name'],
            episode_id=0,status=st,metrics={'success':False,'initial_state_sha256':'a'*64},
            steps=400 if st=='fail' else 0,elapsed_sec=1.,context=dict(job,task_idx=idx,episode_idx=0),
            jsonl_path='fixture.jsonl',failure_reason='fixture' if st=='error' else None,failure_detail=None)
        if idx==1:s.finish(entry,idx)
    s.close()
    before=hashlib.sha256(db.read_bytes()).hexdigest()
    actual=status(root)
    assert (actual['valid'],actual['success'],actual['missing'],actual['errors'])==(1,0,3,1)
    # A native task failure with deliberately omitted step artifacts must be quarantined
    # from scored exports, while recovery must preserve this task failure.
    summary=export(root)
    assert summary['quarantined']==1 and summary['valid']==0 and summary['errors']==2
    assert hashlib.sha256(db.read_bytes()).hexdigest()==before
    assert recover(root)
    assert [r['done'] for r in native(root)[2]]==[1,0,0,0]
    assert status(root)['valid']==1 and status(root)['success']==0
    s=RecordingStore(db)
    assert s.claim(entry,0,None,2)==1
    assert s.claim(entry,1,None,2)==2
    s.close()
    s=RecordingStore(root/'fifo.sqlite')
    for mode,expected in [('fifo',[0,1,2,3]),('shard',[1,0,2,3])]:
        s.seed_queue(mode,list(range(4)))
        got=[]
        for k in [1,0,0,1]:
            item=bench.ordered_claim(s,mode,mode,k,None,2)
            s.finish(mode,item)
            got.append(item)
        assert got==expected
    s.close()
    print('PASS: deadline gate, UTC offset, missing DB, native error handling, partial snapshot, preserved failure, live claims')


def demo_inputs():
    # Use only the same historical development observations as R02 B1.
    from loopskip.wam.policy import DEFAULT_PROMPT
    from loopskip.wam.train import Windows
    sys.path.insert(0,str(Path(__file__).resolve().parent/'work/third_git/LoopedWAM/scripts'))
    from precompute_latents import decode_at
    data=Path('data/prepared/libero')
    w=Windows(data)
    timestamps=np.load(data/'windows.npz')['timestamps']
    feed=[]
    for i in [2001,12309]:
        videos=w.episodes()[w.episode_of[i]]['videos']
        frames=[decode_at(v['path'],[v['from_timestamp']+float(timestamps[i])])[0] for v in videos.values()]
        a,b=[(f*255).round().byte().permute(1,2,0).contiguous().numpy() for f in frames]
        feed.append(dict(images=dict(agentview=a,wrist=b),states=w.states[i].numpy(),
                         task_description=w.prompt(i).removeprefix(DEFAULT_PROMPT.format(task=''))))
    return feed

async def queue_check(policy,feed,out,cap):
    trace=out/'traces'
    trace.mkdir(parents=True,exist_ok=False)
    model=bench.MixedServer(policy,cap,250,out)
    class Session:
        def __init__(self,sid,eid,label,idx):
            self.session_id=sid
            self.episode_id=eid
            self.label=label
            self.idx=idx
            self.sent=[]
        async def send_action(self,result):
            self.sent.append(np.asarray(result['actions']).copy())
        async def start(self):
            job=dict(name=self.episode_id,policy=self.label,suite='libero_spatial',task=0,init=0)
            await model.on_episode_start(dict(task=job),self)
            assert model.sessions[self.session_id]['plans']==0
        async def tick(self):
            i=len(self.sent)
            self.step=i
            obs=dict(physical_step=i)
            if i%10==0:
                obs.update(feed[self.idx])
                obs['contact_delta']=float(i)/10000
            await model.on_observation(obs,self)
            assert len(self.sent)==i+1
        async def end(self):
            await model.on_episode_end({},self)
            assert self.session_id not in model._chunk_buffers and self.session_id not in model.sessions
    a=Session('sid_a','early','J',0)
    b=Session('sid_b','normal','D2',1)
    c=Session('sid_a','restart','J',0)
    async def together(first,second):
        async with anyio.create_task_group() as g:
            g.start_soon(first.tick)
            g.start_soon(second.tick)
    async with anyio.create_task_group() as tg:
        await model.on_serve_start(tg)
        await a.start()
        if cap==1:
            for _ in range(3):await a.tick()
            assert not model._chunk_buffers[a.session_id].empty
            await a.end()
            await c.start()
            for _ in range(13):await c.tick()
            assert np.array_equal(a.sent,c.sent[:3]),'B1 restart differs on identical inputs'
            await c.end()
            sessions=[a,c]
        else:
            await b.start()
            await together(a,b)
            for _ in range(2):
                await a.tick()
                await b.tick()
            assert not model._chunk_buffers[a.session_id].empty
            await a.end()
            for _ in range(7):await b.tick()
            await c.start()
            await together(b,c)
            for _ in range(9):
                await b.tick()
                await c.tick()
            await b.end()
            await c.end()
            sessions=[a,b,c]
        tg.cancel_scope.cancel()
    checks={}
    for session in sessions:
        eid=session.episode_id
        plans=[json.loads(x) for x in (trace/(eid+'.plans.jsonl')).read_text().splitlines()]
        starts=[x['physical_step'] for x in plans]
        assert starts==list(range(0,len(session.sent),10))
        assert all(len(x['commands'])==32 for x in plans)
        sent=np.concatenate([x['commands'][:10] for x in plans])[:len(session.sent)]
        assert np.array_equal(sent,session.sent)
        assert [x['contact_delta'] for x in plans]==[i/10000 for i in starts]
        checks[eid]=dict(sid=session.session_id,sent=len(session.sent),replans=starts,
                         calls=[v['call'] for v in plans],batches=[v['batch'] for v in plans],
                         noise=[v['noise_sha256'] for v in plans])
    if cap==2:
        assert checks['restart']['calls'][0]==checks['normal']['calls'][-1]
    assert not model.sessions and not model._chunk_buffers
    assert len(set(n for e in checks.values() for n in e['noise']))==1
    checks['early_restart_max']=float(np.abs(np.subtract(a.sent,c.sent[:3])).max())
    return checks

def synthetic(out):
    def predict(policy,inputs,labels,draws):
        result=[]
        for i,p in enumerate(labels):
            raw=np.arange(32*7,dtype=np.float32).reshape(32,7)*.0001
            raw[:,0]+=10*inputs[i][3]+(p=='D2')
            result.append((raw,dict(policy=p,noise_sha256='e'*64)))
        return result
    mock=SimpleNamespace(action_horizon=32,exec_prefix=10)
    sh=(256,256,3)
    feed=[dict(images=dict(agentview=np.zeros(sh,dtype=np.uint8),wrist=np.zeros(sh,dtype=np.uint8)),
               states=np.zeros(8),task_description='fixture')]*2
    with patch.dict(sys.modules,{'r03_infer':SimpleNamespace(predict_mixed=predict)}), \
         patch.object(bench,'peak',return_value={}):
        for cap in [1,2]:
            res=anyio.run(queue_check,mock,feed,out/f'b{cap}',cap)
            print('CPU reset OK',cap,res)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-reset',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.gpu_reset:
        if not args.out:parser.error('Specify new output directory with --out')
        bench.device_mapping()
        args.out.mkdir(exist_ok=False,parents=True)
        import torch
        torch.cuda.set_device(0)
        from r03_infer import load_policy
        feed=demo_inputs()
        model=load_policy(device='cuda:0')
        results={}
        for cap in [1,2]:
            results[str(cap)]=anyio.run(queue_check,model,feed,args.out/f'b{cap}',cap)
        save(args.out/'result.json',results)
        print(json.dumps(results))
    else:
        with tempfile.TemporaryDirectory(prefix='r03-bench-test-') as tmp:
            main(Path(tmp))
            synthetic(Path(tmp))

