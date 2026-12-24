"""Temporary synthetic ledgers only. No model, simulator, sockets or experiment writes."""
from pathlib import Path
import json,tempfile,time
from vla_eval import __version__
from vla_eval.recording import RecordingStore
from bench_records import save,export
import pair_diagnostics as d

def test(tmp):
    root=tmp/'raw/bench/main-unit'
    (root/'traces').mkdir(parents=True)
    attempt=root/'attempt-1';attempt.mkdir()
    save(attempt/'exit.json',dict(end=time.time()))
    jobs=[dict(policy=p,suite='libero_spatial',task=0,init=20,name=p+'_unit') for p in d.POLICIES]
    fixture=dict(name=root.name,eval_id='unit',jobs=jobs,queue=jobs,start=time.time()-60,
          harness=__version__,max_steps={'libero_spatial':400},batch=2,shards=2,threads=6,wait_ms=1500,
          seed=42,settling=30,H=8,E=8,N=2,ema=True,fixed_noise=True,thresholds=[.08,.16,.12],
          precision='fixture',weights={},sources={})
    save(root/'plan.json',fixture)
    s=RecordingStore(root/'recording-unit.sqlite')
    bench='unit-R02Queue'
    s.set_run_metadata('unit',{})
    s.upsert_eval_metadata(bench,'R02Queue',dict(benchmark='R02Queue',harness_version=__version__,mode='sync',config={}))
    s.seed_queue(bench,list(range(4)))
    for i,job in enumerate(jobs):
        n=9 if i in (0,3) else 400
        eid='e'+str(i);success=n<400
        initial=d.official(job['suite'],job['task'])[job['init']]
        ac=[i*.03125,0.,0.,0.,0.,0.,1.]
        states=[0.]*8
        steps=[];plans=[];row_dict={}
        for j in range(n):
            now=10**10*i+j*100000
            done=j==n-1 and success
            row_dict[j]=dict(action=ac,state=states,done=done,success=done)
            steps.append(dict(i=j,start=now,recv=now+500,end=now+1000,initial=initial,wait_ms=.0005,goals=[done],grasp={'obj':j==1},objects={'obj':[i*.02,0.,0.]},**row_dict[j]))
            if j%8==0:
                gear=4 if i!=1 else 6
                plans.append(dict(physical_step=j,policy=job['policy'],name=job['name'],eid=eid,states=states,
                    start=now+10,end=now+200,queue_ms=.00001,server_ms=.00019,total_ms=.0001,router_ms=.0,
                    vae_ms=.0,video_prefill_ms=.0,action_denoise_ms=.0,total_action_blocks=36,
                    batch=1,inference_batch=1,video_depth=30,video_slots=list(range(30)),action_gears=[gear,gear],
                    contact_delta=0.,noise_sha256='x',image='mock',commands=[ac]*8,
                    denormalized=[ac[:-1]+[0.]]*8,routes=[dict(slots=[0,1,2])]*2))
        for label,data in [('steps',steps),('plans',plans)]:
            (root/'traces'/f'{eid}.{label}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
        s.upsert_step_rows('unit',eid,row_dict)
        m=dict(success=success,initial_state_sha256=initial,action_sha256=d.arrsha([ac]*n),instruction='unit',
            goal_specs=[['on','obj','plate']],objects_of_interest=['obj'],initial_objects={'obj':[0.,0.,0.]})
        s.upsert_episode_result(sid='unit',eid=eid,eval_id=bench,task_name=job['name'],episode_id=0,
            status='success' if success else 'fail',metrics=m,steps=n,elapsed_sec=1.,context=dict(job,task_idx=i,episode_idx=0),
            jsonl_path=f'episodes/{eid}.jsonl',failure_reason=None,failure_detail=None)
        s.finish(bench,i)
    s.close()
    report=export(root)
    assert report['valid']==4 and report['success']==2 and report['retries']==0,report
    recap,table=d.aggregate([root])
    assert recap['valid']==4 and recap['complete_triplets']==1 and not recap['errors'],recap['errors']
    assert len(table)==6 and len(recap['cases'])==1
    assert recap['comparisons']['A->G6']['all']['new_failure']==1
    assert recap['comparisons']['G6->Joint']['all']['both_fail']==1
    assert recap['comparisons']['Joint->JointFull']['all']['rescue']==1
    assert recap['comparisons']['A->JointFull']['all']['both_success']==1
    d.HERE=tmp;d.RAW=tmp/'raw'
    d.publish(recap,table)
    d.publish(recap,table)
    (tmp/'seal').touch()
    d.publish(recap,table)
    assert not (tmp/'paired_failures.csv').is_symlink()
    d.publish(recap,table)
    try:
        d.publish(recap,table[:-1])
        raise AssertionError('changed export should not replace sealed CSV')
    except FileExistsError:
        pass
    assert (tmp/'paired_failures.csv').read_text().count('\n')==7
    print('PASS: native export, 4 policies, 6 directions, diagnostic frames, unmatched, versioned publications')
    damaged=root/'traces/e0.plans.jsonl'
    damaged.write_text(damaged.read_text().replace('"physical_step": 0','"physical_step": 2'))
    recap,_=d.aggregate([root])
    assert recap['valid']==3 and len(recap['errors'])==1
    assert recap['comparisons']['A->G6']['all']['right_only']==['libero_spatial/0/20']
    print('PASS: bad replan metadata excluded, unmatched ID explicit')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='r02-pair-fixture-') as p:test(Path(p))
