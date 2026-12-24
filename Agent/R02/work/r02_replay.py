"""One open-loop observation audit. Recreate recorded inputs first and close the simulator.
No predictions from this probe are ever sent to a simulator. There are no new episode scores.
"""
import hashlib,json,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from vla_eval.recording import NullEpisodeRecorder
from loopskip.wam.harness import WAMBenchmark
from loopskip.wam import eval_libero as ev
from loopskip.data.libero_datamodule import benchmark_module
from r02_infer import predict_mixed,load_policy
from bench_records import lines
R=Path(os.environ['R']); D=R/'raw'
def job(group,name):
    return next(e for e in lines(D/'bench'/group/'episodes.jsonl') if e['name']==name)
def replay(e,k):
    bench=WAMBenchmark(suite=e['suite'],task_id=e['task'],seed=42,prefix=8,max_steps=ev.MAX_STEPS[e['suite']],videos=0,video_root=str(D),fast_render=True)
    bench._recorder=NullEpisodeRecorder()
    steps=lines(Path(e['step_file']));plans=lines(Path(e['plan_file']))
    task,=bench.get_tasks()
    task['episode_idx']=e['init']
    raw=bench.reset(task)
    assert bench.initial_hash==e['initial_state_sha256']
    bench._last_result=SimpleNamespace(obs=raw)
    for i in range(k):
        # Only already executed commands recorded by the native queue.
        bench._last_result=bench.step({'actions':steps[i]['action']})
        assert ev.observation_state(bench._last_result.obs).tolist()==steps[i]['state']
    obs=bench.make_obs(bench._last_result.obs,task)
    v=obs['images'];rgb=ev.format_views((v['agentview'],v['wrist']))
    key=hashlib.sha256(v['agentview'].tobytes()+v['wrist'].tobytes()).hexdigest()
    inp=rgb,obs['states'].copy(),obs['task_description'],obs['contact_delta']
    bench.cleanup()
    p=plans[k//8]
    assert key==p['image'] and p['states']==inp[1].tolist() and p['contact_delta']==inp[-1]
    print('matched exact input',e['name'],k,p['image'])
    return inp,p
def main():
    benchmark_module()
    e=job('ext20t01','Joint_libero_spatial_t01_i20')
    partner=job('ext20t01','A_libero_object_t01_i20')
    alt=job('jointfull_ext20t01','JointFull_libero_spatial_t01_i20')
    x,a=replay(e,8);y,b=replay(partner,0)
    c=lines(Path(alt['plan_file']))[1]
    assert a['start']==b['start'] and a['call']==b['call']==17
    assert a['image']==c['image'] and a['states']==c['states'] and a['contact_delta']==c['contact_delta']
    assert lines(Path(e['step_file']))[7]['state']==lines(Path(alt['step_file']))[7]['state']
    p=load_policy()
    log={}
    for label in ['Joint','JointFull']:
        for batch in [1,2]:
            data,labels=([x],[label]) if batch==1 else ([y,x],['A',label])
            raw,t=predict_mixed(p,data,labels)[-1]
            cmd=ev.to_libero_actions(raw)
            err=np.max(np.abs(cmd-np.asarray((c if batch==1 else a)['commands'])))
            assert t['action_gears']==a['action_gears']==c['action_gears']
            assert t['video_depth']==a['video_depth']==c['video_depth']==30 and err<1e-5
            log[label+str(batch)]=dict(meta=t,cmd=cmd.tolist(),vs_recorded=float(err))
            print(label,batch,err,t['action_gears'],t['video_depth'])
    def diff(u,v,idx=None):
        a,b=[np.asarray(log[x]['cmd']) for x in (u,v)]
        return float(np.abs(a-b).max()) if idx is None else float(np.abs(a[idx]-b[idx]).max())
    summary=dict(boundary=8,original_eval=e['eval_id'],other_eval=alt['eval_id'],recorded_call=17,image=a['image'],
      by_batch=[diff(k+'1',k+'2') for k in ('Joint','JointFull')],first_cmd_by_batch=diff('Joint1','Joint2',0),
      by_gate=[diff('Joint'+s,'JointFull'+s) for s in ('1','2')],threads=torch.get_num_threads(),ts=time.time())
    print(summary)
    with (D/'boundary_replay.json').open('x') as f:json.dump(dict(summary=summary,log=log),f)
if __name__=='__main__':main()
