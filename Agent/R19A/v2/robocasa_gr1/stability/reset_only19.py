"""Read native post-reset state. No policy, no actions, no change to placement."""
import os,sys,json,random,runpy,time
from pathlib import Path
import pose19
root=Path(os.environ['OUT'])
cell,n=map(int,sys.argv[1:])
task=pose19.index()[f'{cell:03}-000']['task']
runpy.run_path(str(root/'src/bridge.py'),run_name='reset_probe')
import gr1_sim
client=gr1_sim._client()
sim=client.sim
random.seed(0)
client.np.random.seed(0)
config=sim.SimulationConfig(env_name=task,n_episodes=n,n_envs=1,video=sim.VideoConfig(video_dir=None),
        multistep=sim.MultiStepConfig(n_action_steps=12,max_episode_steps=720))
harness=client.SeededSimulation(client.PolicyClient.__new__(client.PolicyClient),0)
t=time.perf_counter()
env=harness.setup_environment(config)
construction=time.perf_counter()-t
try:
    for i in range(n):
        begin=time.perf_counter()
        obs,_=env.reset(seed=0)
        reset=time.perf_counter()-begin
        raw=env.envs[0].unwrapped.env
        record=pose19.snapshot(raw,cell,i)
        if not (record['initial_id_match'] and record['rng_match'] and record['scene_seed_match']):
            raise ValueError('initial state changed')
        record.update(construction_s=construction if not i else 0.,reset_s=reset,
                      frame=gr1_sim._frame_evidence(env.envs[0].unwrapped,obs),scored=False)
        (root/'checks'/f'{i}.json').write_text(json.dumps(record,allow_nan=False))
finally:env.close()
