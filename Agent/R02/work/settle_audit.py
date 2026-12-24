"""R02 environment setup only. No policy, no post-settling steps or benchmark scores."""
import os,json,sys,time,hashlib
from pathlib import Path
import numpy as np
from loopskip.wam.harness import WAMBenchmark
from loopskip.wam import eval_libero as ev
from loopskip.data.libero_datamodule import benchmark_module
from libero.libero.envs import OffScreenRenderEnv
import torch
root=Path(os.environ['R'])
out=root/'raw/reset_checks';out.mkdir(exist_ok=True)
digest=lambda a:hashlib.sha256(np.asarray(a,dtype=np.float64).tobytes()).hexdigest()
rawstep=OffScreenRenderEnv.step
def observed(self,a):
    assert list(a)==ev.NOOP
    if not seq:seq.append(np.asarray(self.get_sim_state(),dtype=np.float64).copy())
    ret=rawstep(self,a)
    seq.append(np.asarray(self.get_sim_state(),dtype=np.float64).copy())
    return ret
OffScreenRenderEnv.step=observed
assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['LIBGL_ALWAYS_SOFTWARE']=='1'
def test(suite,task,init,mode):
    global seq
    official=json.loads((root.parents[1]/'results/libero/baselines/loopedwam_e_ka4_n2'/suite/f'task{task}.json').read_text())
    sha={e['episode']:e['initial_state_sha256'] for e in official['episodes']}
    e=WAMBenchmark(suite=suite,task_id=task,seed=42,prefix=8,max_steps=ev.MAX_STEPS[suite],videos=0,video_root=str(out),fast_render=True)
    actual,=e.get_tasks()
    for ix in {'cold':[init],'once':[0,init],'sequence':list(range(init+1)),'repeat':[init,init,init]}[mode]:
        seq=[]
        actual['episode_idx']=ix
        raw=e.reset(actual)
        assert len(seq)==31 and digest(seq[-1])==e.initial_hash
        state=ev.observation_state(raw); h=hashlib.sha256()
        for image in ev.camera_images(raw):h.update(image.tobytes())
        sample=dict(suite=suite,task=task,init=ix,mode=mode,first_sha=digest(seq[0]),source=digest(e.initial_states[ix]),
             final=e.initial_hash,reference=sha[ix],match=e.initial_hash==sha[ix],pixel=h.hexdigest(),state=state.tolist(),ts=time.time())
        key=out/f'{suite}_t{task}_i{ix}_{mode}_{time.time_ns()}.npz'
        with key.open('xb') as f:np.savez(f,trajectory=np.stack(seq),meta=json.dumps(sample))
        print(key.name,ix,sample['source'][:12],sample['first_sha'][:12],sample['final'][:12],sample['pixel'][:12],sample['match'])
    e.cleanup()
if __name__=='__main__':
    benchmark_module()
    for suite in sys.argv[1].split(','):
        for mode in sys.argv[4].split(','):test(suite,int(sys.argv[2]),int(sys.argv[3]),mode)
