import os,sys,json,hashlib,time,uuid
from pathlib import Path
from devices import R,matrix,cuda_pci,physical,c
t0=time.time()
def stamp(*args):print(round(time.time()-t0,2),*args,flush=True)
i=int(os.environ['R03_GPU'])
stamp('start',i)
stats=matrix()
stamp('matrix',stats)
import torch,numpy as np
from devices import import_rendering
import_rendering()
from loopskip.wam.harness import WAMBenchmark
from loopskip.wam.eval_libero import camera_images,format_views,observation_state,to_libero_actions
from loopskip.wam.policy import WAMSkipPolicy
from loopskip.wam.batched import predict_many
F=Path(os.environ['FIVE'])
policy=WAMSkipPolicy(str(F/'checkpoints/ema_4340.pt'),'data/prepared/libero/dataset_stats.json','checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth','checkpoints/Wan2.1-T2V-1.3B',router_path=str(F/'outputs/router/joint.pt'),device='cuda:0',mode='router',video_mode='auto',steps=2,epsilon=(.08,.16),video_threshold=.12,seed=42,fixed_noise=True,text_cache='data/prepared/libero/text')
stamp('model',policy.payload.get('identity'),policy.action_horizon,policy.exec_prefix)
assert (policy.action_horizon,policy.exec_prefix)==(32,10)
b=WAMBenchmark(suite='libero_spatial',task_id=0,seed=42,prefix=10,max_steps=400,videos=0,video_root=str(R/'raw'),fast_render=True)
task,=b.get_tasks();task['episode_idx']=0
stamp('reset begins')
obs=b.reset(task)
from OpenGL import GL
import ctypes
lib=c.CDLL('libEGL.so.1');lib.eglGetProcAddress.restype=c.c_void_p
fn=c.CFUNCTYPE(None,c.c_int,c.c_void_p)(lib.eglGetProcAddress(b'glGetUnsignedBytevEXT'))
arr=(c.c_ubyte*16)();fn(0x9597,arr)
uid=str(uuid.UUID(bytes=bytes(arr)));stats.update(gl_uuid=uid,gl=GL.glGetString(GL.GL_RENDERER).decode(),egl=int(os.environ['MUJOCO_EGL_DEVICE_ID']),cuda_uuid=str(torch.cuda.get_device_properties(0).uuid))
stamp('render',stats)
assert 'GPU-'+uid==os.environ['CUDA_VISIBLE_DEVICES'] and 'A800' in stats['gl'] and uid==stats['cuda_uuid'],stats
views=camera_images(obs)
assert all(im.shape==(256,256,3) and im.std()>1 for im in views)
stats.update(cameras=[hashlib.sha256(im.tobytes()).hexdigest() for im in views],stable=b.initial_hash)
x=(format_views(views),observation_state(obs),task['name'],0.)
stamp('forward starts')
pred=predict_many(policy,[x,x],False)
torch.cuda.synchronize(0)
cmd=to_libero_actions(pred[0][0])
assert cmd.shape==(32,7) and np.isfinite(cmd).all() and len(pred)==2
stats.update(inference=pred[0][1],peak=torch.cuda.max_memory_allocated(0),duration=time.time()-t0)
stamp('PASS',stats)
b.cleanup()
(R/'raw'/f'smoke_{i}.json').write_text(json.dumps(stats,indent=2))
