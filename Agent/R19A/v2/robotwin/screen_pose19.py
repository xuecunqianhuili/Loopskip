"""Run two expert-only native ordinals. The policy branch is unreachable."""
import ctypes
import pose19
import os
from pathlib import Path
import signal
import sys
from runtime19 import p, protect, _module


def main():
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid()==1:
        raise RuntimeError('missing expert supervisor')
    root=Path(os.environ['OUT']).resolve()
    p.check(root.is_relative_to(p.HERE/'tmp') and root==Path.cwd() and Path(os.environ['TWIN_ROOT'])==root/'RoboTwin',
            'expert isolation')
    protect(root,(p.OUT/'screen',p.OUT/'attempts',p.OUT/'root_poses'))
    cell=int(sys.argv[1])
    p.check(1<=cell<100 and not (p.OUT/'READY.json').exists(), 'invalid Dev200 target')
    proto, rows = p.layout()
    task, mode = proto['native']['cells'][cell]
    sys.path.insert(0,str(p.A/'src'))
    native=_module('_r19a_v2_expert_native',p.B/'eval_lease/native_twin.py')
    from worker import describe
    from twin_render import bind
    src=p.reference(p.B/'eval_lease/native_twin.py')
    real_loop=native._loop
    real_candidate=native._candidate
    attempts=[]
    prev=None
    accepted=0
    poses={}
    def candidate(script,env,args,seed,ordinal,draw):
        p.check(seed==p.FIRST+len(attempts) and ordinal==accepted and 0<=ordinal<2, 'candidate order drift')
        text=real_candidate(script,env,args,seed,ordinal,draw)
        if text is not None:poses[ordinal]=pose19.roots(env)
        entry=dict(task=task,mode=mode,cell=cell,trial=ordinal,seed=seed,accepted=text is not None,
                   draw=draw if text is not None else None,instruction=text)
        f=p.OUT/'attempts'/f'{cell:03d}'/f'{seed}.json'
        p.put(f,dict(data=entry,sha256=p.digest(entry)))
        attempts.append(p.digest(entry))
        return text
    native._candidate=candidate
    def inspect(i,text,info,obs):
        nonlocal prev,accepted
        p.check(i==accepted<2,'wrong accepted ordinal')
        scene=dict(info,instruction=text,initial_obs=describe('twin',obs),fields=describe('twin',obs,True))
        p.validate_scene(rows[cell*2+i],scene,prev)
        key=p.key(cell,i)
        detail=dict(**pose19.address(p,key,scene),roots=poses[i])
        p.put(pose19.path(p,key),dict(data=detail,sha256=p.digest(detail)))
        if prev:pose19.distinct(p,p.key(cell,0),key,prev,scene)
        file=p.OUT/'screen'/(p.key(cell,i)+'.json')
        if file.exists():
            old=p.signed(file)
            p.check(old['scene']==scene and old['attempts']==attempts and old['native']==src,
                    'changed signed expert prefix '+str(file))
        else:
            item=dict(key=p.key(cell,i),scene=scene,attempts=attempts.copy(),native=src,
                      gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),
                      screen=p.reference(p.HERE/'screen_pose19.py'),log=os.environ['R19A_EXPERT_LOG'],
                      origin='native_expert',scored=False)
            p.put(file,dict(data=item,sha256=p.digest(item)))
        print('SIGNED',p.key(cell,i),p.digest(scene),flush=True)
        prev=scene
        accepted+=1
    def trace(script,env,args,limit,count,start,plan,commit,audit,verify_prefix=None):
        p.check(count==start==2,'expert only')
        return real_loop(script,env,args,limit,count,start,plan,commit,audit,inspect)
    native._loop=trace
    def forbidden(*_):
        raise RuntimeError('expert path reached policy or score branch')
    native.run(task,2,forbidden,forbidden,start=2,condition=mode)
    p.check(accepted==2,'incomplete expert pair')


if __name__=='__main__':
    main()
