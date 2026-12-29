"""RoboTwin 2.0 B1 rollout. All policy operations run outside the simulator process."""
import hashlib, json, os, random, traceback
from pathlib import Path

import numpy as np
import yaml
from ledger import digest

def np_digest():
    name,mt,pos,gauss,cache=np.random.get_state()
    return digest([name,mt.tolist(),pos,gauss,cache])


ROOT=Path(os.environ.get("TWIN_ROOT",Path(__file__).resolve().parents[1]/'vendor/twin/RoboTwin'))
CAMERAS=('head_camera','left_camera','right_camera')
NATIVE_TRIALS=100
SEED=42
START_SEED=100000*(SEED+1)


def _configuration(task, condition, native):
    if condition not in ('clean','randomized'):
        raise ValueError(condition)
    root=ROOT/'task_config'
    def cfg(name):
        return yaml.load((root/(name+'.yml')).read_text(), Loader=yaml.FullLoader)
    limits=cfg('_eval_step_limit')
    if task not in limits or len(limits)!=50:
        raise ValueError(task)
    setting='demo_'+condition
    args=cfg(setting)
    if args['embodiment'] != ['aloha-agilex'] or args['data_type']['pointcloud']:
        raise ValueError('unexpected simulator configuration')
    file=cfg('_embodiment_config')[args['embodiment'][0]]['file_path']
    camera=cfg('_camera_config')[args['camera']['head_camera_type']]
    args.update(task_name=task,task_config=setting,ckpt_setting='LoopedWAM-E',
                policy_name='loopedwam_policy',eval_mode=True,
                head_camera_h=camera['h'],head_camera_w=camera['w'],dual_arm_embodied=True,
                left_robot_file=file,right_robot_file=file,
                left_embodiment_config=native.get_embodiment_config(file),
                right_embodiment_config=native.get_embodiment_config(file))
    # Only omit video serialization. eval_video_path is None unless save_dir is set.
    args['eval_video_log']=False
    return args,limits[task]


def _fingerprint(env):
    objects=[]
    for actor in env.scene.get_all_actors():
        p=actor.get_pose()
        objects.append([actor.get_name(),p.p.tobytes().hex(),p.q.tobytes().hex()])
    joints=[]
    for art in env.scene.get_all_articulations():
        joints.append([art.get_qpos().tobytes().hex(), art.get_qvel().tobytes().hex()])
    return hashlib.sha256(json.dumps([sorted(objects),sorted(joints)],separators=(',',':')).encode()).hexdigest()


def _observe(env):
    obs=env.get_obs()
    rgb={name:{'rgb':obs['observation'][name]['rgb']} for name in CAMERAS}
    state=obs['joint_action']['vector']
    if state.shape!=(14,):
        raise ValueError(f'unexpected joint_action.vector {state.shape}')
    return {'observation':rgb,'joint_action':{'vector':state}}


def _candidate(native, env, args, seed, i, draw):
    # script/eval_policy.py: same task object is required because play_once sets
    # attributes used later by check_success for several tasks.
    frequency=args['render_freq']
    phase='expert'
    try:
        args['render_freq']=0
        env.setup_demo(now_ep_num=i,seed=seed,is_test=True,**args)
        episode_info=env.play_once()
        if _failures:
            raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])
        env.close_env()
        if not (env.plan_success and env.check_success()):
            print('reject',seed,'expert unsolved',flush=True)
            return None
        args['render_freq']=frequency
        phase='rollout setup'
        env.setup_demo(now_ep_num=i,seed=seed,is_test=True,**args)
    except native.UnStableError as exc:
        if _failures:raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])
        env.close_env()
        print('reject',seed,phase,repr(exc),flush=True)
        return None
    except Exception as exc:
        # Missing files/dependencies or a failing GPU cannot invalidate a scene.
        env.close_env()
        if _failures:raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])
        if isinstance(exc,(OSError,ImportError,MemoryError,AttributeError,NameError)) or any(
                x in str(exc).lower() for x in ('cuda','vulkan','out of memory','curobo','failed to load','cannot open','render device')):
            raise
        print('reject',seed,phase,traceback.format_exc(),flush=True)
        return None
    finally:
        args['render_freq']=frequency
    # The pinned generator resolves "random" in its module namespace. Only it
    # receives the private stream. The scene, NumPy and cuRobo RNG are untouched.
    f=native.generate_episode_descriptions
    rng=f.__globals__['random']
    draw.update(before=digest(rng.getstate()), params=digest([(str(k),str(v)) for k,v in episode_info['info'].items()]))
    descriptions=f(args['task_name'],[episode_info['info']],NATIVE_TRIALS)
    draw.update(after=digest(rng.getstate()),pool=digest(descriptions[0]['unseen']),np_before=np_digest())

    instruction=np.random.choice(descriptions[0]['unseen'])
    draw.update(np_after=np_digest())
    env.set_instruction(instruction=instruction)
    return str(env.get_instruction())


def _loop(native, env, args, limit, count, start, plan, commit, audit, verify_prefix=None):
    env.test_num=env.suc=0
    random.seed(SEED)
    # The simulator is a fresh, single-task process. One stream per native
    # sequence; never reset it between accepted or rejected candidates.
    scope=native.generate_episode_descriptions.__globals__
    if scope.get('random') is not random:raise RuntimeError('unexpected native generator')
    scope['random']=random.Random(SEED)
    prev=None
    rejected=[]
    i=0
    seed=START_SEED
    while i<count:
        draw={}
        text=_candidate(native,env,args,seed,i,draw)
        if text is None:
            rejected.append(seed)
            seed+=1
            continue
        try:
            if env.step_lim!=limit or env.take_action_cnt!=0:
                raise ValueError('unexpected simulator horizon or initial control count')
            info=dict(scene_seed=seed,initial_id=_fingerprint(env),step_limit=int(limit),instruction_type='unseen')
            proof=dict(task=args["task_name"],condition=args["task_config"],trial=i,previous=prev,
                       scene_seed=seed,rejected=rejected,initial_id=info['initial_id'],instruction=text,draw=draw)
            prev=digest(proof)
            info['replay']=dict(proof,chain=prev)
            rejected=[]
            print('accepted',i,seed,text,info['initial_id'],prev,flush=True)
            # On resume, re-run the native oracle and instruction draws for the
            # committed prefix, but never query the policy or issue actions there.
            if i<start:
                if verify_prefix is None:
                    raise RuntimeError("resume requires a signed prefix")
                verify_prefix(i,text,info,_observe(env))
            if i>=start:
                while env.take_action_cnt<limit and not env.eval_success:
                    obs=_observe(env)
                    chunk=np.asarray(plan(i,obs,text,dict(info)))
                    if chunk.shape!=(24,14) or not np.isfinite(chunk).all():
                        raise ValueError('expected finite qpos commands [24,14]')
                    for command in chunk:
                        before=env.take_action_cnt
                        exact=command.copy()
                        env.take_action(command,action_type='qpos')
                        if env.take_action_cnt!=before+1:
                            raise RuntimeError('qpos dispatch did not advance the native counter')
                        if audit is not None:
                            audit(i,exact)
                        if env.eval_success or env.take_action_cnt>=limit:
                            break
                success=bool(env.eval_success)
                steps=int(env.take_action_cnt)
                env.suc+=int(success)
        finally:
            env.close_env(clear_cache=(i+2)%args['clear_cache_freq']==0)
            if env.render_freq:
                env.viewer.close()
        if i>=start:
            commit(i,success,steps,'success' if success else 'step_limit')
        env.test_num+=1
        i+=1
        seed+=1


_failures=[]
def watch_planner(cls):
    # Native planner.py can turn failures into an unsolved scene. Propagate
    # infrastructure exceptions only. The native solver statuses are unchanged.
    original=cls.plan_batch
    def observed(*a,**kw):
        try:return original(*a,**kw)
        except Exception as exc:
            if isinstance(exc,(OSError,MemoryError,ImportError)) or any(x in str(exc).lower() for x in
                    ('cuda','vulkan','out of memory','failed to load','cannot open','render device')):
                _failures.append(repr(exc))
            raise
    cls.plan_batch=observed

def run(task,count,plan,commit,start=0,condition='clean',audit=None):
    if not (0<=start<=count<=NATIVE_TRIALS):
        raise ValueError('invalid episode prefix')
    previous=Path.cwd()
    os.chdir(ROOT)
    try:
        from twin_render import bind
        bind()
        import torch
        torch.set_num_threads(2)
        from curobo.wrap.reacher.motion_gen import MotionGen
        watch_planner(MotionGen)
        from script import eval_policy as native
        from envs.robot.planner import CuroboPlanner
        args,limit=_configuration(task,condition,native)
        env=native.class_decorator(task)
        def verify_prefix(i,text,info,obs):
            from worker import describe
            from ledger import load, cells, logid
            cell=cells("twin").index((task,condition))
            file=Path(os.environ["R13_FULL_SCENES"])/(logid(cell,i)+".json")
            old=load(file)
            for name,value in dict(info,instruction=text,initial_obs=describe("twin",obs),fields=describe("twin",obs,True)).items():
                if value!=old[name]:
                    raise ValueError(f"changed signed input {file} {name} {old[name]!r} != {value!r}")
            print("verified-prefix",i,info["replay"]["chain"],old["initial_obs"],flush=True)
        _loop(native,env,args,limit,count,start,plan,commit,audit,verify_prefix)
    finally:
        os.chdir(previous)
