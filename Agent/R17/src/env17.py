"""R17 native random LIBERO environment. No official initial-state reader here.

Replay deliberately reconstructs from a seed and the complete action prefix,
never from the flattened qpos/qvel digest stored for duplicate detection.
One independent process owns exactly one active simulation and RNG stream.
"""
import os, random, pickle
from contextlib import nullcontext
import numpy as np
from adapter.eval_libero import NOOP, SETTLING_STEPS, camera_images, observation_state
from adapter.rendering import BoundaryCameras, EGLLease
from rootutil17 import key, reseed, schema, fingerprint, sha, sig, make_env

class IllegalReset(RuntimeError): pass

class Sim:
    def __init__(self,render=True):
        self.render=render
        self.lease=EGLLease(True) if render else None
        self.cameras=self.env=self.task=None

    def close(self):
        if self.cameras is not None:
            self.cameras.enable(True)
            self.cameras=None
        if self.env is not None:
            self.env.close()
            self.env=self.task=None
        if self.lease is not None:
            self.lease.close()

    def bind(self,suite,task_id):
        if self.task==(suite,task_id):return
        self.close()
        with self.lease.acquire() if self.render else nullcontext():
            self.env,self.language,self.bddl=make_env(suite,task_id,self.render)
        self.task=(suite,task_id)
        self.sch=schema(self.env)
        self.mutable={n:getattr(self.env.sim.model,n).copy() for n in
                      ("body_pos","body_quat","site_rgba","geom_rgba","geom_group")}
        # Conditional site samplers consume site coordinates before installing
        # sampled fixtures. A fresh native hard reset reads MJCF poses here.
        # Reusing the constructor's already-placed poses would add the fixture
        # translation twice. Restore only fixture roots, never joint qpos.
        for fixture in self.env.env.fixtures_dict.values():
            name=fixture.root_body
            body=self.env.env.model.worldbody.find(f".//body[@name='{name}']")
            assert body is not None and not {'euler','axisangle','xyaxes','zaxis'}.intersection(body.attrib)
            bid=self.env.sim.model.body_name2id(name)
            self.mutable["body_pos"][bid]=np.fromstring(body.get("pos","0 0 0"),sep=" ")
            self.mutable["body_quat"][bid]=np.fromstring(body.get("quat","1 0 0 0"),sep=" ")
        self.grip_default=self.env.robots[0].gripper.current_action.copy()
        if self.render:
            from devices import MAP,gl_uuid
            self.lease.make_current()
            assert gl_uuid()==MAP[int(os.environ["R08_GPU"])]["visible"]
            assert self.env.sim._render_context_offscreen.con.offSamples==0

    def _init(self,r):
        base=key(*(r[k] for k in ("split","suite","task_id","root_index","attempt")))
        assert all(r[k]==v for k,v in base.items())
        self.bind(r["suite"],r["task_id"])
        if self.cameras is not None:
            self.cameras.enable(True)
            self.cameras=None
        for n,x in self.mutable.items():
            getattr(self.env.sim.model,n)[:]=x
        # Panda gripper action accumulates and survives a robosuite soft reset.
        self.env.robots[0].gripper.current_action=self.grip_default.copy()
        self.root_key=r["root_key"]
        self.limit=r["limit"];self.steps=0;self.success=False
        reseed(r["seed"]);self.env.seed(r["seed"])
        assert not self.env.env.deterministic_reset
        # ControlEnv.reset retries internally even on non-placement exceptions.
        # Call the same native reset directly, one attempt per root seed.
        self.obs=self.env.env.reset()
        self.raw=np.asarray(self.env.get_sim_state(),np.float64).copy()
        if self.env.check_success():raise IllegalReset("already_terminal")
        if self.render:self.cameras=BoundaryCameras(self.env,self.obs)
        for i in range(SETTLING_STEPS):
            if self.render:self.cameras.enable(i+1==SETTLING_STEPS)
            self.obs,_,done,_=self.env.step(NOOP)
            if done:raise IllegalReset("terminal_at_settling_"+str(i+1))
        if self.env.check_success():raise IllegalReset("terminal_after_settling")
        self.stable=np.asarray(self.env.get_sim_state(),np.float64).copy()
        if not (np.isfinite(self.raw).all() and np.isfinite(self.stable).all()):
            raise IllegalReset("nonfinite_init")
        # All non-floor tasks place objects on / in the workspace or its
        # fixtures. Reject only objects provably below the support plane, using
        # the upper bound of *every* MuJoCo geometry bounding sphere. These
        # are failed placements before any policy command; a tilted object
        # touching the workspace is retained.
        workspace_z=float(self.env.env.workspace_offset[2])
        if workspace_z>0:
            model=self.env.sim.model._model
            bodyroots=model.body_rootid[model.geom_bodyid]
            top=self.env.sim.data._data.geom_xpos[:,2]+model.geom_rbound
            for name,obj in self.env.env.objects_dict.items():
                bid=self.env.sim.model.body_name2id(obj.root_body)
                zmax=float(np.max(top[bodyroots==model.body_rootid[bid]]))
                if zmax<workspace_z:
                    raise IllegalReset(f"below_workspace object={name} max_geom_upper_z={zmax!r} "
                                       f"workspace_z={workspace_z!r} raw={sha(self.raw.tobytes())} "
                                       f"stable={sha(self.stable.tobytes())}")
        self.prev_grip=self.obs["robot0_gripper_qpos"].copy()
        self.placement=sha(self.env.sim.model.body_pos.tobytes()+self.env.sim.model.body_quat.tobytes())
        assert self.env.env.timestep==SETTLING_STEPS==30
        assert abs(self.stable[0]-self.raw[0]-1.5)<1e-10
        out=dict(placement_sha256=self.placement,bddl_sha256=self.bddl,schema_sha256=sig(self.sch))
        for prefix,arr in [("raw",self.raw),("stable",self.stable)]:
            out.update({f"{prefix}_{k}":v for k,v in fingerprint(arr,self.sch).items()})
        return out

    def reset(self,root):
        checks=self._init(root)
        for k,v in checks.items():
            if root[k]!=v:
                raise RuntimeError(("native_replay_drift",root["root_key"],k,root[k],v))
        return self._observation()

    def _observation(self):
        obs={"physical_step":self.steps}
        if self.steps%8==0:
            obs.update(states=observation_state(self.obs),task_description=self.language,
                       contact_delta=float(np.linalg.norm(self.obs["robot0_gripper_qpos"]-self.prev_grip)))
            if self.render:
                agent,wrist=camera_images(self.obs)
                obs["images"]={"agentview":agent,"wrist":wrist}
        return obs

    def step(self,command):
        cmd=np.asarray(command,dtype=np.float32)
        assert cmd.shape==(7,) and np.isfinite(cmd).all() and not self.success and self.steps<self.limit
        self.prev_grip=self.obs["robot0_gripper_qpos"].copy()
        if self.render:self.cameras.enable((self.steps+1)%8==0)
        self.obs,_,done,_=self.env.step(cmd.tolist())
        self.steps+=1;self.success=bool(done)
        assert self.env.env.timestep==SETTLING_STEPS+self.steps
        return self._observation(),self.success

    def state(self):
        # Hash exact integration (incl. warm starts, controls, applied forces),
        # mutable model state, policy clock, OSC targets and gripper memory.
        import mujoco
        model=self.env.sim.model
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        x=np.empty(mujoco.mj_stateSize(model._model,spec),dtype=np.float64)
        mujoco.mj_getState(model._model,self.env.sim.data._data,x,spec)
        assert np.isfinite(x).all()
        robot=self.env.robots[0];c=robot.controller
        fields=[x,self.prev_grip,robot.gripper.current_action,observation_state(self.obs)]
        fields.extend(getattr(model,n) for n in self.mutable)
        fields.extend(getattr(c,n) for n in ("goal_pos","goal_ori","initial_joint","ee_pos",
                                          "ee_ori_mat","joint_pos","joint_vel","torques"))
        return sig([self.root_key,self.steps,self.limit-self.steps,self.env.env.timestep,
                    float(self.env.env.cur_time),bool(self.env.env.done),self.success,
                    [sha(np.ascontiguousarray(a).tobytes()) for a in fields],
                    sha(pickle.dumps((np.random.get_state(),random.getstate()),protocol=4))])
