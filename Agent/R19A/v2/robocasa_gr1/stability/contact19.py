"""Read-only GR1 P42 bottle diagnostic. One task 0 / trial 0 action block, never a score."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from functools import wraps

HERE = Path(__file__).resolve().parent
FRESH = HERE.parents[1]/'gr1_fresh'
PILOT = FRESH/'checks/robocasa_gr1/pilot/native-fast-01'
PASS_SHA = '6c89855262a5a4ec4eea3f1367c6493677df319c83fa0045a65376c9dfe3e7dc'
TASK = 'gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env'
KINDS = ('arm','hand','tabletop','other')

def require(ok, msg):
    if not ok:raise RuntimeError('GR1 contact diagnostic: '+msg)

def sha(data):return hashlib.sha256(data).hexdigest()

def signed(path, digest):
    raw = path.read_bytes()
    require(sha(raw)==digest,'changed '+path.name)
    value = json.loads(raw)
    x = value['data']
    require(sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==value['sha256'],
            'bad signature '+path.name)
    return x

proof = signed(PILOT/'pass.json',PASS_SHA)
require(proof['status']=='PASS' and proof['scored'] is False and all(proof['equal'].values())
        and all(proof['archive'].values()),'pilot status')
ref = signed(PILOT/'native.json',proof['runs']['native'])
require(ref['code']==proof['code'] and ref['job']==proof['job'] and
        ref['trajectory']['trial']['task']==TASK and ref['job']['case']=='P42','wrong reference task')
trace = ref['trace']
require(trace['cell']==trace['trial']==0 and trace['mode']=='native' and len(trace['controls'])==720
        and len(trace['plans'])==60,'wrong reference trajectory')
source = FRESH/'src/simfast19.py'
require(sha(source.read_bytes())==proof['code']['simfast19.py'],'unapproved native instrumentation')
spec = importlib.util.spec_from_file_location('contact_native_gr1',source)
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)

def vec(a):return list(map(float,a))

def classify(body_names, geom_name, hands, arm_prefix, counter):
    """Use physical ancestry and collision geom name. Keep full evidence even for unknown geometry."""
    for name in body_names:
        if any(name.startswith(prefix) for prefix in hands):return 'hand'
    if any(name.startswith(arm_prefix) and any(token in name for token in
           ('arm_mount','upper_arm','lower_arm','_hand_yaw','_hand_roll','_hand_pitch','_eef'))
           for name in body_names):
        return 'arm'
    # The registered counter's cabinet/base is not a tabletop.
    if '_top' in geom_name and (geom_name.startswith(counter+'_') or
            any(n.startswith(counter+'_') for n in body_names)):
        return 'tabletop'
    return 'other'

def first_events(reset, substeps):
    first = dict.fromkeys(KINDS)
    loaded = dict.fromkeys(KINDS)
    pair = robot = robot_loaded = None
    seen = {}
    for row in [reset,*substeps]:
        for contact in row['contacts']:
            kind = contact['category']
            event = dict(control=row['control'], substep=row['substep'], t_s=row['t_s'], **contact)
            if pair is None:pair=event
            if first[kind] is None:first[kind]=event
            if kind in ('arm','hand') and robot is None:robot=event
            ids=(contact['target']['geom_id'],contact['other']['geom_id'])
            if ids not in seen:seen[ids]=event
            if contact.get('normal_force_N',0)>0:
                if loaded[kind] is None:loaded[kind]=event
                if kind in ('arm','hand') and robot_loaded is None:robot_loaded=event
    return dict(first_pair=pair,first_robot=robot,first_by_class=first,first_loaded_by_class=loaded,
                first_robot_loaded=robot_loaded,first_per_geom_pair=list(seen.values()))

class Contact(sf.Trace):
    def __init__(self,out):
        super().__init__('native',0,0,1,out)
        self.rows=[]
        self.pending=None
        self.answers=0
        self.saved=False

    def geometry(self, gid):
        if gid in self.geoms:return self.geoms[gid]
        require(0<=gid<self.model.ngeom,'unexpected flex contact')
        body=int(self.model.geom_bodyid[gid])
        name=self.model.geom(gid).name or ''
        ids=[]
        while True:
            ids.append(body)
            if body==0:break
            body=int(self.model.body_parentid[body])
        names=[self.model.body(i).name or '' for i in ids]
        kind='bottle' if self.bid in ids else classify(names,name,self.hands,self.arm_prefix,self.counter)
        record=dict(geom_id=gid,geom_name=name,body_id=ids[0],body_name=names[0],category=kind)
        self.geoms[gid]=record
        return record

    def observe(self,control,index):
        # mj_step1 has just populated contact geometry and body poses for the pre-integration state.
        d=self.data
        contacts=[]
        for i in range(d.ncon):
            c=d.contact[i]
            a,b=int(c.geom1),int(c.geom2)
            if a not in self.bottle and b not in self.bottle:continue
            require((a in self.bottle)!=(b in self.bottle),'unexpected bottle self contact')
            t,u=(a,b) if a in self.bottle else (b,a)
            other=self.geometry(u)
            contacts.append(dict(index=i,geom1=a,geom2=b,target=self.geometry(t),other=other,
                category=other['category'],pos_m=vec(c.pos),normal_geom1_to_geom2=vec(c.frame[:3]),
                distance_m=float(c.dist),includemargin_m=float(c.includemargin),
                exclude=int(c.exclude),efc_address=int(c.efc_address)))
        return dict(control=control,substep=index,t_s=float(d.time)-self.t0,sim_time_s=float(d.time),
            ncon=int(d.ncon),pose=sf.pose.pose(d.xpos[self.bid],d.xquat[self.bid]),
            qpos_before=vec(self.raw.sim.data.get_joint_qpos(self.joint)),contacts=contacts)

    def begin(self, env, obs):
        super().begin(env,obs)
        initial=self.current['poses']['0']
        require(initial==trace['poses']['0'],'reset pose or identity differs from native P42')
        target=initial['objects']['obj']
        self.bid=int(target['body_id'])
        self.joint,=target['free_joints']
        require(target['root_body']=='obj_main' and self.joint=='obj_joint0','bottle identity')
        self.dt=initial['model_dt_s']
        self.t0=initial['sim_time_s']
        require(self.raw.lite_physics and self.dt==0.002 and initial['control_hz']==20.,'unexpected integrator')
        self.model=self.raw.sim.model._model
        self.data=self.raw.sim.data._data
        require(self.model.body(self.bid).name==target['root_body'],'root body id')
        self.hands=tuple(g.naming_prefix for g in self.raw.robots[0].gripper.values() if g is not None)
        require(len(self.hands)==2 and all(self.hands),'GR1 hands')
        self.arm_prefix=self.raw.robots[0].robot_model.naming_prefix
        self.counter=self.raw.counter.name
        self.geoms={}
        self.bottle={i for i in range(self.model.ngeom) if self.geometry(i)['category']=='bottle'}
        require(self.bottle,'no target geoms')
        self.reset=self.observe(0,0)
        self.force=self.client.np.empty(6,dtype=self.client.np.float64)

    def wrap_native(self,mj,name):
        # No extra step, forward, collision or render. The contact force accessor writes a private buffer.
        if name not in ('mj_step1','mj_step2'):return
        fn=getattr(mj,name)
        @wraps(fn)
        def observe_step(*args,**kw):
            result=fn(*args,**kw)
            if not self.vector:return result
            require(len(args)==2 and args[0] is self.model and args[1] is self.data,'other physics context')
            c=len(self.current['controls'])+1
            i=len(self.rows)+1
            require(1<=c<=12 and (i-1)//25+1==c,'unexpected substep count')
            if name=='mj_step1':
                require(self.pending is None,'nested step1')
                self.pending=self.observe(c,i)
                require(math.isclose(self.pending['t_s'],(i-1)*self.dt,abs_tol=1e-10),'step1 time')
            else:
                part=self.pending
                require(part is not None and part['substep']==i and part['ncon']==int(self.data.ncon),
                        'step2 contacts changed')
                t=float(self.data.time)-self.t0
                require(math.isclose(t,i*self.dt,abs_tol=1e-10),'step2 time')
                for record in part['contacts']:
                    idx=record['index']
                    contact=self.data.contact[idx]
                    require((int(contact.geom1),int(contact.geom2))==(record['geom1'],record['geom2']),
                            'contact order changed')
                    if int(contact.efc_address)>=0:
                        mj.mj_contactForce(self.model,self.data,idx,self.force)
                        record['normal_force_N']=float(self.force[0])
                        record['local_wrench']=vec(self.force)
                q=vec(self.raw.sim.data.get_joint_qpos(self.joint))
                part.update(t_after_s=t,qpos_after=q,qvel_after=vec(self.raw.sim.data.get_joint_qvel(self.joint)),
                            qpos_pose_after=sf.pose.pose(q[:3],q[3:]),qpos_full_sha256=sha(self.data.qpos.tobytes()))
                self.rows.append(part)
                self.pending=None
            return result
        self.patch(mj,name,observe_step)

    def physical(self,action):
        result=super().physical(action)
        c=len(self.current['controls'])
        require(1<=c<=12 and len(self.rows)==25*c and self.pending is None,'control duration')
        require(self.current['controls'][-1]==trace['controls'][c-1],f'control {c} differs from P42')
        return result

    def save(self):
        doc=self.current
        require(not self.saved and self.answers==2 and len(self.rows)==300 and
                doc['controls']==trace['controls'][:12] and doc['poses']==trace['poses'] and
                doc['plans']==trace['plans'][:2],'native prefix differs')
        output=dict(status='PASS',scored=False,cell=0,trial=0,case='P42',task=TASK,dt_s=self.dt,
           t0_sim_s=self.t0,frame='contacts and pose from mj_step1 at t_s; qpos_after at t_after_s after mj_step2',
           target=dict(key='obj',body_id=self.bid,joint=self.joint,geoms=sorted(self.bottle)),
           classification=dict(hand_prefixes=self.hands,robot_prefix=self.arm_prefix,counter=self.counter),
           pilot=dict(path=str(PILOT/'native.json'),sha256=proof['runs']['native'],pass_sha256=PASS_SHA,
                      matched_controls=12,matched_plan_images=2,matched_poses=[0,1,12]),
           script_sha256=sha(Path(__file__).read_bytes()),reset=self.reset,
           controls=doc['controls'],plans=doc['plans'],poses=doc['poses'],substeps=self.rows,
           **first_events(self.reset,self.rows))
        sf.publish(self.out/'checks/contact.json',output)
        self.saved=True

    def watch_connection(self,link):
        # Exactly one original action reply is permitted. Preserve the native Captured exception on None.
        send,recv=link.send,link.recv
        def outbound(msg):
            if msg[0]=='plan':
                _,idx,commands,obs,_,info=msg
                doc=self.current
                require(idx==0 and doc is not None and len(doc['plans'])==self.answers<2 and
                        len(commands)==len(doc['controls'])==12*self.answers and
                        info['initial_id']==trace['poses']['0']['initial_id'],'plan identity')
                frame=sf.video(obs['video.ego_view'])
                require(frame==self.next_video==trace['plans'][self.answers],'P42 video mismatch')
                doc['plans'].append(frame)
            elif msg[0]=='done':
                self.save()
            else:
                raise RuntimeError('a contact diagnostic cannot commit scores')
            return send(msg)
        def inbound():
            value=recv()
            require(self.answers<2 and (value is None)==(self.answers==1),'one policy response then None required')
            self.answers+=1
            return value
        self.patch(link,'send',outbound)
        self.patch(link,'recv',inbound)

def main():
    args=sys.argv[1:]
    expected=sf.timed.check_command([sys.argv[0],'--non-scoring',*args])
    require(args[3:]==[TASK,'tabletop','1','0','full'],'task 000-000 only')
    diagnostic=Contact(Path(os.environ['OUT']))
    sf.timed.execute(args,expected,diagnostic)
    require(diagnostic.saved,'missing contact evidence')
    print('GR1_CONTACT PASS 000-000 P42 12 controls 300 substeps unscored',flush=True)

if __name__=='__main__':main()
