"""Offline checks. The CPU fixture never produces trial records, gate proofs or GPU claims."""
from protocol import *
import run as c
import metrics as m
import native_twin as nt
from types import SimpleNamespace
import importlib.util as il, numpy as np, random, copy
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
sid=read(R/'eval_F.json')['sig']
doc=validate(sid,False)
assert doc['model']['candidate']=='F'
assert D==Path.cwd() and TRAINING_ROOT==D.parent
assert (TRAINING_ROOT/'run/eval_F.json').read_bytes()!=(R/'eval_F.json').read_bytes()
def module(f):
 spec=il.spec_from_file_location('fixture',f);obj=il.module_from_spec(spec);spec.loader.exec_module(obj);return obj
genfile=A/'vendor/twin/RoboTwin/description/utils/generate_episode_instructions.py'
fixture=read(TRAINING_ROOT/'review/text_diag/hashseed-0.json')['clean']
cases={q['scene_seed']:q for q in fixture}
def fake_setup(seed):
 return cases[seed]['episode_info']
class Rejected(Exception):pass
class Env:
    step_lim=400;render_freq=0
    def setup_demo(self,now_ep_num,seed,is_test,**kw):
        self.seed=seed
        if seed not in cases:raise Rejected('diagnostic fixture')
        self.i=now_ep_num
        self.take_action_cnt=0
        self.eval_success=False
        self.plan_success=True
        np.random.seed(seed)
    def play_once(self):
        # A variable number of external calls perturbs the process RNG, never
        # the task-specific native string generator.
        for _ in range(self.i*7+variance):random.choice([0])
        return dict(info=fake_setup(self.seed))
    def close_env(self,**kw):pass
    def set_instruction(self,instruction):self.instruction=instruction
    def get_instruction(self):return self.instruction
    def check_success(self):return True
    def take_action(self,cmd,action_type):
        assert cmd.shape==(14,) and action_type=='qpos'
        self.take_action_cnt+=1;self.eval_success=True
nt._observe=lambda e:dict(state=np.full((14,),float(e.seed)))
nt._fingerprint=lambda e:L.digest(e.seed)
def drive(start,count,ledger):
    native=module(genfile);native.UnStableError=Rejected
    env=Env();calls=[]
    def plan(i,obs,text,info):
        assert i>=start
        scene=dict(info,instruction=text,fields={'fixture':i},initial_obs=L.digest({'fixture':i}))
        validate_scene(rows[i],scene,ledger[i-1] if i else None)
        ledger.append(scene)
        calls.append(i)
        return np.zeros((24,14))
    def prefix(i,text,info,obs):
        assert ledger[i]['instruction']==text and all(ledger[i][k]==v for k,v in info.items())
    nt._loop(native,env,dict(task_name='adjust_bottle',task_config='demo_clean',render_freq=0,clear_cache_freq=5),400,count,start,plan,lambda *a:None,None,prefix)
    assert calls==list(range(start,count))
rows=full_rows()
variance=2;control=[];drive(0,5,control)
variance=31;split=[];drive(0,4,split)
variance=0;drive(4,5,split)
assert control==split
for i,r in enumerate(control):
 assert r['replay']['draw']['pool']==fixture[i]['unseen_sha256']
 assert r['replay']['draw']['after']==fixture[i]['python_after']
for k in ['instruction','initial_id','scene_seed','initial_obs','chain','rejected','pool','before']:
    scene=copy.deepcopy(split[4])
    if k in ['before','pool']:scene['replay']['draw'][k]='changed'
    elif k in scene:scene[k]=-1 if k=='scene_seed' else 'changed'
    else:scene['replay'][k]=['changed']
    try:validate_scene(rows[4],scene,split[3])
    except ValueError:pass
    else:raise RuntimeError(k)
def check_schedule():
    with tempfile.TemporaryDirectory(dir=D/'tmp') as tmp:
        dev=dict(id=0,uuid='fixture')
        global_gate=c.gate;c.gate=lambda sid,d:Path(tmp)
        import protocol
        original=protocol.gate;protocol.gate=c.gate
        try:
            for cell,n in [(0,5),(3,2)]:
                for kind,rep,size in [('step0',None,1),('cold',1,n),('cold',2,n-1),('cold',2,n)]:
                    j=c.next_gate(sid,dev,dev)
                    assert (j['kind'],j['rep'],j.get('episodes',1))==(kind,rep,size),j
                    dest=c.artifact(j);dest.parent.mkdir(parents=True,exist_ok=True);dest.touch()
                    if j.get('interrupt') or j.get('continuation'):
                        x=interrupt_file(Path(tmp),cell,j.get('continuation'))
                        x.parent.mkdir(parents=True,exist_ok=True);x.touch()
            assert c.next_gate(sid,dev,dev) is None
        finally:c.gate=global_gate;protocol.gate=original
check_schedule()
print('CPU_PASS synthetic control fixtures only, native pools=5, rejected tampering=8, scheduler=8 jobs')
