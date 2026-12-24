"""A deterministic CPU callback fixture, no real scenes, policy or score."""
from types import SimpleNamespace
import numpy as np, random
from twin_sim import _loop, START_SEED, CAMERAS

class Unstable(Exception):pass
class Native:
    UnStableError=Unstable
    @staticmethod
    def generate_episode_descriptions(task,data,n):
        assert n==100
        return [{'unseen':[str(random.random()) for _ in range(n)]}]

class Scene:
    def get_all_actors(self):return []
    def get_all_articulations(self):return []

class Env:
    scene=Scene()
    render_freq=0
    step_lim=25
    def __init__(self):
        self.setups=[]
        self.commands=[]
    def setup_demo(self,now_ep_num,seed,is_test,**kw):
        assert is_test
        self.setups.append((now_ep_num,seed))
        np.random.seed(seed)
        if seed==START_SEED or seed==START_SEED+2 and self.setups.count((now_ep_num,seed))==2:
            raise Unstable()
        self.plan_success=(seed!=START_SEED+1)
        self.eval_success=False
        self.take_action_cnt=0
        self.seed=seed
    def play_once(self):return {'info':{}}
    def close_env(self,**kw):pass
    def check_success(self):return True
    def set_instruction(self,instruction):self.text=instruction
    def get_instruction(self):return self.text
    def get_obs(self):
        assert self.take_action_cnt%24==0
        return {'joint_action':{'vector':np.zeros(14)},'observation':{k:{'rgb':np.zeros((1,1,3),np.uint8)} for k in CAMERAS}}
    def take_action(self,x,action_type):
        assert action_type=='qpos'
        self.commands.append(x.tobytes())
        self.take_action_cnt+=1
        if self.test_num==0 and self.take_action_cnt==2:self.eval_success=True

def check(start,expected=None):
    env=Env()
    out=[]
    sent=[]
    def plan(i,obs,text,info):
        out.append(('p',i,info['scene_seed'],text))
        return np.arange(24*14,dtype=np.float32).reshape(24,14)
    def audit(i,cmd):sent.append(cmd.tobytes())
    def commit(*args):out.append(('c',*args))
    args={'task_name':'fixture','render_freq':0,'clear_cache_freq':5}
    prefix=[]
    def verify(i,text,info):
        assert expected[i]==("p",i,info["scene_seed"],text)
        prefix.append(i)
    _loop(Native,env,args,env.step_lim,2,start,plan,commit,audit,verify)
    assert prefix==list(range(start))
    assert sent==env.commands
    assert len(sent)==(25 if start else 27)
    assert out[-1]==('c',1,False,25,'step_limit')
    return out
if __name__=='__main__':
    whole=check(0)
    resumed=check(1,whole)
    assert whole[0][2]==START_SEED+3 and whole[1]==('c',0,True,2,'success')
    assert whole[2:]==resumed and resumed[0][2]==START_SEED+4
    print('callback fixture only: passed native candidate rejection, prefix replay, 24+1 controls and early stop')
