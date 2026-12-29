from protocol import *
import hashlib, yaml
p=A/'vendor/twin/RoboTwin'
def git(path,*args):return subprocess.check_output(['git','-C',str(path),*args])
rev=git(p,'rev-parse','HEAD').decode().strip()
off=git(OFF,'rev-parse','HEAD').decode().strip()
require(rev=='bf44be51cf5717a5595ce59447f2cf5263d2aa95','unexpected vendor')
patch=OFF/'experiments/robotwin/robotwin_eval.patch'
require(not git(OFF,'diff','HEAD','--','experiments/robotwin'),'source modified')
git(p,'apply','--reverse','--check',str(patch))
orig=git(p,'show','HEAD:script/eval_policy.py')
review={}
for name,src in [('original',orig),('with_fastwam',(p/'script/eval_policy.py').read_bytes())]:
 lines=src.decode().splitlines()
 keys=['expert_check = True','TASK_ENV.setup_demo(now_ep_num=now_id','episode_info = TASK_ENV.play_once()',
       'TASK_ENV.plan_success and TASK_ENV.check_success()', 'episode_info_list = [episode_info["info"]]','TASK_ENV.close_env(clear_cache=']
 spots=[[i+1 for i,line in enumerate(lines) if key in line] for key in keys]
 require([len(ns) for ns in spots]==[1,2,1,1,1,1],'unexpected eval')
 review[name]=dict(sha256=hashlib.sha256(src).hexdigest(),enabled=spots[0][0],setups=spots[1],play_once=spots[2][0],accepted=spots[3][0],language=spots[4][0],close=spots[5][0])
freq={}
for c in ('clean','randomized'):
 cfg='task_config/demo_'+c+'.yml'
 require(git(p,'show','HEAD:'+cfg)==(p/cfg).read_bytes(),'changed configuration')
 freq[c]=yaml.safe_load((p/cfg).read_text())['clear_cache_freq']
tasks=L.tasks('twin')
require(len(tasks)==50 and all('._init_task_env_(' in (p/'envs'/(n+'.py')).read_text() and 'def check_stable' not in (p/'envs'/(n+'.py')).read_text()for n in tasks),'task changes')
L.seal(D/'review/official_scene_source.json',dict(robotwin=rev,loopedwam=off,file='script/eval_policy.py',fastwam_reverse_check=True,source=review,
    clear_cache_freq=freq,task_count=len(tasks),base_task=sha(p/'envs/_base_task.py'),patch=sha(patch),local_native=sha(HERE/'native_twin.py')))
print(rev,off,review,freq)
