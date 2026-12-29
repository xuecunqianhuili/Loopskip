import json,hashlib,os,yaml,subprocess,sys
from pathlib import Path as P
W=P(os.environ['WORK'])
R=os.environ['RUN_ID']
assert P.cwd()==W and json.load(open('STATUS.json'))['run_id']==R
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def git(d,*args): return subprocess.check_output(['git','-C',str(d),*args],text=True).strip()
def load(p): return json.load(open(p))
def y(p): return yaml.safe_load(open('deps/RoboTwin/task_config/'+p+'.yml'))
def filelist(path):
 return {str(P(k).resolve()):s for s,k in (l.split() for l in open(path))}
refs={d:dict(path=str(W/'deps'/d),url=git('deps/'+d,'remote','get-url','origin'),commit=git('deps/'+d,'rev-parse','HEAD')) for d in ('RoboTwin','LoopedWAM','curobo')}
refs['harness']={k:load('plans/harness.json')[k] for k in ('source','origin','HEAD','describe','src_tree')}
assert refs['RoboTwin']['commit']=='bf44be51cf5717a5595ce59447f2cf5263d2aa95'
assert refs['LoopedWAM']['commit']=='51aac2536c4857275a66f0229ad02a1351a5c341'
refs['publications']={k: {field:load('plans/'+k+'.json')[field] for field in ('id','sha')} for k in ('wan','hf','sim_hf')}
paths=['deps/LoopedWAM/experiments/robotwin/'+k for k in ['setup_robotwin.sh','robotwin_eval.patch','eval_robotwin.py','loopedwam_policy/deploy_policy.py','loopedwam_policy/deploy_policy.yml']]
paths+=['deps/LoopedWAM/src/loopedwam/'+k for k in ['data/normalizer.py','data/text.py','policy.py','models/elastic.py','models/loop_mot.py']]
paths+=['deps/RoboTwin/'+k for k in ['envs/_base_task.py','envs/click_bell.py','envs/robot/robot.py','envs/camera/camera.py','script/eval_policy.py','description/utils/generate_episode_instructions.py']]
paths+=list(map(str,P('deps/RoboTwin/task_config').glob('*.yml')))
limits=y('_eval_step_limit')
assert len(limits)==50 and limits['click_bell']==400
protocol=dict(run_id=R,WORK=str(W),upstream=refs,source_sha256={str(W/k):sha(k) for k in paths},
 file_sha256={**filelist('plans/wan.sha256'),**filelist('plans/policy.sha256'),**filelist('plans/assets.expected')},
 policy=dict(name='robotwin50/LoopedWAM-E',checkpoint=str(W/'weights/robotwin50/LoopedWAM-E/policy.pt'),student=True,step_condition=True,frozen=True,lora=False,action_loops=4,steps=2,script_default_steps=10,d=0.5,solver='Euler shift_override=1',noise={'shape':[1,32,14],'dtype':'fp32','per_query_cpu_seed':42},H=32,E=24,base='F60',steps_per_query=[list(range(30)),list(range(30))],prefills=1,batch=1,t5='Wan UMT5-XXL BF16, streaming blocks on CUDA, token embedding gather on CPU'),
 visual={'source':'native RGB uint8','camera':y('_camera_config')['D435'],'top':['head',320,256],'bottom':[['left',160,128],['right',160,128]],'resize':'PIL bilinear','image':[3,384,320],'scale':'CHW CUDA BF16 * (2/255) - 1'},
 state_action={'state':'joint_action.vector','action':'absolute qpos','order':['left 6','left gripper continuous','right 6','right gripper continuous'],'normalizer':'robotwin z-score, eps 1e-8, forward clip [-5,5], backward official'},
 text={'instruction_type':'unseen','template':"A video recorded from a robot's point of view executing the following instruction: {task}",'applications':1,'token_limit':128,'source':'env.get_instruction() after expert play_once, rebuild and generate_episode_descriptions(...,100) + np.random.choice','python_random_seed':'scene seed'},
 simulation={'tasks':limits,'settings':{k:y('demo_'+k) for k in ['clean','randomized']},'termination':'native eval_success or take_action_cnt == step_lim','expert':'plan_success AND check_success, rebuild same seed','patch':'LoopedWAM FastWAM robotwin_eval.patch','skip_get_obs_within_replan':True,'recording':'video writer off, original _get_eval_video_frame only reads now_obs. RGB and per-control qpos saved separately','renderer':'SAPIEN rt 32 spp depth 8 oidn'},
 streams={'order':'seed = base + 10000*(2*task_index+setting_index) + rejected_and_accepted_candidate_offset, except engineering click_bell clean starts at 23000000 and randomized at 23010000','task_order':list(limits),'setting_order':['clean','randomized'],'engineering':23000000,'training':33000000,'calibration':43000000,'dev':53000000,'formal_do_not_dispatch':4300000,'formal_seed':42},
 harness={'server':'vla_eval.serve_background + PredictModelServer','runner':'vla_eval.orchestrator.Orchestrator','transport':'raw','sharding':'per eval_id SQLite','episodes_per_task_key':1,'max_steps':None,'policy_queue':'client only, clear on terminal/reset','render_probe':str(W/'logs/sim_render_2.log')})
p=P('plans/protocol.json'); b=json.dumps(protocol,indent=2,ensure_ascii=False)+'\n'
if p.exists():assert p.read_text()==b
else:p.write_text(b)
print(sha(p))
