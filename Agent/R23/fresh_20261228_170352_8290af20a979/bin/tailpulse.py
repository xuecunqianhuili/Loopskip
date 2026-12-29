from pathlib import Path as P
import os,sys,json,datetime as dt,time,fcntl,hashlib,sqlite3,traceback
sys.path.insert(0,str(P(__file__).resolve().parent))
from progress import W,R,tz,read,save,alive
from contextlib import closing
assert sys.argv[1:]==[str(W),R]
def read_safe(path):
 return read(path) if P(path).is_file() else {}
def countdb(label):
 ev=R+'_'+label
 p=W/'records'/ev/f'recording-{ev}.sqlite'
 if not p.is_file():return []
 with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=2)) as c:
  return [p.parent/'episodes'/e[0] for e in c.execute("SELECT eid FROM episode_results WHERE status in ('success','fail') ORDER BY rowid")]
def rowlabels():
 p=W/'raw/expanded.jsonl'
 if not p.exists():return {}
 folders=['labels','budget_labels']
 data={k:[] for k in folders}
 for l in p.open():
  row=json.loads(l);assert row['run_id']==R
  name=hashlib.sha256(json.dumps([R,row['trajectory']],sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
  for phase in folders:
   rec=read_safe(W/'router'/phase/(name+'.json'))
   if rec and rec['run_id']==R:data[phase].append(rec['windows'])
 return {k:dict(trajectories=len(v),windows=sum(v)) for k,v in data.items()}
def run():
 old=read('STATUS.json');assert old['run_id']==R
 jobs={}
 for l in open('logs/stages.jsonl'):
  r=json.loads(l);assert r['run_id']==R;jobs[r['id']]=r
 active=[dict(mode=r['role'],job=r['tag'],pid=r['pid'],uuid=r['gpu'],start=r['start'],log=r['log']) for r in jobs.values() if 'exit_code' not in r and alive(r['pid'])]
 s=dict(run_id=R,WORK=str(W),timestamp=dt.datetime.now(tz).isoformat(timespec='seconds'),monitor_pid=os.getpid(),
        protocol_sha256=old['protocol_sha256'],active=active,services=[x for x in active if x['mode']=='serve'],environments=sum(x['mode'] in ['scene','run'] for x in active),
        B1=old['B1'],ETA=None,latest_log=active[-1]['log'] if active else old['latest_log'])
 s['results']={k:old['results'][k] for k in ['native_clean','harness_clean','native_randomized','harness_randomized']}
 for k in ['eng_parallel','eng_single']: s['results'][k]=list(map(str,countdb(k)))
 s.update(native=2,harness=2+sum(len(s['results'][k]) for k in ['eng_parallel','eng_single']))
 s['updates_by_stage']={q:read_safe(f'router/{q}/progress.json').get('updates',0) for q in ['pilot_fit','fixed','adaptive']}
 s['training_updates']=sum(s['updates_by_stage'].values())
 s['cells_downloaded']=sum(P(f'raw/expanded.parts/{i:03d}.json').exists() for i in range(100))
 s['labelled']=rowlabels()
 s['scenes']={}
 for phase in ['training','training_bimanual','calibration','dev']:
  directory=W/'scenes'/phase
  if not (directory/'plan.json').exists():continue
  cfg=read(directory/'plan.json')['payload'];assert cfg['run_id']==R
  outcomes=[m['outcome'] for i in range(cfg['num_shards']) for m in read_safe(directory/f'shard_{i:04d}/state.json').get('payload',{}).get('events',[])]
  s['scenes'][phase]={k:outcomes.count(k) for k in ['accepted','rejected','infrastructure','interrupted']}
  s['scenes'][phase]['total']=len(cfg['cells'])*cfg['per_cell']
 confirmed=[]
 for model in ['Fixed42','Adaptive']:
  paths=countdb('dev_'+model);s['dev_'+model]=len(paths)
  confirmed.append({read(d/'episode.json')['key'] for d in paths})
 s['dev_pairs']=len(set.intersection(*confirmed))
 s['cal_Adaptive']=len(countdb('cal_Adaptive'))
 s['calibration_completed']=s['cal_Adaptive']
 s['valid_terminals_excluding_replay']=s['native']+s['harness']+s['dev_Fixed42']+s['dev_Adaptive']+s['cal_Adaptive']
 s['replay']={}
 for j in jobs.values():
  if j['tag'].startswith('replay_') and j['tag'].endswith('_run'):
   nm=R+'_'+j['tag'][:-4];summary=read_safe(W/'records'/nm/'summary.json')
   if nm==R+'_replay_bimanual':
    for q in range(4):
     key=nm+f'_p{q:04d}';rec=read_safe(W/'records'/key/'summary.json')
     if rec:
      assert rec['run_id']==R and rec['eval_id']==key
      s['replay'][key]={k:rec.get(k) for k in ['labels','exact','discordant','error']}
    continue
   if summary:
    assert summary['run_id']==R and summary['eval_id']==nm
    s['replay'][nm]={k:summary.get(k) for k in ['labels','exact','discordant','error']}
 attempts=[a for i in range(4) for a in read_safe(W/'records'/(R+f'_replay_bimanual_p{i:04d}')/'state.json').get('payload',{}).get('attempts',[])]
 s['training_terminals']=sum(read_safe(W/'records'/(R+'_replay_pilot01')/f'0000.{b}.job.result.json').get('run_id')==R for b in [0,39,42,45])+sum(a['outcome']=='complete' and a['branch']!='diagnostic' for a in attempts)
 s['valid_terminals']=s['valid_terminals_excluding_replay']+s['training_terminals']
 s['replay_verified_parents']=sum(v.get('labels',0) for v in s['replay'].values())
 s['stage']=' / '.join(dict.fromkeys(item['job'].rsplit('_run_',1)[0].rsplit('_serve_',1)[0] for item in active)) or 'checkpoint'
 s['bottleneck']=' / '.join([x['job']+' (pid '+str(x['pid'])+')' for x in active]) or '核验阶段输出与下一阶段签名'
 t=time.time()
 current={k:s[k] for k in ['native','harness','training_updates','cells_downloaded','dev_pairs','dev_Fixed42','dev_Adaptive','cal_Adaptive','training_terminals','valid_terminals']}
 current.update({k+'_windows':v['windows'] for k,v in s['labelled'].items()})
 current.update({k+'_accepted':v['accepted'] for k,v in s['scenes'].items()})
 prev=read_safe('runtime/last_interval.json')
 if prev:assert prev['run_id']==R
 s.update(delta_seconds=round(t-prev.get('ts',t)),delta={k:v-prev.get(k,v if not prev else 0) for k,v in current.items()})
 if s['delta_seconds']>=1140 or not prev:
  save('runtime/last_interval.json',dict(run_id=R,ts=t,**current))
  with open('logs/intervals.jsonl','a') as f:print(json.dumps(dict(ts=s['timestamp'],run_id=R,delta=s['delta'],seconds=s['delta_seconds'],counts=current),ensure_ascii=False),file=f)
 if s['dev_pairs']>=200:s['stage']='paired_audit'
 if P('runtime/receipt_final').exists() and s['dev_pairs']==200:
  s.update(stage='completed',bottleneck='已完成开发确认和审计')
  s['B1']=read('checks/dev200.json').get('B1',{}).get('status',s['B1'])
 s['estimates']={}
 for phase in ['budget_labels','labels']:
  n=s['labelled'].get(phase,{}).get('windows',0)
  detail=read_safe('router/control/'+phase+'/status.json')
  if not detail:continue
  assert detail['run_id']==R
  s['labelled'][phase]['verified_paths']=detail.get('paths')
  if n<4837 and detail.get('eta_seconds') and t-detail['time']<120:
   when=dt.datetime.fromtimestamp(detail['time']+detail['eta_seconds'],tz).isoformat(timespec='minutes')
   s['estimates'][phase]=when
   s['ETA']=phase+' '+when+' (按实际路径加权速度粗估)'
   s['bottleneck']='同窗真前向标注，'+str(len(detail.get('jobs',[])))+' 个分片进程，已校验 '+str(detail['paths'])+' 条路径'
 for label,n,total in [('cal_Adaptive',s['cal_Adaptive'],20),('dev_Fixed42',s['dev_Fixed42'],200),('dev_Adaptive',s['dev_Adaptive'],200)]+[(k,v['accepted'],v['total']) for k,v in s['scenes'].items()]:
  if n<2 or n>=total:continue
  starts=[dt.datetime.fromisoformat(x['start']).timestamp() for x in jobs.values() if x['tag'].startswith((label+'_run_','scene_'+label+'_'))]
  if starts:
   s['estimates'][label]=dt.datetime.fromtimestamp(t+(t-min(starts))*(total-n)/n,tz).isoformat(timespec='minutes')
   if not s['ETA']:
    s['ETA']=label+' '+s['estimates'][label]+' (按有效局数累计速度粗估)'
    s['bottleneck']=('原生逐步控制与模型服务' if label.startswith(('dev_','cal_')) else '专家筛选及二次建场')+'，'+label+' 进度 '+str(n)+'/'+str(total)
 if any(j['job']=='replay_bimanual_run' for j in active):
  signatures=[read_safe(W/'records'/(R+f'_replay_bimanual_p{q:04d}')/'state.json').get('payload',{}) for q in range(4)]
  complete=sum(a['outcome']=='complete' for r in signatures for a in r.get('attempts',[]))
  s['bottleneck']='同一控制前缀的物理状态复核和原生终局分叉，已完成 '+str(complete)+' 个阶段，含前缀诊断'
  if complete>1:
   start=min(a['start_ns'] for r in signatures for a in r.get('attempts',[]))/1e9
   s['ETA']='训练分叉 '+dt.datetime.fromtimestamp(t+(t-start)*(20-complete)/complete,tz).isoformat(timespec='minutes')+' (按累计阶段速度估计)'
 if s['dev_Fixed42']==200 and s['dev_Adaptive']<200:
  n=s['dev_Adaptive'];rem=200-n
  s['remaining_episodes']=s['remaining_pairs']=rem
  s['estimates'].pop('dev_Adaptive',None)
  with open('logs/pool.jsonl','rb') as f:
   f.seek(max(0,os.fstat(f.fileno()).st_size-32768))
   last=json.loads(f.read().splitlines()[-1]);assert last['run_id']==R
  if last.get('devices'):
   s['pool_snapshot']=dict(ts=last['ts'],stage=last['stage'],cpu_idle_cores=last['free_cores'],cpu_psi=last['cpu_psi'],gpus={u:dict(index=v['index'],free=v['free']) for u,v in last['devices'].items()})
  if not s['environments']:
   s['bottleneck']='续跑等待实时 CPU、GPU 显存与渲染余量，或正在初始化服务。保留全部已提交终局。'
   if not s['services']:s['stage']='resource_admission'
   s['ETA']='入场时间取决于共享负载，暂不外推。剩余 '+str(rem)+' 局'
  else:
   z=s['environments'];minutes=round(1.6*rem/z+5)
   s['ETA']=dt.datetime.fromtimestamp(t+minutes*60,tz).isoformat(timespec='minutes')+' (按当前 '+str(z)+' 个环境、每局约 96 秒粗估，另计让卡与审计)'
   s['bottleneck']='原生复建与逐步控制，未终局 '+str(rem)+' 键。'
 elif s['dev_pairs']==200:
  s['remaining_pairs']=s['remaining_episodes']=0
  if s['stage']!='completed':
   s['bottleneck']='400 个原生终局，校验队列、请求、逐步原件与配对统计'
   s['ETA']='待收尾和原始录制审计'
 s['post_terminal_recovery']='checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82/proof.json'
 save('STATUS.json',s)
 if not P('runtime/receipt_final').exists():
  import publish
  publish.render()
 with open('logs/progress.jsonl','a') as f:print(json.dumps(s,ensure_ascii=False),file=f)
if __name__=='__main__':
 f=open('runtime/progress.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:run()
  except Exception:traceback.print_exc()
  time.sleep(12)
