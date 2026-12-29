import argparse,datetime as dt,hashlib,json,os,sys,subprocess as sp,fcntl,signal,shlex,time,traceback,uuid
from pathlib import Path as P
W=P(os.environ['WORK']); R=os.environ['RUN_ID']; Beijing=dt.timezone(dt.timedelta(hours=8))
def now():return dt.datetime.now(Beijing).isoformat(timespec='seconds')
def read(path):return json.loads(P(path).read_text())
def save(path,d):
 path=P(path);tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def log(file,d):
 with open(file,'a') as f:print(json.dumps({'ts':now(),'run_id':R,**d},ensure_ascii=False),file=f,flush=True)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def sign():
 return {p:sha(p) for p in ['plans/protocol.json','plans/policy.sha256','plans/wan.sha256','plans/assets.expected','plans/harness.json','bin/worker.py','bin/active','bin/env',*['src/'+k+'.py' for k in ['sim','sim_render','hbridge','hbridge_native','policy_r23','policy_routes','policy_t5']]]}
def gpu():
 s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return [dict(index=int(i),uuid=u,free=int(f),util=int(l)) for i,u,f,l in (x.split(', ') for x in s.strip().splitlines())]
def init():
 global D,F,base,last
 a=argparse.ArgumentParser();a.add_argument('--run-id',required=True);a.add_argument('--work',type=P,required=True);a.add_argument('--resume',action='store_true');a.add_argument('--repair',type=str)
 v=a.parse_args();assert a and W==v.work.resolve()==P.cwd() and R==v.run_id==read('STATUS.json')['run_id']==read('plans/protocol.json')['run_id']
 F=open('runtime/master.lock','w');fcntl.flock(F,fcntl.LOCK_NB|fcntl.LOCK_EX)
 base=sign()
 if v.resume:
  D=read('runtime/state.json')
  assert D['run_id']==R and D['work']==str(W) and base['plans/protocol.json']==D['signature']['plans/protocol.json']
  for k,e in D['done'].items():assert sha(e['out'])==e['hash'] and read(e['out'])[0]['run_id']==R
  if base!=D['signature']:
   if not v.repair:raise ValueError('signature differs, explicit repair description required')
   log('logs/repairs.jsonl',dict(reason=v.repair,old=D['signature'],new=base))
   D['signature']=base
 else:
  assert not P('runtime/state.json').exists()
  D=dict(run_id=R,work=str(W),signature=base,done={},attempts=[],stage='preflight',start=now())
 last=0
 for f,h in read('plans/protocol.json')['source_sha256'].items():assert sha(f)==h,f
 for f,h in read('plans/protocol.json')['file_sha256'].items():
  st=os.stat(f);stat=[st.st_size,st.st_mtime_ns,st.st_ino]
  if f in D.setdefault('sources',{}): assert D['sources'][f]==stat,f
  else:D['sources'][f]=stat
 status('build','waiting for verified cuRobo extensions')
procs={}
def status(stage=None,detail=None):
 global last
 if stage:D['stage']=stage
 if detail is not None:D['bottleneck']=detail
 D.update(timestamp=now(),master_pid=os.getpid());save('runtime/state.json',D)
 done={k:read(e['out']) for k,e in D['done'].items()}
 native=[r for k,v in done.items() if k.startswith('native') for r in v];harness=[r for k,v in done.items() if k.startswith('harness') for r in v]
 active=[dict(pid=p.pid,mode=j['mode'],job=j['id'],uuid=u) for p,j,u in procs.values() if p.poll() is None]
 counts=dict(native=len(native),harness=len(harness),training_updates=0,dev_pairs=0)
 prev=D.get('previous',{});n=time.time()
 s=dict(run_id=R,WORK=str(W),timestamp=now(),stage=D['stage'],master_pid=os.getpid(),bottleneck=D['bottleneck'],**counts,
        environments=sum(x['mode'] in ['native','run'] for x in active),services=[x for x in active if x['mode']=='serve'],active=active,
        ETA=None,B1='B1_PENDING',delta_seconds=round(n-prev.get('ts',n)),delta={k:v-prev.get(k,0) for k,v in counts.items()},
        results={k:[r['record_dir'] for r in v] for k,v in done.items()},latest_log=D.get('last_log'),protocol_sha256=base['plans/protocol.json'])
 save('STATUS.json',s);log('logs/progress.jsonl',s)
 if n-prev.get('ts',0)>1140:D['previous']=dict(ts=n,**counts)
 last=time.monotonic()
 print(now(),s['stage'],s['bottleneck'],counts,flush=True)
def pick(minfree,excluded=(),render=False):
 while True:
  gs=gpu()
  choices=[g for g in gs if g['free']>=minfree and g['uuid'] not in excluded and g['util']<95]
  if choices:
   best=max(choices,key=lambda g:g['free']-25*g['util']+(3000 if render and g['index']==6 else 0))
   log('logs/selection.jsonl',dict(selected=best,eligible=choices,load=os.getloadavg(),stage=D['stage']))
   return best['uuid']
  status(detail=f'waiting for {minfree} MiB free');time.sleep(25)
def start(mode,tag,u,**kw):
 assert base==sign(),'source changed'
 name=tag+'_'+uuid.uuid4().hex[:10]
 path=W/'runtime'/f'{name}.json'
 j=dict(run_id=R,id=name,mode=mode,signature=base,**kw)
 if mode=='serve':j['ready']=str(path.with_suffix('.ready.json'))
 save(path,j)
 cmd=[sys.executable,'-u',str(W/'bin/worker.py'),'--work',str(W),'--run-id',R,'--job',str(path),'--sha256',sha(path),'--action-loops','4','--steps','2']
 logfile=str(W/'logs'/(name+'.log'))
 rec=dict(mode=mode,tag=tag,id=name,cmd=shlex.join(cmd),gpu=u,log=logfile,start=now(),job=str(path))
 with open(logfile,'x') as f:
  p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,PYTHONHASHSEED='0'),start_new_session=True)
 rec['pid']=p.pid;D['last_log']=logfile;D['attempts'].append(rec);log('logs/commands.jsonl',rec)
 procs[p.pid]=(p,j,u);status(tag,f'{mode} pid {p.pid} on {u}');return p,j,path
def stop(p):
 if p.poll() is None:
  p.terminate()
  try:p.wait(20)
  except sp.TimeoutExpired:p.kill();p.wait()
def wait(item,ready=False):
 p,j,path=item;t0=time.monotonic();dest=P(j['ready']) if ready else path.with_suffix('.out.json')
 while p.poll() is None:
  if ready and dest.exists():
   rec=read(dest);assert rec['pid']==p.pid and rec['run_id']==R;return rec
  if time.monotonic()-last>600:status()
  if time.monotonic()-t0>(360 if ready else 7200):stop(p);raise TimeoutError(path)
  time.sleep(1)
 if p.returncode or not dest.exists():raise RuntimeError(f'{path} exit={p.returncode}, see {W}/logs/{j["id"]}.log')
 return read(dest)
def finish(tag,item):
 rows=wait(item)
 assert rows and all(r['run_id']==R and r['plans']>0 and (r['success'] or r['steps']==r['step_limit']) for r in rows),rows
 out=item[2].with_suffix('.out.json');D['done'][tag]=dict(out=str(out),hash=sha(out),signature=base)
 status(tag+'_complete','recorded native terminal')
 return rows
def done(tag):return read(D['done'][tag]['out'])
def engineering():
 while not P('runtime/curobo_ready').exists():
  if time.monotonic()-last>300:status()
  time.sleep(2)
 sp.run(['sha256sum','-c','plans/curobo.sha256'],check=True)
 for i,setting in enumerate(['clean','randomized']):
  tag='native_'+setting
  if tag not in D['done']:
   u=pick(11800,render=True)
   row=dict(run_id=R,task='click_bell',setting=setting,seed=23000000+10000*i)
   finish(tag,start('native',tag,u,rows=[row]))
  r=done(tag)[0]
  row={k:r[k] for k in ['run_id','key','task','setting','seed','instruction','initial','step_limit']}
  tag='harness_'+setting
  if tag not in D['done']:
   envg=pick(7200,render=True);svc=pick(7900,[envg])
   service=start('serve','serve_'+setting,svc)
   try:
    ready=wait(service,True);evalid=R+'_F60_'+setting+'_'+service[1]['id'].split('_')[-1]
    result=finish(tag,start('run',tag,envg,rows=[row],url=ready['url'],eval_id=evalid,shard_id=0,num_shards=1))
    if result[0]['key']!=row['key']:raise ValueError('scene mismatch')
    print('FIRST_TERMINAL',json.dumps(result[0]),flush=True)
   finally:stop(service[0])
  status(tag+'_recorded','auditing paired traces')
 status('engineering_audit','verify both settings before expanding')
if __name__=='__main__':
 try:init();engineering()
 except BaseException as e:
  traceback.print_exc()
  for p,j,u in procs.values():stop(p)
  if 'D' in globals() and 'last' in globals():status('repair',str(e))
  raise
