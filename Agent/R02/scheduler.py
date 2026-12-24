"""Persistent R02 local queue. Atomic checkpoints. Resume the same names only."""
from pathlib import Path
import json,os,sys,subprocess as sp,time,signal,fcntl,sqlite3,traceback,collections,datetime
R=Path(__file__).resolve().parent
D=R/'raw'
SESSION='R02-1797348145'
START,TRAIN,DISPATCH,DRAIN,STOP,END=1797348145,1797376500,1797377700,1797378180,1797378300,1797379200
def iso(t):return datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds')
def save(p,b):
    q=p.with_suffix('.tmp'+str(os.getpid()))
    q.write_text(json.dumps(b,indent=2,ensure_ascii=False)+'\n')
    q.replace(p)
def append(p,b):
    with p.open('a') as f: f.write(json.dumps(b,ensure_ascii=False)+'\n')
def active(x):
    pid=x.get('pid',-1)
    try:
        proc=Path('/proc')/str(pid)
        return os.getpgid(pid)==pid and (b'R02_TOKEN='+x['token'].encode()) in (proc/'environ').read_bytes().split(b'\0') and str(R) in str((proc/'cwd').resolve())
    except (OSError,KeyError):return False
def statepath(i):return D/'state'/f'{i}.json'
def inspect_episodes():
    out={}
    for path in (D/'bench').glob('*/'):
        if not path.is_dir():continue
        bs={}
        for db in list(path.rglob('*.db'))+list(path.rglob('*.sqlite*')):
            if db.suffix not in ('.db','.sqlite','.sqlite3'): continue
            try:
                with sqlite3.connect(f'file:{db}?mode=ro',uri=True,timeout=.05) as c:
                    bs[str(db.relative_to(path))]=c.execute('select count(*) from episode_results').fetchone()[0]
            except sqlite3.Error: pass
        out[path.name]=sum(bs.values())
    return out
def logtail(p):
    if not p or not Path(p).is_file():return ''
    with open(p,'rb') as f:
        f.seek(max(os.path.getsize(p)-1024,0))
        return f.read().decode(errors='replace').strip().split('\n')[-1][-220:]
def monitor(t,states):
    mem=open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]
    m=dict(time=iso(t),unix=t,load=os.getloadavg(),available_GiB=round(int(mem)/1048576,1),remaining_s=DISPATCH-t,
           windows={g:len(list((D/g).glob('*.npz')))*4 for g in ['pilot','dev','train','test']},
           native_rows=inspect_episodes(),tails={i:logtail(x['log']) for i,x in states.items() if x['status']=='running'},
           errors={i:x['status'] for i,x in states.items() if x['status'] in ('error','interrupted')})
    helper=R/'progress.py'
    if helper.is_file():
        try:m.update(json.loads(sp.check_output([sys.executable,str(helper)],timeout=15)))
        except Exception:traceback.print_exc()
    append(D/'heartbeats.jsonl',m)
    print('heartbeat',m,flush=True)
    return m
def control():
    lock=open(D/'controller.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks={};last=0;hb={};prev=None
    states={p.stem:json.loads(p.read_text()) for p in (D/'state').glob('*.json')}
    base=dict(session=SESSION,start=START,deadline=END,stop_training=TRAIN,stop_dispatch=DISPATCH,drain=DRAIN,stop=STOP,
            timezone='Asia/Shanghai',controller=os.getpid(),command='bash ./launch.sh',log=str(D/'logs/control.log'))
    print('controller',iso(time.time()),base)
    while True:
        t=int(time.time())
        done=(R/'seal').exists() or t>=DRAIN
        for i,x in states.items():
            if x['status']!='running':continue
            proc=tasks.get(i)
            if proc and proc.poll() is None or not proc and active(x):
                if t>=DRAIN and active(x):
                    os.killpg(x['pid'],signal.SIGTERM if t<DRAIN+20 else signal.SIGKILL)
                continue
            code=proc.poll() if proc else None
            x.update(status=('interrupted' if code is None or code<0 else 'ok' if code==0 else 'error'),end=t,exit=code)
            save(statepath(i),x);append(D/'events.jsonl',dict(x));print(iso(t),i,x['status'],code)
        lanes={x['lane'] for x in states.values() if x['status']=='running'}
        if not done:
            for p in sorted((R/'jobs').glob('*.json')):
                try:
                    j=json.loads(p.read_text());i=p.stem
                    if i in states or j['lane'] in lanes:continue
                    if t>=(DISPATCH if j.get('kind')=='pair' else TRAIN):continue
                    if not all(states.get(q,{}).get('status')=='ok' for q in j.get('needs',[])):continue
                    if not all((R/k).is_file() for k in j.get('files',[])):continue
                    token=SESSION+'-'+os.urandom(8).hex()
                    log=str(D/'logs'/f'{i}.log')
                    env=dict(os.environ,R02_TOKEN=token,OMP_NUM_THREADS=str(j.get('threads',5)),MKL_NUM_THREADS=str(j.get('threads',5)))
                    with open(log,'ab') as f:
                        proc=sp.Popen(j['argv'],cwd=R/'work',env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True)
                    tasks[i]=proc;lanes.add(j['lane'])
                    x=states[i]=dict(**j,id=i,start=t,status='running',pid=proc.pid,token=token,log=log)
                    save(statepath(i),x);append(D/'events.jsonl',x);print(iso(t),'started',i,proc.pid)
                except Exception:traceback.print_exc()
        if t-last>=600 or prev!=lanes or done:
            hb=monitor(t,states);last=t;prev=lanes.copy()
        finished=done and not lanes
        if finished and (R/'export.py').is_file():
            try:base['export_code']=sp.call([sys.executable,str(R/'export.py')],timeout=max(1,STOP-t-3))
            except Exception:traceback.print_exc()
        save(R/'status.json',dict(**base,updated=iso(t),phase='closed' if finished else 'draining' if done else 'running' if lanes else 'awaiting next queue',jobs=states,heartbeat=hb))
        if finished:break
        time.sleep(4)
if __name__=='__main__':control()
