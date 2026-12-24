"""Resource-only supervisor, isolated stdlib. No CUDA imports."""
import json,sys,os,time,subprocess as sp,fcntl,shutil,hashlib,socket,traceback,datetime as dt
from pathlib import Path as P
ROOT=P(__file__).resolve().parents[1]
R=ROOT.parent/'R08'
def require(b):
    if not b:raise ValueError('identity or signature mismatch')
def now(t=None):return dt.datetime.fromtimestamp(t or time.time(),dt.timezone.utc).isoformat()
def read(path):return json.loads(P(path).read_bytes())
def digest(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def atomic(path,data):
    path=P(path)
    tmp=path.with_name('.'+path.name+'.'+str(time.time_ns()))
    with tmp.open('x') as f:
        f.write(data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def log(name,row):
    with open('logs/'+name+'.jsonl','a') as f:f.write(json.dumps(dict(ts=now(),**row),ensure_ascii=False)+'\n')
def cmd(*args):return sp.check_output(args,timeout=20,text=True,stderr=sp.DEVNULL)
def smi(kind,fields):
    return [[c.strip() for c in l.split(',')] for l in cmd('nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits').splitlines() if l.strip()]
def owners():
    rows=[]
    for uuid,pid,mem in smi('compute-apps','gpu_uuid,pid,used_memory'):
        q=dict(uuid=uuid,pid=pid,memory_MiB=mem)
        rows.append(q)
        p=P('/proc')/pid
        try:
            q['ppid']=int((p/'stat').read_text().rsplit(')',1)[1].split()[1])
            q['cores']=next(l.split()[-1] for l in (p/'status').read_text().splitlines() if l.startswith('Cpus_allowed_list:'))
            if p.stat().st_uid==os.getuid():
                q['script']=[P(x).name for x in (p/'cmdline').read_text().split('\0') if x.endswith('.py')]
                e={k:v for k,_,v in (s.partition('=') for s in (p/'environ').read_bytes().decode(errors='replace').split('\0')) if k in ('CUDA_VISIBLE_DEVICES','RANK','LOCAL_RANK','WORLD_SIZE','MASTER_PORT','OMP_NUM_THREADS','MUJOCO_EGL_DEVICE_ID')}
                q.update(e)
                if 'LOCAL_RANK' in e:q['uuid_match']=e['CUDA_VISIBLE_DEVICES'].split(',')[int(e['LOCAL_RANK'])]==uuid
        except Exception:q['incomplete']=True
    return rows
def cpu():
    a=list(map(int,P('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(a),a[3]
def inspect():
    a,b=cpu()
    v=dict(utc=now(),cpu_allowed=sorted(os.sched_getaffinity(0)),scheduler=[k for k in ('SLURM_JOB_ID','PBS_JOBID','LSB_JOBID','SLURM_JOB_GPUS') if k in os.environ],scheduler_cli=[k for k in ('squeue','bjobs','qstat') if shutil.which(k)])
    for key in ('cpu','memory','io'):
        v[key+'_psi']=float(P('/proc/pressure/'+key).read_text().split()[1].split('=')[1])
    v['available_gib']=int(next(l.split()[1] for l in P('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1048576
    v['free_gib']=shutil.disk_usage('.').free/2**30
    v['load']=os.getloadavg()
    v['stage']=read(R/'logs/pipeline.json')['stage']
    v['gpu']=smi('gpu','index,uuid,pci.bus_id,memory.used,utilization.gpu')
    v['apps']=owners()
    v['tcp_listen_ports']=sorted({int(l.split()[3].rsplit(':',1)[-1]) for l in cmd('ss','-lntH').splitlines()})
    time.sleep(1)
    c,d=cpu()
    v['idle_pct']=round(100*(d-b)/max(1,c-a),2)
    return v
def reasons(v):
    host=[];other=[]
    if v['cpu_psi']>50 and v['idle_pct']<5:host.append('CPU 持续争用')
    if v['io_psi']>5 or v['free_gib']<40:host.append('IO 或磁盘紧张')
    if v['memory_psi']>1 or v['available_gib']<64:host.append('内存紧张')
    if v['stage']!='done':other.append('R08 全队列未释放 ('+v['stage']+')')
    if v['apps']:other.append('GPU 正在使用')
    if v['scheduler'] or v['scheduler_cli']:other.append('调度授权待核验')
    if len(v['gpu'])!=8 or any(int(g[3])>16 or int(g[4]) for g in v['gpu']):other.append('未确认设备空闲')
    if not other and not host:
        if not (R/'checks/train_done.json').is_file() or not (R/'logs/verify.log').is_file():other.append('R08 终态证据不全')
        if any('R08/' in x or any(k in x for k in ('pipeline08.py','train08.py','eval08.py','ruler08.py','report08.py')) for x in cmd('ps','-eo','args=').splitlines()):other.append('发现 R08 进程')
        if v['cpu_psi']>15 or v['load'][0]>len(v['cpu_allowed'])*.6:other.append('CPU 余量不确定')
    return host,other
def report(s):
    table=['# R08-B 固定路径推理进度','',
    '1. 动作深度应放在哪个阶段，目前没有 A2−A3 或 A5−A6 配对证据。',
    '2. 第五轮视觉读取的净收益未知，须分开验证 VC−A4 和 V2−VC。',
    '3. 保留官方动作侧改用 P1 视觉侧的挽回与新增失败均未知，等待 M2−A4。','',
    '**'+s['state']+'**　'+s['updated']+'　已提交 '+str(s['valid'])+'/34000 局。未测项用 — 表示。','',
    '；'.join(s['reasons']) or '检查中','',
    '当前进度见 STATUS.json，资源证据见 logs/resources.jsonl。下次检查 '+str(s['next_check'])+'。守候锁仅防本任务重复。','',
    '已排他建目录、登记任务、冻结配置与排队顺序。'+s['preparation'],'',
    '|ID|视觉/动作|Kv|Ka|N|d|视觉轮次（按步）|视觉/动作块|Spatial|Object|Goal|Long|总分|%|ΔA4|ΔM1|实测成本|距1950/1970|',
    '|'+ '---|'*18]
    for x in read('plans/matrix.json')['queue']:
        reads='/'.join(''.join(map(str,r)) for r in x['read'])
        table.append('|{id}|{vision}/{action}|{kv}|{ka}|{n}|{d}|'.format(**x)+reads+'|{vision_blocks}/{action_blocks}|'.format(**x)+'—|'*10)
    table+=['','A4 是 V0 与 M0 的唯一实体。E 为官方共享模型，P 为 R06 P1 的 30 个独立块。未完成正式全量与 Long 配对，无法确定总体或共享最佳、套件抵消、成本与达标差距。尚无依据推荐下一轮。','',
    '## 恢复','',chr(96)+s['resume']+chr(96),'','运行前复核身份与锁。若守候已运行，重复启动被拒绝。未经正式验证不得发布结论。']
    atomic('RETURN.md','\n'.join(table)+'\n')
def init():
    ident=read('plans/identity.json')
    require(ROOT==P('/home/jmguo/code/LooSkip/Agent/R08B_32x10')==P.cwd())
    require(ident==read('run.lock') and ident['root']==str(ROOT) and ident['host']==socket.gethostname() and ident['uid']==os.getuid() and ident['run_id']=='R08B-f0e714af-1c30-4865-90e5-bb86addce258')
    require(not P('run.lock').is_symlink())
    lock=open('run.lock','r+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('R08-B 已有运行锁持有者')
    require(digest('plans/matrix.json')==P('plans/matrix.sha256').read_text().split()[0])
    return lock,ident
def main():
    lock,ident=init()
    me=dict(pid=os.getpid(),boot_id=P('/proc/sys/kernel/random/boot_id').read_text().strip(),start_ticks=P('/proc/self/stat').read_text().split()[21],run_id=ident['run_id'],launch=now())
    atomic('runtime/supervisor.json',me)
    def status(state,why,nxt,v,err=None):
        p=P('runtime/progress.json')
        s=read(p) if p.exists() else dict(valid=0,current=None,suites=dict.fromkeys(['spatial','object','goal','long'],0),gates=dict.fromkeys(['G0','G1','G2','G3'],'PENDING'),eta_seconds=None)
        s.update(state=state,supervisor=me,updated=now(),next_check=nxt,reasons=why,resource=v,error=err,
            resume='cd '+str(ROOT)+' && bash reproduce_commands.sh resume',
            preparation=('CPU 准备状态见 checks/prep.json。' if P('checks/prep.json').exists() else 'CPU 准备尚未完成。')+('' if P('runtime/ready.json').exists() else '正式执行器尚未验收，守候本身不会启动模型。'))
        atomic('STATUS.json',s)
        if not s['valid']:report(s)
        log('state',dict(state=state,reasons=why,next=nxt))
    while True:
        end=time.time()+1200; v={};err=None
        try:
            v=inspect()
            log('resources',v)
            host,other=reasons(v)
            why=host+other
            if not host and P('src/prep.py').is_file() and P('runtime/prep.enabled').exists() and not P('checks/prep.json').exists():
                status('PREP_CPU',why,now(end),v)
                sp.run(['bash','reproduce_commands.sh','_prepare',str(lock.fileno())],check=True,pass_fds=(lock.fileno(),),timeout=900)
            if not P('checks/prep.json').exists():why.append('等待低压时段完成 CPU 准备')
            if not P('runtime/ready.json').exists():why.append('正式执行器未验收')
            if not why:
                ready=read('runtime/ready.json')
                require(ready['run_id']==ident['run_id'] and ready['runner']==digest('src/runner.py'))
                status('RUN',[],now(end),v)
                result=sp.run(['bash','reproduce_commands.sh','_run',str(lock.fileno())],pass_fds=(lock.fileno(),))
                if result.returncode==0 and read('STATUS.json')['state']=='COMPLETE':return
                status('YIELD',['资源变化或门禁阻塞'],now(end),v)
                end=time.time()+1200;why=['等待重新核验']
        except Exception as exc:
            err=str(exc);log('errors',dict(error=traceback.format_exc()))
            why=['审计或准备异常，保持阻塞']
        status('WAITING_RESOURCE',why,now(end),v,err)
        time.sleep(max(1,end-time.time()))
if __name__=='__main__':main()
