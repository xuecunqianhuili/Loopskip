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

B=ROOT.parent/'R08B_32x10'
