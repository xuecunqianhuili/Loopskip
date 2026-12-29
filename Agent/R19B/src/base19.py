from common13 import (Path,sys,os,time,hashlib,json,fcntl,datetime,subprocess,shutil,contextlib,require,
    stamp,sha,canonical,sig,read,maybe,locked,flushdir,write,BENCH,DOMAINS,REPO,OUT,GB)
import traceback,socket,math
B=Path(__file__).resolve().parents[1]
OLD=B.parent/'R13B'
PEER=B.parent/'R19A'
CONTROL=B/'control'
LOCKS=PEER/'control/gpu_locks'
SWITCH=10850
def log(path,row):
    with path.open('a') as fh: print(canonical(row),file=fh,flush=True)
def proc(pid):
    try:
        name=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        cwd=os.readlink(f'/proc/{pid}/cwd')
        return name+' '+cwd
    except OSError:return ''
def held():
    return {int(a[5].split(':')[-1]):int(a[4]) for a in (l.split() for l in Path('/proc/locks').read_text().splitlines())
            if len(a)>5 and a[1]=='FLOCK' and a[4].isdigit()}
def owner(p,h):
    try:return h.get(p.stat().st_ino)
    except FileNotFoundError:return None
def inventory():
    h=held()
    res=maybe(B.parent/'R14C/STATUS.json',{})
    reserved=res.get('owners',{}) if res.get('deadline','')>stamp() and not res.get('accepted') else {}
    def query(q):
        return [x.split(', ') for x in subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],timeout=15,text=True).splitlines() if x.strip()]
    rows={u:dict(id=int(i),uuid=u,free_mib=int(m),used_mib=int(a),jobs=[],r13=owner(OLD/'shared/run'/f'gpu{i}.lock',h),
             r19=owner(LOCKS/(u+'.lock'),h),reserved=i in reserved) for i,u,m,a in query('gpu=index,uuid,memory.free,memory.used')}
    for uid,pid,m in query('compute-apps=gpu_uuid,pid,used_memory'):
        name=proc(pid)
        role=next((tag for tag in ('R13B','R19A','R19B','R14C') if '/'+tag+'/' in name),'shared')
        rows[uid]['jobs'].append([int(pid),m,role])
        if role=='R13B':rows[uid]['r13']=int(pid)
    return list(sorted(rows.values(),key=lambda g:g['id']))
def env(d):
    raw=subprocess.check_output(['bash','-c','source ./env.sh "$1"; env -0','env',d],cwd=B)
    return dict(x.split('=',1) for x in raw.decode().split('\0') if x)
def snapshot():
    g=inventory()
    x=maybe(OLD/'robotwin/recovery/STATUS.json',{})
    t={k:x.get(k) for k in ('beijing','verified','stage','sig','phase','controller','monitor','workers','why')}
    t['alive']='recovery/eval_lease/run.py' in proc(t['controller'])
    ob=dict(beijing=stamp(),gpus=g,twin=t,protocols=[p.name for p in (PEER/'handoff').glob('*.json')])
    write(CONTROL/'inventory.json',ob);log(B/'logs/resources.jsonl',ob)
    return ob
