"""Single lock owner. Only issue leases to descendant process groups on user-authorized devices."""
import os,time,signal,sys,ctypes as C,subprocess as sp,traceback,fcntl
from guard import P,ROOT,R,read,now,log,atomic,init,inspect,reasons,report,digest
from paths import need
from journal import locked_asset,encode
class App(C.Structure):
    _fields_=[('pid',C.c_uint),('memory',C.c_ulonglong),('gi',C.c_uint),('ci',C.c_uint)]
class Mem(C.Structure):
    _fields_=[(k,C.c_ulonglong) for k in ('total','free','used')]
class NV:
    def __init__(self,devices):
        self.lib=C.CDLL('libnvidia-ml.so.1')
        self.call('nvmlInit_v2')
        self.gpus={}
        for d in devices:
            h=C.c_void_p();buf=C.create_string_buffer(128)
            self.call('nvmlDeviceGetHandleByIndex_v2',C.c_uint(d['index']),C.byref(h))
            self.call('nvmlDeviceGetUUID',h,buf,C.c_uint(128))
            need(buf.value.decode()==d['uuid'],'NVML UUID')
            self.gpus[d['index']]=h
    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        need(rc==0,(name,rc))
    def poll(self):
        data={}
        for i,h in self.gpus.items():
            m=Mem();self.call('nvmlDeviceGetMemoryInfo',h,C.byref(m))
            owners=set()
            for mode in ('Compute','Graphics'):
                n=C.c_uint(128);apps=(App*128)()
                self.call('nvmlDeviceGet'+mode+'RunningProcesses_v3',h,C.byref(n),apps)
                owners.update(a.pid for a in apps[:n.value])
            data[i]=dict(free=m.free//1048576,pids=sorted(owners))
        return data
def topology(v):
    fixed=read('plans/share.json')
    g={int(r[0]):r for r in v['gpu']}
    need(not v['scheduler'] and not v['scheduler_cli'] and len(g)==8,'scheduler or inventory changed')
    topo=[]
    for k,i in enumerate(fixed['indices']):
        uid=fixed['uuids'][k]
        need(i>0 and g[i][1]==uid,'inventory mismatch')
        bus=g[i][2].lower()[-12:]
        info=P('/proc/driver/nvidia/gpus',bus,'information').read_text()
        need(uid in info and bus in info,'kernel driver mapping')
        cores=v['cpu_allowed'][5*k:5*k+5]
        need(len(cores)==5,'CPU resources')
        topo.append(dict(index=i,uuid=uid,egl_uuid=uid,cores=cores,pci=bus,worker=k))
    return topo
def check(nv,group=None,exclusive=False):
    live=read(R/'logs/pipeline.json')
    stage=live['stage']
    need(stage in ('train','done'),('R08 priority',stage))
    if exclusive:need(stage=='done','exclusive benchmark deferred')
    if stage=='train':
        need(live['controller']==4013988 and P('/proc/4013988').is_dir(),'R08 changed jobs')
        t=read(R/'logs/train_live.json')
        need(t['step']<65050,'approaching R08 evaluation')
        need(time.time()-(R/'logs/train_live.json').stat().st_mtime<300,'R08 heartbeat stale')
    psi={k:float(P('/proc/pressure/'+k).read_text().split()[1].split('=')[1]) for k in ['cpu','io','memory']}
    need(psi['cpu']<50 and psi['io']<5 and psi['memory']<1,('pressure',psi))
    need(int(next(l.split()[1] for l in P('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))>134217728,'RAM')
    if stage=='done':
        need((R/'checks/train_done.json').exists() and (R/'logs/verify.log').exists(),'R08 terminal evidence missing')
        need(not any(x in sp.check_output(['ps','-u',str(os.getuid()),'-o','args='],text=True) for x in ['src/pipeline08.py','src/train08.py','src/eval08.py','src/ruler08.py','src/report08.py']),'R08 process')
    info=nv.poll();auth=read('plans/share.json')
    for i,d in info.items():
        other=set()
        for p in d['pids']:
            try:
                if group and os.getpgid(p)==group:continue
            except ProcessLookupError:continue
            other.add(p)
        expected=auth['train'][i-1]
        allowed={auth['external'][i-1]} if not exclusive else set()
        if stage=='train':
            allowed.add(expected)
            need(expected in other,('R08 topology changed',i,other))
        need(other<=allowed,('new external GPU process',i,other))
        need(d['free']>=(6144 if group else 16384),('GPU headroom',i,d['free']))
        if exclusive and not group:need(d['free']>79000,'not exclusive')
    return dict(stage=stage,psi=psi,devices=info,group=group,stamp=time.monotonic(),exclusive=exclusive)
def main(mode):
    lock,ident=init()
    me=dict(pid=os.getpid(),boot_id=P('/proc/sys/kernel/random/boot_id').read_text().strip(),start_ticks=P('/proc/self/stat').read_text().split()[21],run_id=ident['run_id'],launch=now())
    atomic('runtime/supervisor.json',me)
    def status(state,why,delay=1200,error=None):
        prev=read('STATUS.json')
        if prev.get('state')=='COMPLETE' and state!='COMPLETE':raise SystemExit('already complete')
        prev.update(state=state,updated=now(),next_check=now(time.time()+delay) if delay else None,reasons=why,error=error,resource=v,supervisor=me,
            preparation='合成路径、四槽、故障注入与统计单测已通过。真实门禁与闭环进度见 checks/ 和 checkpoints/。')
        atomic('STATUS.json',prev)
        if not prev['valid']:report(prev)
        elif state!='RUN':
            text=P('RETURN.md').read_text().split('\n## 当前资源状态\n')[0]
            atomic('RETURN.md',text+'\n## 当前资源状态\n'+state+'　'+'，'.join(why)+'。下次检查 '+str(prev['next_check'])+'。恢复命令见 STATUS.json。\n')
        log('state',dict(state=state,reasons=why,next=prev['next_check']))
    while True:
        v={};child=None;retry=True;err=None;rc=-1
        try:
            v=inspect();log('resources',v)
            host,_=reasons(v)
            need(not host,host)
            topo=topology(v);nv=NV(topo)
            exclusive=P('runtime/benchmark.pending').exists()
            permit=check(nv,exclusive=exclusive)
            for d in topo:
                i=d['index']
                if permit['stage']=='train':
                    need(any(r.get('uuid_match') and r['uuid']==d['uuid'] and r.get('LOCAL_RANK')==str(i) and r.get('WORLD_SIZE')=='8' and 'train08.py' in r.get('script',[]) for r in v['apps']),'rank mismatch')
            locked_asset('plans/topology.json',encode(topo))
            v['authorization']='user approved shared GPU use during R08 training; see plans/share.json'
            log('permit',permit)
            status('RUN',['授权共享，R08 优先。独占 B1 另计。' if not exclusive else '独占计时'],5)
            out='logs/runner-'+str(time.time_ns())+'.log'
            with open(out,'x') as f:
                child=sp.Popen([sys.executable,'-Bu','src/runner.py',str(lock.fileno()),mode],pass_fds=(lock.fileno(),),start_new_session=True,stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL)
            log('children',dict(pid=child.pid,mode=mode,output=out))
            last=0
            while child.poll() is None:
                lease=check(nv,child.pid,exclusive)
                atomic('runtime/permit.json',lease)
                if time.monotonic()-last>60:
                    log('permit',lease);last=time.monotonic()
                    # The supervisor is the sole resource lease writer. Runner owns episode progress.
                try:child.wait(timeout=2)
                except sp.TimeoutExpired:pass
            rc=child.returncode
            if rc==0 and read('STATUS.json')['state']=='COMPLETE':return
            if rc==0 and mode in ('preflight','gates','smoke','verify','summary','prepare'):
                status('WAITING_RESOURCE',['已完成 '+mode+'，单次命令退出，未启动正式队列'],0);return
            if rc==75:
                why=['正式进度已保存，等待独占 B1 计时']
            else:
                retry=False;why=['执行异常，保留证据等待定位 '+out];err='exit '+str(rc)
        except Exception as e:
            err=str(e);why=['暂停派发，等待安全许可',err]
            if child and child.poll() is None:
                atomic('runtime/permit.json',{})
                # Process group is created in a private session above, never the R08 group.
                if os.getpgid(child.pid)==child.pid:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=8)
                    except sp.TimeoutExpired:
                        if os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                status('YIELD',why,error=err)
            log('errors',dict(error=traceback.format_exc()))
        finally:
            atomic('runtime/permit.json',{})
            if 'nv' in locals():
                nv.lib.nvmlShutdown();del nv
        if not retry or mode not in ('run','resume','wait'):
            status('BLOCKED',why,0,err);sys.exit(2)
        status('WAITING_RESOURCE',why,error=err)
        time.sleep(1195)
if __name__=='__main__':main(sys.argv[1])
