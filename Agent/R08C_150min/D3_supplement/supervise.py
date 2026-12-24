"""R08-C single resource and deadline owner. All simulation sessions have a private PGID."""
import os,sys,signal,subprocess as sp,traceback,time,fcntl,math,shutil
from guard import P,ROOT,R,B,read,atomic,log,now,inspect,digest
from nvcheck import NV,topology
from runner import elapsed,D
from paths import need
TOTAL=9000
def main():
    need(P.cwd()==ROOT==P('/home/jmguo/code/LooSkip/Agent/R08C_150min') and D==read('D3_supplement/run.lock') and D['prior_run_id']==read('run.lock')['run_id'] and D['uid']==os.getuid() and D['boot_id']==P('/proc/sys/kernel/random/boot_id').read_text().strip(),'owner')
    lock=open('run.lock','r+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    need(elapsed()<8680 and read('STATUS.json')['state']!='COMPLETE','time or done')
    atomic('runtime/progress.json',dict(current='D3',phase='D3 audit',phase_since=now()))
    me=dict(pid=os.getpid(),start_ticks=P('/proc/self/stat').read_text().split()[21],boot=D['boot_id'],run_id=D['run_id'])
    atomic('runtime/supervisor.json',me)
    auth=read('plans/share.json')
    topo=read('plans/topology.json')
    def status(state,reason='',extra=None):
        a=read('runtime/progress.json') if P('runtime/progress.json').exists() else {}
        t=elapsed()
        counts={i:len(list(P('checkpoints',i).glob('wave-*.json')))*4 for i in ('D0','D1','D2','D3')}
        i=a.get('current');n=counts.get(i,0)-a.get('prior',0)
        rate=n/max(1,time.monotonic()-a.get('formal_start',time.monotonic())) if a.get('phase')=='formal' and n>0 else 0
        eta=(2000-counts.get(i,0))/rate if rate else None
        remaining=0
        for j,x in counts.items():
            if x==2000:continue
            remaining+=eta if j==i and eta else (1-x/2000)*(1914 if j in ('D0','D2') else 1587)+270
        s=dict(**a,state=state,updated=now(),remaining_s=max(0,round(TOTAL-t,1)),remaining_gpu_s=max(0,round(8700-t,1)),elapsed_s=round(t,2),
           deadline=D,supervisor=me,valid=sum(counts.values()),by_config=counts,blocking=reason,episodes_hour=round(3600*rate,2),
           estimated_group_finish_utc=now(time.time()+eta) if eta else None,estimated_finish_utc=now(time.time()+remaining) if remaining else None,
           estimate_basis='当前组实测速度，后续组按 B 历史墙钟及 G3 估算，未含等待',details=extra)
        atomic('STATUS.json',s);log('status',s)
        return s
    def verify_start():
        for path,h in read('D3_supplement/frozen.json').items():need(digest(path)==h,('changed launcher',path))
        v=inspect();log('inventory',v)
        need(topology(v)==topo and topo==read(B/'plans/topology.json'),'locked topology')
        need(v['free_gib']>80 and v['available_gib']>128 and v['io_psi']<5 and v['memory_psi']<1 and v['idle_pct']>10,'host pressure')
        need(v['stage']=='train','R08 reservation')
        for d in topo:
            i=d['index']
            need(any(z.get('uuid_match') and z['uuid']==d['uuid'] and int(z['pid'])==auth['train'][i-1] and z.get('LOCAL_RANK')==str(i) and z.get('WORLD_SIZE')=='8' and 'train08.py' in z.get('script',[]) for z in v['apps']),('rank',i))
        return NV(topo)
    def lease(nv,group):
        stage=read(R/'logs/pipeline.json');tr=read(R/'logs/train_live.json')
        need(stage['stage']=='train' and stage['controller']==4013988 and tr['step']<65050 and time.time()-(R/'logs/train_live.json').stat().st_mtime<300,'R08 eval or reservation')
        need(read(B/'STATUS.json')['state'] in ('WAITING_RESOURCE','COMPLETE') and not read(B/'runtime/permit.json').get('group'),'R08-B active')
        info=nv.poll()
        for idx,x in info.items():
            need(auth['train'][idx-1] in x['pids'],'training changed')
            need(x['free']>(6144 if group else 15360),('GPU memory',idx,x['free']))
        psi={k:float(P('/proc/pressure/'+k).read_text().split()[1].split('=')[1]) for k in ['cpu','memory','io']}
        need(psi['io']<10 and psi['cpu']<50 and psi['memory']<1 and int(next(l.split()[1] for l in P('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))>134217728,('pressure',psi))
        return dict(group=group,stamp=time.monotonic(),devices=info,step=tr['step'],psi=psi,stage=stage['stage'])
    def stop(child):
        atomic('runtime/permit.json',{})
        if child and child.poll() is None and os.getpgid(child.pid)==child.pid and os.getsid(child.pid)==child.pid:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=4)
            except sp.TimeoutExpired:
                if os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                child.wait()
    def launch(script):
        path='logs/'+script+'-'+str(time.time_ns())+'.log'
        with open(path,'x') as f:
            p=sp.Popen([sys.executable,'-Bu','-m',script],stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
        log('children',dict(pid=p.pid,script=script,log=path));return p
    def term(*a):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,term)
    status('AUDIT')
    phase_checked=False;running=False;reason='';endstate='TIMEBOX_PARTIAL';nv=None;child=None;last=0;phase=''
    try:
        while elapsed()<8675:
            if child is None and elapsed()>=8400:reason='no new job after 140 min';break
            try:
                if nv is None:nv=verify_start()
                a=lease(nv,child.pid if child else None)
            except Exception as e:
                reason=str(e);stop(child);child=None
                if nv:nv.lib.nvmlShutdown();nv=None
                status('WAITING_RESOURCE',reason);log('interrupt',dict(cause=reason))
                time.sleep(min(30,max(0,8675-elapsed())));continue
            if elapsed()>=8400 and not phase_checked:
                phase_checked=True
                st=status('RUN')
                if st.get('phase')!='finished' and (not st.get('estimated_group_finish_utc') or st['estimated_group_finish_utc']>now(time.time()+8670-elapsed())):reason='140 min ETA gate';break
            if child:
                atomic('runtime/permit.json',a)
                rc=child.poll()
                if rc is not None:
                    child=None;atomic('runtime/permit.json',{})
                    if rc:
                        endstate='REPLAY_MISMATCH' if rc==42 else 'TIMEBOX_PARTIAL';reason=f'{name} exit {rc}';break
                    if name=='run_c':
                        endstate='VERIFYING';reason='';break
                    status('PREP_CPU');continue
            if not child:
                name='preflight' if not P('D3_supplement/preflight.json').exists() else ('run_c' if P('plans/ready.json').is_file() else '')
                if elapsed()>=8400:reason='no new group at 140 min';break
                if name:
                    running=True;child=launch(name)
                    a.update(group=child.pid,stamp=time.monotonic());atomic('runtime/permit.json',a)
                    status('RUN' if name=='run_c' else 'AUDIT',name)
            current=read('runtime/progress.json') if P('runtime/progress.json').exists() else {}
            key=(name,current.get('current'),current.get('phase'))
            if time.monotonic()-last>30 or key!=phase:
                log('permit',a);last=time.monotonic();phase=key
                s=status('RUN' if name=='run_c' else 'AUDIT' if name else 'PREP_CPU','' if name else 'Preparing isolated runner')
                if elapsed()>=8400 and s.get('phase')!='finished':
                    eta=s.get('estimated_group_finish_utc')
                    if not eta or eta>now(time.time()+8670-elapsed()):reason='140 min ETA gate';break
            time.sleep(1)
    except BaseException:
        reason=traceback.format_exc();log('interrupt',dict(cause=reason))
    finally:
        stop(child)
        if nv:nv.lib.nvmlShutdown()
    if not running:endstate='BLOCKED_RESOURCE'
    if endstate=='TIMEBOX_PARTIAL' and not reason:reason='GPU time limit'
    status(endstate,reason)
    if P('D3_supplement/finalize_c.py').exists() and elapsed()<8980:
        p=launch('finalize_c')
        try:p.wait(timeout=max(1,8985-elapsed()))
        except sp.TimeoutExpired:stop(p)
if __name__=='__main__':main()
