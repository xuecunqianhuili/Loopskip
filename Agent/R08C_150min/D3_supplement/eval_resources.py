"""Check the live primary evaluation first. No CUDA or EGL contexts. No writes in R08."""
import os,time
from guard import read,P,R,B,ROOT,digest,log,now
from paths import need

def pipeline():
    stage=read(R/'logs/pipeline.json')
    need(stage['stage']=='evaluation' and stage['controller']==4013988,'waiting for primary evaluation')
    proc=P('/proc')/str(stage['controller'])
    need((proc/'cwd').resolve()==R and b'pipeline08.py' in (proc/'cmdline').read_bytes(),'R08 controller identity')
    need(read(R/'checks/train_done.json')['step']==65100,'training phase not closed')
    need(read(B/'STATUS.json')['state'] in ('WAITING_RESOURCE','COMPLETE') and not read(B/'runtime/permit.json').get('group'),'R08-B active')
    return stage

def actual_hosts(v,topo):
    """Require one proven, already loaded primary server per shared physical UUID."""
    pipeline()
    need(v['idle_pct']>25 and v['cpu_psi']<20 and v['io_psi']<3 and v['memory_psi']<1,'CPU or IO busy')
    need(v['free_gib']>100 and v['available_gib']>180,'disk/RAM')
    need(v['stage']=='evaluation','primary evaluation has not taken its allocation')
    expected={d['index']:d for d in topo}
    need(set(expected)==set(range(1,8)),'different topology')
    need(all(not P('/proc',str(k)).exists() for k in read('plans/share.json')['train']),'DDP still active')
    primary={}
    for app in v['apps']:
        if 'evaluate.py' not in app.get('script',[]) and 'early08.py' not in app.get('script',[]):continue
        p=P('/proc',str(app['pid']))
        if (p/'cwd').resolve()!=R:continue
        if int(app['memory_MiB'])<2048:continue
        i=int(app.get('MUJOCO_EGL_DEVICE_ID',-1))
        if i not in expected:continue
        need(app['uuid']==app['CUDA_VISIBLE_DEVICES']==expected[i]['egl_uuid']==expected[i]['uuid'],'R08 physical device mismatch')
        need(os.sched_getaffinity(int(app['pid']))==set(v['cpu_allowed']),'CPU affinity reservation changed')
        need(i not in primary,'multiple R08 services')
        primary[i]=int(app['pid'])
    need(set(primary)==set(expected),('primary still loading',sorted(primary)))
    ready=read(R/'checks/devices.json')
    need(ready.get('required_free_mib',0)<=15*1024,'R08 reservation increased')
    need(all(x['visible']==expected[x['id']]['uuid'] and x['egl']==x['id'] for x in ready['devices'] if x['id'] in expected),'egl reservation')
    log('eval_share',dict(utc=now(),R08_loaded=primary,R08_worker_count=len(primary),idle_pct=v['idle_pct'],priority='R08',headroom_mib=15*1024,private_pipes=True))
    return primary

def poll(nv,group):
    stage=pipeline()
    info=nv.poll()
    need(len(info)==7,'topology')
    for idx,x in info.items():
        need(x['free']>(17*1024 if group else 29*1024),('reserve for priority evaluation',idx,x['free']))
    psi={k:float(P('/proc/pressure/'+k).read_text().split()[1].split('=')[1]) for k in ['cpu','memory','io']}
    need(psi['io']<5 and psi['cpu']<25 and psi['memory']<1 and int(next(l.split()[1] for l in P('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))>134217728,('pressure',psi))
    m=R/'logs/matrix.log'
    need(m.is_file() and time.time()-m.stat().st_mtime<300,'R08 evaluation heartbeat')
    with m.open('rb') as f:
        f.seek(max(0,m.stat().st_size-4096))
        lines=f.read().splitlines()
    if lines:need(b'waiting for memory' not in lines[-1] and b'worker errors' not in lines[-1],'primary evaluation needs resources')
    need(read(R/'checks/devices.json').get('required_free_mib',0)<=15*1024,'R08 reservation changed')
    return dict(group=group,stamp=time.monotonic(),devices=info,step=65100,psi=psi,stage=stage['stage'],R08_reserve_mib=15360)
