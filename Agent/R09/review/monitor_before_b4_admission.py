"""Read-only admission and status. Never signal or reserve another job."""
from common import *
from devices import check_proc,MAP,IDS,now,egl_id
import xml.etree.ElementTree as ET
import re,shutil,time,subprocess,datetime,fcntl,traceback
RUN=OUT/'runtime'
STATUS=OUT/'STATUS.json'
ID=dict(task='R09-H8E8-Future',base_sha256=BASE_SHA,root=str(OUT),seed=42,format=1)
def get(p):
    return read(p) if p.is_file() else {}
def log(p,x):
    with p.open('a') as f: print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f,flush=True)
def locked():
    g=open(OUT/'run.lock','a+')
    fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    g.seek(0)
    data=g.read()
    if data: assert json.loads(data)==ID
    else:
        json.dump(ID,g)
        g.flush();os.fsync(g.fileno())
    return g
def queued():
    """Do not confuse gaps between children of a live per-device queue with a release."""
    queue={}
    raw=subprocess.check_output(['ps','-eww','-o','uid=,pid=,pgid=,comm=,args='],text=True,errors='replace',timeout=10)
    for line in raw.splitlines():
        fields=line.split(None,4)
        if len(fields)<5:continue
        uid,pid,pgid,comm,args=fields
        if comm not in ('bash','sh','zsh','dash','python','python3','torchrun','fish'): continue
        if int(uid)==os.getuid():
            try:
                if (Path('/proc')/pid/'cwd').resolve().is_relative_to(OUT): continue
            except OSError: pass
        pat=r'(?:^|/|\s)[\w.-]*(?:eval|train|run)[\w.-]*\.sh\s+([0-7])(?=\s|$)|(?:^|\s)(?:CUDA_VISIBLE_DEVICES|GPU_ID|GPU_IDS|GPU_INDEX|--gpu|--gpu-id|--gpus)[= ]["\x27]?([0-7](?:,[0-7])*)\b'
        for m in re.finditer(pat,args):
            for idx in (m[1] or m[2]).split(','):
                key=(int(idx),int(pgid))
                queue[key]=dict(gpu=int(idx),pgid=int(pgid),source='device argument' if m[1] else 'explicit GPU binding')
    return list(queue.values())

def resources():
    tree=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=30))
    locks=subprocess.run(['lslocks','-rn','-o','PID,PATH'],capture_output=True,text=True,check=True).stdout
    locks=[l for l in locks.splitlines() if ('/R08' in l or 'gpu' in l.lower())]
    pipeline=get(R08/'logs/pipeline.json')
    b=R08.parent/'R08B_32x10'
    c=R08.parent/'R08C_150min'
    breq=get(b/'runtime/benchmark.pending')
    bst=get(b/'STATUS.json')
    cst=get(c/'STATUS.json')
    reasons={}
    def hold(idx,why):
        for i in idx: reasons.setdefault(i,[]).append(why)
    if pipeline.get('stage')!='done' or any('/R08/logs/' in l for l in locks):
        hold(IDS,'R08 '+str(pipeline.get('stage')))
    # R08-B is waiting for its exclusive B1; do not join if it has received an active lease.
    r08b_lease=get(b/'runtime/permit.json')
    if bst.get('state')!='COMPLETE' and (r08b_lease.get('exclusive') or bst.get('state')=='RUN'):
        hold(IDS,'R08-B active lease')
    if cst.get('state')!='COMPLETE' or any('/R08C_' in l for l in locks): hold(IDS,'R08-C')
    queues=queued()
    exclusive_block={q['gpu'] for q in queues}
    if breq and bst.get('state')!='COMPLETE':exclusive_block.add(7)
    sched=[s for s in ('squeue','qstat','bjobs','scontrol') if shutil.which(s)]
    if sched: hold(IDS,'scheduler needs review')
    psi={k:float(Path('/proc/pressure/'+k).read_text().split()[1].split('=')[1]) for k in ['cpu','io','memory']}
    avail=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/2**20
    disk=shutil.disk_usage(OUT).free/2**30
    if psi['io']>=5 or psi['memory']>=1 or psi['cpu']>=50 or avail<96 or disk<64: hold(IDS,'host pressure')
    devices=[]
    training=[]
    for i,node in enumerate(tree.findall('gpu')):
        check_proc(i)
        uid=node.findtext('uuid')
        assert uid==MAP[i]['visible']==egl_id(i) and 'A800' in node.findtext('product_name')
        mem=int(node.findtext('fb_memory_usage/used').split()[0])
        util=int(node.findtext('utilization/gpu_util').split()[0])
        ps=[(int(p.findtext('pid')),p.findtext('type')) for p in node.findall('processes/process_info')]
        free=int(node.findtext('fb_memory_usage/free').split()[0])
        if ps or mem>=512 or util:exclusive_block.add(i)
        if i not in reasons and free>=13312:training.append(i)
        if free<15360:hold([i],'B4 free <15 GiB')
        devices.append(dict(i=i,uuid=uid,egl=MAP[i]['egl'],pci=MAP[i]['pci'],MiB=mem,free_MiB=free,util=util,processes=ps))
    assert len(devices)==8
    return dict(utc=now(),R08=pipeline,R08B=bst.get('state'),R08B_pending=breq,R08C=cst.get('state'),
        locks=locks,queue_groups=queues,scheduler=sched,psi=psi,cpu_allowed=sorted(os.sched_getaffinity(0)),load=os.getloadavg(),
        available_GiB=avail,disk_GiB=disk,devices=devices,mode="shared",train_eligible=training,exclusive=[i for i in IDS if i not in reasons and i not in exclusive_block],excluded=reasons,eligible=[i for i in IDS if i not in reasons])
def update():
    try: res=resources()
    except Exception as e: res=dict(eligible=[],error=repr(e))
    task=get(LOG/'stage.json')
    group=task.get('group')
    live=get(LOG/f'train_{group}_live.json') if group else {}
    stage=task.get('stage','CPU_PREP_WAITING_GPU')
    row=dict(updated=now(),next_check=datetime.datetime.fromtimestamp(time.time()+1200,datetime.timezone.utc).isoformat(),
        supervisor=os.getpid(),stage=stage,resources=res,current_group=group,progress=task,
        evaluation=get(LOG/'eval_live.json'),anomaly=task.get('error',res.get('error')),
        cpu_checks=sorted(p.name for p in C.glob('*.json')),**{k:live.get(k) for k in
        ['epoch','step','loss_main','loss_future','valid_fraction','grad_lora','grad_head','lr_lora','lr_head','steps_s','peak_GiB','eta_s','checkpoint']})
    row['global_step']=row['step']
    row['completed_gates']=[f'G{i}' for i in range(5) if get(C/f'G{i}.json').get('status')=='PASS']
    row['committed_episodes']=sum(4 for p in (OUT/'recordings').glob('*/wave_*.json'))
    row['training']={m:get(LOG/f'train_{m}_live.json') for m in ('C','F')}
    row['training_topology']=get(OUT/'plans/manifest.json').get('train_gpus')
    row['calibrated_lambda']=get(C/'calibration.json').get('lambda')
    if stage=='COMPLETE':row['next_check']=None
    log(LOG/'monitor.jsonl',row)
    save(STATUS,row)
    print(row['updated'],stage,res.get('train_eligible',res['eligible']),row['anomaly'])
def main():
    guard=locked()
    last=None
    child=None
    prev_stage=None
    while True:
        f=RUN/'ready.json'
        if f.exists() and digest(f)!=last:
            ready=read(f)
            assert ready['identity']==ID and ready['controller']==digest(OUT/'src/control09.py')
            if child is None:
                last=digest(f)
                child=subprocess.Popen([sys.executable,'src/control09.py'],start_new_session=True,pass_fds=(guard.fileno(),))
        if child is not None and child.poll() is not None:
            stage=get(LOG/'stage.json')
            if child.returncode and stage.get('stage')!='BLOCKED':
                save(LOG/'stage.json',dict(stage='BLOCKED',error=f'controller rc={child.returncode}',prior=stage))
            update()
            if child.returncode==0 and stage.get('stage')=='COMPLETE': return
            child=None
        current=get(LOG/'stage.json').get('stage','CPU_PREP_WAITING_GPU')
        if current!=prev_stage or not STATUS.exists() or time.time()-STATUS.stat().st_mtime>=1185 or prev_stage is None:
            update()
            prev_stage=current or 'CPU_PREP_WAITING_GPU'
        time.sleep(10)
if __name__=='__main__':main()
