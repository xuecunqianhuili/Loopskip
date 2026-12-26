"""One domain lease. No coupling between data-download, model gates and simulator availability."""
from resources13 import *
from pack13 import packet_file,packet_positions,gate_batches,promptmap
import traceback,numpy as np

def running(name):
    try:
        with locked(R/(name+'.lock'),False):return False
    except BlockingIOError:return True
def spawn(label,cmd):
    logfile=D/'logs'/f'{label}-{time.time_ns()}.log'
    with logfile.open('x') as f:
        proc=subprocess.Popen(list(map(str,cmd)),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=D)
    print(stamp(),label,proc.pid,logfile,flush=True)
    return proc
def deploy():
    if (C/'merge.json').exists():
        check=read(C/'merge.json')
        require(check['status']=='PASS' and check['step']==END and check['sha256']==sha(D/'weights/F10850_merged.pt') and check['stats_sha256']==sha(D/'weights/dataset_stats.json'),'missing deployment')
        return True
    require(maybe(CK/'latest.json',{}).get('step')==END,'endpoint not reached')
    subprocess.run([sys.executable,S/'export13.py','merge'],check=True)
    while not (R/'stop').exists():
        with acquire(14200) as dev:
            if dev:
                if not runjob('compare',dev,[S/'export13.py','compare']) and not runjob('clean',dev,[S/'export13.py','clean']):return True
        time.sleep(80)
    return False
def evaluate():
    if (R/'stop').exists():return
    event('EVAL',step=END,blocker=None)
    rc=subprocess.call([sys.executable,OUT/'shared/eval/run.py','eval'])
    if rc==75:return
    if rc==65:
        event('BLOCKED',blocker='UNSTABLE native evaluation gate',evidence=maybe(R/'eval.json'));return
    res=read(R/'eval.json')
    require(rc==0 and res['stage']=='COMPLETE' and res['episodes']==(10000 if TWIN else 1200),'evaluation incomplete')
    subprocess.run([sys.executable,OUT/'shared/eval/run.py','verify'],check=True)
    event('DONE',step=END,eval_report=res['report'],blocker=None)
def text_missing(k):
    ids=promptmap()[packet_positions(k)]
    need=int(np.load(P/'text_offsets.npy',mmap_mode='r')[ids].max()//128)+1
    return need>maybe(R/'text.json',{}).get('written',0)
def fill_text():
    try:
        with locked(R/'feed.lock',False):return supply()
    except BlockingIOError:return False
def supply(side=False):
    if side and (R/'release').exists():return False
    n=sync()
    total=(read(P/'text.json')['size']+127)//128
    if n>=total:return False
    with acquire(5400) as dev:
        if not dev:return False
        args=[S/'text13.py',min(n+(128 if side else 32),total)]
        if dev[0]['free_mib']>=16500:args.append('resident')
        return runjob('textfeed' if side else 'text',dev,args)==0
def configuration():
    record=maybe(C/'preflight.json',{})
    ident=record.get('identity') or maybe(C/'calibration.json',{}).get('topology')
    if ident:
        peak=max([g['reserved_mib'] for g in record.get('gpus',[])]+[0])
        return ident['world'],ident['micro'],int(ident['recompute']),max(measured_floor(),peak+3500)
    return 0,0,0,13400
def prepare():
    if (not (P/'index.json').exists() or not (C/'g0_data.json').exists()) and not running('prepare'):
        children['data']=spawn('data',['bash',D/'src/prepare.sh'])
    while not (P/'index.json').exists() or not (P/'prompt_id.npy').exists():
        if 'data' in children and children['data'].poll() is not None:raise RuntimeError('missing index')
        time.sleep(15)
    subprocess.run([sys.executable,S/'plan13.py'],check=True)
    if not (P/'text.json').exists():subprocess.run([sys.executable,S/'pack13.py','text'],check=True)
    while not (C/'g0_data.json').exists() and not running('decode'):
        if 'data' in children and children['data'].poll() is not None:raise RuntimeError('data audit incomplete')
        if (R/'stop').exists():return False
        time.sleep(20)
    sync()
    for label,script in [('decode','pack13.py'),('prep','resources13.py')]:
        if running(label) or (label=='prep' and (R/'prepared.json').exists()):continue
        cmd=[sys.executable,S/script]
        if label=='decode':cmd=['nice','-n','5',*cmd]
        children[label]=spawn(label,cmd)
    while not (R/'stop').exists():
        for name,proc in children.items():
            if proc.poll() not in [None,0]:raise RuntimeError(f'{name} exit {proc.returncode} PID {proc.pid}')
        if (C/'g0_data.json').is_file() and (R/'prepared.json').is_file():
            require(read(C/'g0_data.json')['passed'],'data checks unsuccessful')
            return True
        if not (R/'prepared.json').exists() and not running('prep') and 'prep' not in children:
            raise RuntimeError('preparation controller stopped, see logs/prep*')
        if not running('decode') and not (R/'prepared.json').exists() and 'decode' not in children:
            raise RuntimeError('decoder stopped, see logs/decode*')
        time.sleep(20)
    return False
def training():
    maximum=8; smaller=0
    while not (R/'stop').exists():
        step=maybe(CK/'latest.json',{}).get('step',0)
        if step==END:return True
        if not step and maybe(R/'stage.json',{}).get('stage')!='GATES':event('GATES',step=0,blocker=None)
        if (C/'G4.json').exists() and text_missing(step):
            if not fill_text():time.sleep(75)
            continue
        if not packet_file(step).with_suffix('.json').exists():
            if not running('decode'):raise RuntimeError('packet decoder stopped')
            time.sleep(15);continue
        world,m,recompute,minimum=configuration()
        minimum=max(minimum,maybe(R/'oom_guard.json',{}).get('min_mib',0))
        other=OUT/('robocasa_gr1' if TWIN else 'robotwin')
        peer=maybe(other/'run/stage.json',{}).get('stage')
        maximum=world or (2 if peer in ('DATA_PREP','GATES','TRAINING') else 4)
        if TWIN and not world and (other/'run/training_wait').exists() and peer=='GATES':
            time.sleep(35);continue
        # Only rank zero can hold the VAE. The other rank peaks at 5148 MiB on each of the verified Twin runs.
        threshold=9000 if TWIN and step>0 and world==2 and not (R/'oom_guard.json').exists() else minimum
        write(R/'training_wait',dict(beijing=stamp(),world=world,free_mib=minimum,secondary_min=threshold))
        previous=maybe(C/'preflight.json',{}).get('gpus',[])
        by_uuid={v['uuid']:v['id'] for v in cuda_query()}
        preferred=[by_uuid.get(g['uuid'],-1) for g in previous]
        if preferred and any(k<0 for k in preferred):preferred=[]
        eligible={g['id'] for g in cuda_query() if g['free_mib']>=minimum and not g['r14c']}
        use=preferred if preferred and set(preferred)<=eligible and not (R/'retry_devices').exists() else None
        with acquire(threshold,maximum,use) as dev:
            if dev and dev[0]['free_mib']>=minimum and (not world or len(dev)==world):
                (R/'training_wait').unlink(missing_ok=True)
                (R/'retry_devices').unlink(missing_ok=True)
                low=min(g['free_mib'] for g in dev)
                if not m:
                    m=smaller or (16 if low>=25000 else 8 if low>=17000 else 4)
                    recompute=int(low<(24000 if TWIN else 20000) or bool(smaller))
                print(stamp(),'resources',public(dev),'micro',m,'recompute',recompute)
                rc=0
                if not (C/'preflight.json').exists():
                    rc=runjob('gates',dev,[S/'gates13.py','gates',m,recompute],ddp=True)
                if rc==76:
                    require(not (C/'calibration.json').exists() and m>1,'OOM after calibration or micro=1')
                    smaller=m//2
                if not rc:
                    frozen=read(C/'preflight.json')['identity']
                    require(frozen['world']==len(dev) and frozen['micro']==m,'changed layout')
                    recompute=int(frozen['recompute'])
                if not rc and not (C/'G4.json').exists():
                    for phase in ('all','first','second'):
                        rc=runjob('g4',dev,[S/'gates13.py',phase,m,recompute],ddp=True)
                        if rc:break
                if rc==76 and (C/'preflight.json').exists():
                    prior=maybe(R/'oom_guard.json',{})
                    write(R/'oom_guard.json',dict(min_mib=max(minimum+2000,low+1500),attempt=prior.get('attempt',0)+1,job=read(R/'job.json')))
                    require(low<74000,'G4 memory exhausted with near-full card')
                if not rc:
                    rc=runjob('train',dev,[S/'train13.py',m,recompute],ddp=True)
                    if not rc:
                        require(read(CK/'latest.json')['step']==END,'training ended early')
                        return True
                    require(rc==75,'OOM in formal trajectory')
        if use:(R/'retry_devices').touch()
        if TWIN and not (R/'stop').exists() and text_missing(min(step+16,END-1)) and fill_text():continue
        time.sleep(80)
    return False
children={}
def execute(mode):
    if (CK/'latest.json').exists():subprocess.run([sys.executable,S/'recover13.py'],check=True)
    if mode in ('resume','train','prepare'):
        if not (C/'inspect.ok').exists():subprocess.run(['bash',S/'inspect.sh',BENCH],check=True)
        if not (OUT/'shared/checks/inspect.ok').exists():subprocess.run(['bash',S/'inspect.sh','shared'],check=True)
        if maybe(CK/'latest.json',{}).get('step')!=END:
            if not (C/'G4.json').exists():event('DATA_PREP',step=0,blocker=None)
            if not prepare() or mode=='prepare':return
            if TWIN and not running('textfeed'):spawn('textfeed',[sys.executable,S/'textfeed13.py'])
            if not training() or mode=='train':return
        elif mode in ('prepare','train'):return
    if mode in ('merge','eval','resume'):
        if not deploy() or mode=='merge':return
        evaluate()

if __name__=='__main__':
    try:
        with locked(R/'super.lock',False):
            (R/'super.pid').write_text(str(os.getpid()))
            (R/'stop').unlink(missing_ok=True)
            print(stamp(),os.getpid(),sys.argv)
            try:execute(sys.argv[1])
            except BaseException as exc:
                traceback.print_exc()
                event('BLOCKED',blocker=str(exc),diagnostic=str(R/'job.json'));raise
            finally:(R/'training_wait').unlink(missing_ok=True)
    except BlockingIOError:print('existing domain process owns lock',R)
