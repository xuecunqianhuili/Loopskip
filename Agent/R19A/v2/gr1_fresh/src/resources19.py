from sharing19 import shared_candidate,sharing_reason
from pairlease19 import role,joinable
from base19 import *
import fcntl,re,contextlib,pwd
LOCKS=V1/'control/gpu_locks'
BFILE=AGENT/'R19B/v2/STATUS.json'
def query(cmd):
    return subprocess.check_output(cmd,text=True,timeout=15)
def reference_snapshot():
    info=read(R13/'checks/devices.json')
    gpu=query(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'])
    for line in gpu.splitlines():
        i,u,p,f,m,v=line.split(', ')
        d=info[int(i)]
        check(d['id']==int(i) and d['uuid']==u and d['pci']==p.lower()[-12:],'GPU UUID/PCI change')
        d.update(free_mib=int(f),used_mib=int(m),util=int(v),jobs=[],locks=[])
    xml=query(['nvidia-smi','-q','-x'])
    import xml.etree.ElementTree as ET
    for node in ET.fromstring(xml).findall('gpu'):
        d=next(x for x in info if x['uuid']==node.findtext('uuid'))
        d['mode']=node.findtext('compute_mode')
        for proc in node.findall('processes/process_info'):
            pid=int(proc.findtext('pid'))
            path=Path('/proc')/str(pid)
            try:
                cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                parent=int((path/'stat').read_text().rsplit(')',1)[1].split()[1])
            except OSError:cmd='';parent=None
            try:cwd=os.readlink(path/'cwd')
            except OSError:cwd=''
            try:user=pwd.getpwuid(path.stat().st_uid).pw_name
            except (OSError,KeyError):user='?'
            owner=next((x for x in ('R19B','R19A','R13B','R13A') if '/Agent/'+x in cwd or '/Agent/'+x in cmd),'external')
            d['jobs'].append(dict(pid=pid,user=user,cmd=cmd[:190],cwd=cwd,ppid=parent,kind=proc.findtext('type'),memory=proc.findtext('used_memory'),owner=owner,
                                  vae_encoder=bool(re.search(r'(vae.*encod|ahead\.py|ahead\.sh)',cmd,re.I)),exe=proc.findtext('process_name')))
    return reservations(info)

def snapshot():
    from devices19 import inventory
    return reservations(inventory())

def reservations(info):
    locks=query(['lslocks','-n','-o','PID,PATH','--notruncate'])
    res=maybe(AGENT/'R14C/STATUS.json')
    reserved=res.get('owners',{}) if res.get('deadline','')>now() and not res.get('accepted') else {}
    peer=maybe(BFILE)
    heartbeat=peer.get('heartbeat') or peer.get('time')
    try:fresh=time.time()-dt.datetime.fromisoformat(heartbeat).timestamp()<1500
    except (TypeError,ValueError):fresh=False
    allocated=set(peer.get('gpu_uuids') or peer.get('used_uuids') or []) if fresh else set()
    if fresh:
        allocated.update(g['uuid'] for planned in peer.get('allocation',{}).get('launching',[]) for g in planned['devices'])
    for f in (BFILE.parent/'control').glob('*.active'):
        try:allocated.update(z['uuid'] for z in read(f).get('devices',[]))
        except FileNotFoundError:pass
    for d in info:
        d['reserved']='R19B' if d['uuid'] in allocated else reserved.get(str(d['id']))
        for line in locks.splitlines():
            if line.endswith(('/gpu'+str(d['id'])+'.lock','/'+d['uuid']+'.lock')):d['locks'].append(line.strip())
        d['idle']=not d['reserved'] and not d['jobs'] and not d['locks'] and d['used_mib']<256 and d['util']==0
    return info
@contextlib.contextmanager
def lease(devices,job):
    with contextlib.ExitStack() as stack:
        files=[]
        for uuid in sorted({d['uuid'] for d in devices}):
            f=stack.enter_context((LOCKS/(uuid+'.lock')).open('a'))
            shared=job.get('with_B') or role(job) is not None
            fcntl.flock(f,(fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|fcntl.LOCK_NB)
            files.append(f.fileno())
        refreshed=snapshot()
        for dev in devices:
            d=refreshed[dev['id']]
            other=[l for l in d['locks'] if l.split()[0]!=str(os.getpid()) or not l.endswith(d['uuid']+'.lock')]
            if d['uuid']!=dev['uuid'] or not eligible(d,job,True):raise BlockingIOError('device occupied')
        yield tuple(files)

from pressure19 import minimum as memory, required, cooled
def eligible(dev,j,holding=False):
    import admission19
    import external19
    if j['stage'] in ('text','textbench','score'):
        dev=dict(dev,free_mib=dev['free_mib']-external19.reserve(dev))
    try:pending=admission19.pending_extra(dev)
    except ValueError:return False
    if pending:
        if j['stage']=='timing':return False
        dev=dict(dev,free_mib=dev['free_mib']-pending)
    uid=dev['uuid']
    other=[s for s in dev['locks'] if not (holding and s.split()[0]==str(os.getpid()) and s.endswith(uid+'.lock'))]
    if dev.get('mode')!='Default':return False
    if j.get('with_A') or (not holding and (other or any(x['owner']=='R19A' for x in dev['jobs']))):
        return joinable(dev,j,holding)
    if j.get('with_B') or (not holding and (dev['reserved']=='R19B' or any(x['owner']=='R19B' for x in dev['jobs']))):
        return shared_candidate(dev,j,holding)
    if other or dev.get('reserved') or any(k['owner']!='external' for k in dev['jobs']):return False
    if j['domain']=='robocasa_gr1' and dev['id']==2:return False
    if j['stage']=='timing' and (dev['jobs'] or dev['used_mib']>=256 or dev['util']):return False
    return cooled(dev) and dev['free_mib']>=required(j,dev)
