from base19 import *
import fcntl,re,contextlib
def query(cmd):
    return subprocess.check_output(cmd,text=True,timeout=15)
def snapshot():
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
        for proc in node.findall('processes/process_info'):
            pid=int(proc.findtext('pid'))
            path=Path('/proc')/str(pid)
            try:
                cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                parent=int((path/'stat').read_text().rsplit(')',1)[1].split()[1])
            except OSError:cmd='';parent=None
            owner=next((x for x in ('R13B','R13A','R19B','R19A') if '/Agent/'+x in cmd),'external')
            d['jobs'].append(dict(pid=pid,ppid=parent,kind=proc.findtext('type'),memory=proc.findtext('used_memory'),owner=owner,
                                  vae_encoder=bool(re.search(r'(vae.*encod|ahead\.py|ahead\.sh)',cmd,re.I)),exe=proc.findtext('process_name')))
    locks=query(['lslocks','-n','-o','PID,PATH','--notruncate'])
    res=maybe(A.parent/'R14C/STATUS.json')
    reserved=res.get('owners',{}) if res.get('deadline','')>now() and not res.get('accepted') else {}
    tw=maybe(TW/'run/eval.json')
    if tw.get('phase')=='GATES' and tw.get('stage') in ('WAITING','RUNNING') and Path('/proc',str(tw.get('pid'))).exists():
        primary=tw.get('primary') or {}
        for row in (primary,primary.get('renderer') or {}):
            if 'id' in row:reserved[str(row['id'])]='R13 qualification'
    for d in info:
        d['reserved']=reserved.get(str(d['id']))
        for line in locks.splitlines():
            if line.endswith(('/gpu'+str(d['id'])+'.lock','/'+d['uuid']+'.lock')):d['locks'].append(line.strip())
        d['idle']=not d['reserved'] and not d['jobs'] and not d['locks'] and d['used_mib']<256 and d['util']==0
    return info
@contextlib.contextmanager
def lease(devices):
    with contextlib.ExitStack() as stack:
        files=[]
        for uuid in sorted({d['uuid'] for d in devices}):
            f=stack.enter_context((A/'control/gpu_locks'/(uuid+'.lock')).open('a'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            files.append(f.fileno())
        refreshed=snapshot()
        for dev in devices:
            d=refreshed[dev['id']]
            other=[l for l in d['locks'] if l.split()[0]!=str(os.getpid()) or not l.endswith(d['uuid']+'.lock')]
            if d['uuid']!=dev['uuid'] or d['jobs'] or d['reserved'] or other or d['used_mib']>=256 or d['util']:raise BlockingIOError('device occupied')
        yield tuple(files)
if __name__=='__main__':
    g=snapshot()
    write(A/'control/resources.json',dict(time=now(),devices=g))
    print([(d['id'],d['free_mib'],len(d['jobs']),d['locks']) for d in g])
