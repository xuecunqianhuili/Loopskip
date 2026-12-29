"""Query the whole physical device, including graphics, before and after nonblocking group admission."""
from base19 import *
import xml.etree.ElementTree as ET
import pwd
def live():
    rows=inventory()
    ref=read(B.parents[1]/'R13A/checks/devices.json')
    xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=15))
    nodes={a.findtext('uuid'):a for a in xml.findall('gpu')}
    for g,d in zip(rows,ref,strict=True):
        i=g['id'];u=g['uuid']
        assert i==d['id'] and u==d['uuid']
        a=nodes[u]
        assert a.findtext('pci/pci_bus_id')[-12:].lower()==d['pci']
        g['mode']=a.findtext('compute_mode');g['sm']=int(a.findtext('utilization/gpu_util').split()[0])
        g['processes']=[]
        for item in a.findall('processes/process_info'):
            p=int(item.findtext('pid'));cmd=proc(p)
            try:parent=int(Path(f'/proc/{p}/stat').read_text().rsplit(')',1)[1].split()[1])
            except OSError:parent=None
            label=next((x for x in ('R13B','R19A','R19B','R14C') if '/Agent/'+x in cmd),'external')
            try:user=pwd.getpwuid(Path(f'/proc/{p}').stat().st_uid).pw_name
            except (KeyError,OSError):user=None
            g['processes'].append(dict(user=user,pid=p,ppid=parent,kind=item.findtext('type'),memory=item.findtext('used_memory'),
              owner=label,encoding=any(tag in cmd for tag in ('ahead13','extra19','vae_encoder','train19.py ahead'))))
            if label=='R13B':g['r13']=p
        g['free_mib']=min(g['free_mib'],int(a.findtext('fb_memory_usage/free').split()[0]))
        g['idle']=idle(g)
    return rows
def idle(g,selfpid=None,floor=5200):
    return g['mode']=='Default' and not(g['r13'] or g['reserved']) and g['r19'] in (None,selfpid) and g['free_mib']>=floor and not any(z['owner'] in ('R19A','R13B','R19B') for z in g['processes'])
def peer():
    a=maybe(PEER/'v2/STATUS.json',{})
    try:
        if time.time()-datetime.datetime.fromisoformat(a['heartbeat']).timestamp()>1500:return 0,[]
        return min(2,int(a.get('demand',0) or 0)),a.get('gpu_uuids',[])
    except (KeyError,ValueError,TypeError):return 0,[]
def priority(rows,selfpid=None):
    demand,u=peer()
    taken=[g['id'] for g in rows if g['uuid'] in u or any(z['owner']=='R19A' and 'C' in z['kind'] for z in g['processes'])]
    free=[g['id'] for g in rows if idle(g,selfpid) and g['id'] not in taken]
    used=[g['id'] for g in rows if any(z['owner']=='R19B' for z in g['processes'])]
    n=len(free)+len(used)+len(taken)
    quota=min(demand,2 if n==8 or (n>=4 and used) else 1)
    extra=max(0,quota-len(taken))
    # Match reservations to measured headroom, even with mixed external loads.
    want=maybe(PEER/'v2/STATUS.json',{}).get('required_mib',{})
    sizes=sorted({v for v in want.values() if isinstance(v,(int,float))}) if isinstance(want,dict) else []
    rank=sorted(free,key=lambda i:(sum(rows[i]['free_mib']>=v for v in sizes),i),reverse=True)
    preferred=[i for i in rank if not sizes or rows[i]['free_mib']>=min(sizes)]
    reserved=taken+preferred[:extra]
    return [i for i in free if i not in reserved],reserved
def floor_mib(k,args=(),d=None):
    return {'train':10240,'text':14500 if '--resident' in args else 5700,'ahead':5200 if d=='robocasa_gr1' else 6144}.get(k,0)
@contextlib.contextmanager
def lease(request,floor):
    ids=[g['id'] for g in request]
    assert len(ids)==len(set(ids)) and all(0<=i<=7 for i in ids)
    with contextlib.ExitStack() as stack:
        fds=[]
        for uid in sorted(g['uuid'] for g in request):
            assert uid.startswith('GPU-') and '/' not in uid
            fh=stack.enter_context(locked(LOCKS/(uid+'.lock'),False))
            fds.append(fh.fileno())
        if ids:
            rows=live()
            _,reserved=priority(rows,os.getpid())
            for i,g in zip(ids,request):
                now=rows[i]
                if now['uuid']!=g['uuid'] or now['r19']!=os.getpid() or not idle(now,os.getpid(),floor) or i in reserved:
                    raise BlockingIOError(f'unavailable after lease {i}')
        yield tuple(fds)
