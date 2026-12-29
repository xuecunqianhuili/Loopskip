"""Query the whole physical device, including graphics, before and after nonblocking group admission."""
from base19 import *
import xml.etree.ElementTree as ET
def live():
    rows=inventory()
    ref=read(B.parent/'R13A/checks/devices.json')
    xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=15))
    nodes={a.findtext('uuid'):a for a in xml.findall('gpu')}
    for g,d in zip(rows,ref,strict=True):
        i=g['id'];u=g['uuid']
        assert i==d['id'] and u==d['uuid']
        a=nodes[u]
        assert a.findtext('pci/pci_bus_id')[-12:].lower()==d['pci']
        g['sm']=int(a.findtext('utilization/gpu_util').split()[0])
        g['processes']=[]
        for item in a.findall('processes/process_info'):
            p=int(item.findtext('pid'));cmd=proc(p)
            try:parent=int(Path(f'/proc/{p}/stat').read_text().rsplit(')',1)[1].split()[1])
            except OSError:parent=None
            label=next((x for x in ('R13B','R19A','R19B','R14C') if '/Agent/'+x in cmd),'external')
            g['processes'].append(dict(pid=p,ppid=parent,kind=item.findtext('type'),memory=item.findtext('used_memory'),
              owner=label,encoding=any(tag in cmd for tag in ('ahead13','extra19','vae_encoder','train19.py ahead'))))
            if label=='R13B':g['r13']=p
        g['idle']=idle(g)
    return rows
def idle(g,selfpid=None):
    return not(g['jobs'] or g['processes'] or g['sm'] or g['r13'] or g['reserved']) and g['r19'] in (None,selfpid) and g['used_mib']<256
def peer_need():
    a=maybe(PEER/'STATUS.json',{})
    if not a:return 0
    try:
        if time.time()-datetime.datetime.fromisoformat(a['heartbeat']).timestamp()>1500:return 0
        return max(0,int(a.get('demand',0) or 0))
    except (KeyError,ValueError,TypeError):return 2
def priority(rows):
    free=[g['id'] for g in rows if g['idle']]
    r13={g['id'] for g in rows if g['r13']}
    demand=peer_need()
    if len(r13)==5:
        order=sorted(set(range(8))-r13)
        reserved=order[-1:] if demand else []
    else:reserved=[6,7] if demand else []
    return [i for i in free if i not in reserved],reserved
@contextlib.contextmanager
def lease(request):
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
            _,reserved=priority(rows)
            for i,g in zip(ids,request):
                now=rows[i]
                if now['uuid']!=g['uuid'] or now['r19']!=os.getpid() or not idle(now,os.getpid()) or i in reserved:
                    raise BlockingIOError(f'unavailable after lease {i}')
        yield tuple(fds)
