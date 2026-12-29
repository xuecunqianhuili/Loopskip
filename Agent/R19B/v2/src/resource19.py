"""Memory-based sharing. Identity, process labels and external locks are diagnostic only."""
from base19 import *
import xml.etree.ElementTree as ET
import pwd
def live():
    from telemetry19 import fast
    from share19 import charge
    try:
        rows=fast()
    except (OSError,AttributeError):
        return xml_live()
    return charge(rows)
def xml_live():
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
        g['mem_util']=int(a.findtext('utilization/memory_util').split()[0])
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
    from share19 import charge
    return charge(rows)
def floor_mib(k,args=(),d=None):
    # Two 7-way runs peaked at 6502 MiB incl. CUDA. Round peak+2100
    # up to a whole 256 MiB allocation. The leader has a separate admission.
    if k=='train' and '--world8' in args and d=='robocasa_gr1':return 8704
    if k=='fill':return floor_mib('ahead',args,d)+2048
    return {'train':10100,'text':14500 if '--resident' in args else 5700,'ahead':5200 if d=='robocasa_gr1' else 6144}.get(k,0)
POLICY='memory_shared_v1'
def idle(g,selfpid=None,floor=5200):
    return g['mode']=='Default' and g['free_mib']>=floor
def ours(proc_info,job):
    return proc_info.get('pid')==job['pid'] or proc_info.get('ppid')==job['pid']
def own_mib(g,job):
    return sum(int(z['memory'].split()[0]) for z in g['processes'] if ours(z,job) and z['memory'].split()[0].isdigit())
def capacity(rows,active):
    """Only reserve the part of each live B peak not yet charged by NVML."""
    for g in rows:
        g.update(available_mib=g['free_mib']-g.get('peer_extra_mib',0),roles=[],extra_mib=0)
    for j in active:
        for rank,dev in enumerate(j.get('devices',[])):
            g=rows[dev['id']]
            assert g['uuid']==dev['uuid']
            used=own_mib(g,j)
            peak=max(floor_mib(j['kind'],j.get('args',()),j['domain'])-2100,j.get('peak_mib',0),j.get('limit_mib',0))
            extra=max(0,peak-used)
            g['extra_mib']+=extra
            g['available_mib']-=extra
            micro_count=0
            if j['kind']=='train':
                from flex19 import compute_shards
                lo,hi=compute_shards(len(j['devices']))[rank]
                micro_count=(hi-lo)//8
            g['roles'].append(dict(domain=j['domain'],kind=j['kind'],pid=j['pid'],used_mib=used,rank=rank,micros=micro_count))
    return rows
def candidates(rows,d,k,args=(),floor=None):
    need=floor if floor is not None else floor_mib(k,args,d)
    def score(g):
        # Spread compute over the physical fabric, but allow colocated jobs when capacity permits.
        train=sum(r['kind']=='train' for r in g['roles'])
        live=sum(r['kind'] in ('text','ahead','fill') for r in g['roles'])
        count=max([r.get('micros',0) for r in g['roles']]+[0])
        if k=='ahead':
            # A nonuniform world assigns at least as much compute to rank zero.
            repeated=sum(r.get('rank')==0 for r in g['roles'] if r['kind']=='train')
            return (live*2+train,count,repeated,g['sm']//20,-g['available_mib'],g['id'])
        if k=='fill':
            same=sum(r['domain']==d for r in g['roles'])
            return (live*2+train,count,same,g['sm']//20,-g['available_mib'],g['id'])
        return (train*2+live if k=='train' else live*2+train,g['sm']//20,-g['available_mib'],g['id'])
    return [g['id'] for g in sorted(rows,key=score) if g['mode']=='Default' and g['available_mib']>=need]
def spend(rows,d,k,args,dev):
    for item in dev:
        g=rows[item['id']]
        g['roles'].append(dict(domain=d,kind=k,pid=None,used_mib=0))
        g['available_mib']-=floor_mib(k,args,d)-2100
def recheck(dev,d,k,args):
    assert len(set(g['uuid'] for g in dev))==len(dev)==len(set(g['id'] for g in dev))
    rows=live()
    jobs=[]
    for p in CONTROL.glob('*.active'):
        try:
            j=read(p)
            if owner(p.with_suffix('.lock'),held()) or str(B) in proc(j['pid']):jobs.append(j)
        except FileNotFoundError:continue
    capacity(rows,jobs)
    allowed=candidates(rows,d,k,args)
    if '--world8' in args:
        assert d=='robocasa_gr1' and k=='train' and len(dev)==8
        if rows[dev[0]['id']]['available_mib']<floor_mib('train'):raise BlockingIOError('leader headroom')
    for item in dev:
        i=item['id']
        if i not in allowed or rows[i]['uuid']!=item['uuid']:
            raise BlockingIOError('changed GPU capacity: '+str(i))
    return {g['uuid']:rows[g['id']]['available_mib'] for g in dev}
def pressure(g,job,count):
    # A transient allocator spike should not trigger a replay. Never act on identity.
    free=g['free_mib']
    return free<640 or (free<1750 and count>=3)
