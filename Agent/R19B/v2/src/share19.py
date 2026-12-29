"""Physical-card headroom. Shared admission and public B-only heartbeat."""
from base19 import *
SHARED=LOCKS
def peer():
    try:
        path=SHARED/'A.json'
        if path.is_file() and time.time()-path.stat().st_mtime<180:
            doc=read(path)
            if doc.get('share_ready') is True and doc.get('owner')=='A' and doc.get('domain')=='robocasa_gr1' and doc.get('policy')=='memory_shared_v1' and doc.get('expires',0)>time.time():return doc
    except (OSError,ValueError):pass
    return {}
def declared_mib(a,obj):
    """Accept an A budget only for this live supervisor, birth, worker, and GPU."""
    d=obj['device']
    items=[v for v in a.get('jobs',[]) if v.get('supervisor')==obj['pid']
           and v.get('uuid')==d['uuid'] and v.get('id')==d['id']]
    if len(items)!=1:return
    v=items[0]
    if (str(v.get('birth'))!=str(obj['birth']) or v.get('domain')!='robocasa_gr1' or
        v.get('pid')!=obj.get('worker_pid') or v.get('kind')!=obj['job']['stage']):return
    if not all(type(v.get(k)) is int and v[k]>=0 for k in ('used_mib','extra_mib','budget_mib')):return
    if v['budget_mib']>0 and v['budget_mib']==v['used_mib']+v['extra_mib']:return v['budget_mib']

def charge(rows):
    a=peer()
    for g in rows:g.update(peer_extra_mib=0,peer_peaks=[])
    for path in (PEER/'v2/control/running').glob('robocasa_gr1-*.json'):
        try:
            obj=read(path)
            pid=obj['pid'];tick=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
            if str(obj['birth'])!=tick:continue
            d=obj['device'];g=rows[d['id']]
            if d['uuid']!=g['uuid']:raise RuntimeError('physical UUID changed')
            job=obj['job'];role=job['stage'];extra=max(0,len(job.get('items',[]))-1)
            declared=declared_mib(a,obj)
            if declared is None:
                base=PEER/'v2'
                cwd=Path('/proc',str(pid),'cwd').resolve()
                fresh=cwd==base/'gr1_fresh'
                if fresh:base=cwd
                if role=='text':need=16200
                elif fresh and job.get('remote'):need=10000+2300*extra
                elif role=='placement':need=21000
                elif job.get('resident'):need=19200+2750*extra
                elif role=='gate':need=11300
                else:need=12200+2700*extra
                feedback=maybe(base/'control/pressure'/(d['uuid']+'.json'),{})
                if feedback.get('expires',0)>time.time():need+=feedback.get('extra_mib',0)
            root={pid,obj.get('worker_pid')}-{None}
            for _ in range(3):
                root.update(x['pid'] for x in g['processes'] if x['ppid'] in root)
            used=sum(int(x['memory'].split()[0]) for x in g['processes'] if x['pid'] in root and x['memory'].split()[0].isdigit())
            measured=int(obj.get('peak_mib',0))
            budget=max(measured,used,declared if declared is not None else need-3000)
            g['peer_extra_mib']+=max(0,budget-used)
            g['peer_peaks'].append(dict(pid=pid,used_mib=used,peak_mib=measured,budget_mib=budget,
                                         source='A.json' if declared is not None else 'fallback'))
        except (FileNotFoundError,ProcessLookupError):pass
    for g in rows:
        u=g['uuid']
        other=a.get('gpus',{}).get(u,{})
        # All of A's workers accounted for by fresh NVML bytes. Do not add
        # a stale free-to-peak delta on top of a process that has since grown.
        live={r['pid'] for r in g['peer_peaks'] if r['source']=='A.json'}
        if (live and live==set(other.get('supervisors',[])) and len(live)==len(g['peer_peaks'])
            and sum(r['budget_mib'] for r in g['peer_peaks'])>=other.get('budget_mib',0)):continue
        if other.get('uuid')==u and other.get('id')==g['id']:
            g['peer_extra_mib']=max(g['peer_extra_mib'],int(other.get('extra_mib',0)))
        head=a.get('uncommitted_mib',{})
        if isinstance(head,dict) and isinstance(head.get(u),int):
            g['peer_extra_mib']=max(g['peer_extra_mib'],head[u])
    return rows
def public(rows,jobs,launching,need):
    active=list(jobs)
    a=peer()
    extra={};pressure={};cards={};now=time.time()
    for g in rows:
        u=g['uuid'];i=g['id']
        roles=g['roles']
        used=sum(x['used_mib'] for x in roles)
        uncharged=max(0,g['free_mib']-g.get('peer_extra_mib',0)-g['available_mib'])
        extra[u]=uncharged
        # All current B jobs are movable only at durable boundaries. Their memory is
        # added back solely for the proposed next topology, never for live admission.
        after=g['free_mib']-g.get('peer_extra_mib',0)+used
        missing=max(0,need-after)
        if missing and g.get('peer_peaks') and need:
            pressure[u]=dict(id=i,uuid=u,free_mib=g['free_mib'],shortfall_mib=missing,
               required_mib=need,required_free_mib=need+g['peer_extra_mib']-used,
               current_B_mib=used,peer_extra_mib=g['peer_extra_mib'],reason='GR1 8-rank admission after checkpoint')
        gap=2100-g['available_mib']
        if roles and g.get('peer_peaks') and gap>pressure.get(u,{}).get('shortfall_mib',0):
            pressure[u]=dict(id=i,uuid=u,free_mib=g['free_mib'],shortfall_mib=gap,
               required_mib=2100,required_free_mib=g['free_mib']+gap,current_B_mib=used,
               peer_extra_mib=g['peer_extra_mib'],B_extra_mib=uncharged,
               physical_shortfall_mib=max(0,2100-g['free_mib']),
               reason='GR1 projected headroom after both published peaks, no eviction')
        cards[u]=dict(id=i,uuid=u,extra_mib=uncharged,budget_mib=used+uncharged,exclusive=False,free_mib=g['free_mib'],peak_mib=used+uncharged,used_mib=used,
            uncommitted_mib=uncharged,after_boundary_mib=after,roles=roles,peer_extra_mib=g['peer_extra_mib'])
    from resource19 import floor_mib,own_mib
    reservations=[]
    for j in active+list(launching):
        if not j.get('devices'):continue
        for item in j['devices']:
            g=rows[item['id']]
            used=own_mib(g,j) if j.get('pid') else 0
            budget=max(used,j.get('peak_mib',0),j.get('limit_mib',0),floor_mib(j['kind'],j.get('args',()),j['domain'])-2100)
            reservations.append(dict(**item,domain=j['domain'],kind=j['kind'],job=j.get('job','launch-'+str(j['supervisor'])),
                  supervisor=j['supervisor'],pid=j.get('pid'),exclusive=False,budget_mib=budget,used_mib=used,extra_mib=budget-used))
    evidence=dict(version=1,jobs=reservations,reserve_mib=2100,owner='B',controller=os.getppid(),time=stamp(),heartbeat=stamp(),unix=now,
        expires=now+180,share_ready=True,peer_share_ready=a.get('share_ready') is True,
        domain='robocasa_gr1',policy='memory_shared_v1',target_world=8 if need else None,
        gpu_uuids=[u for u,x in cards.items() if x['roles']],gpus=cards,
        pressure=pressure,requests=list(pressure.values()),uncommitted_mib=extra,
        active=[{k:j.get(k) for k in ('domain','pid','supervisor','kind','devices','job','peak_mib','limit_mib','heartbeat')}
                for j in active if j.get('devices')],launching=launching)
    with locked(SHARED/'admission.lock'):
        assert not (SHARED/'B.json').is_symlink()
        write(SHARED/'B.json',evidence)
        write(CONTROL/'B.json',evidence)
    return evidence
@contextlib.contextmanager
def admission(dev):
    # In legacy mode a long UUID read lease would block the peer's own shared reader.
    # Both parties serialize the admission and declare any uncharged memory in their ledgers.
    with contextlib.ExitStack() as stack:
        with locked(SHARED/'admission.lock'):
            for item in sorted(dev,key=lambda z:z['uuid']):
                path=SHARED/(item['uuid']+'.lock')
                if path.is_symlink():raise RuntimeError('invalid UUID lock path')
                fd=stack.enter_context(path.open('a+'))
                fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
            yield
