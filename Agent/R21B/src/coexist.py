"""Separate admission from continuing a resident R21B renderer. Read-only priority telemetry."""
def reservations(s):
    jobs=s.get('jobs',{})
    model={int(v['pid']) for v in jobs.values() if v['kind']=='model'}
    w=set(v.get('pid') for v in jobs.values())
    egl=max([2600,s.get('egl_peak',0)+300,*s.get('egl_classes',[])])
    rows={};lanes=0
    for i,card in s['gpus'].items():
        mem=card['ours'];charge=0
        for v in jobs.values():
            if int(i) not in v.get('devices',[v.get('device')]):continue
            used=mem.get(str(v['pid']),[0])[0]
            high=v.get('device_peaks',{}).get(i,v.get('peak',0))
            limit=v.get('device_costs',{}).get(i,v.get('cost',0))
            charge+=max(0,max(high+256,limit)-used)
        for pid,(used,pp) in mem.items():
            if int(pid) in w:continue
            if pp in model:lanes+=1
            charge+=max(0,egl-used)
        rows[i]=charge
    missing=max(0,s.get('active_lanes',0)-lanes)
    return {i:v+missing*egl for i,v in rows.items()}

def continuing(d,n):
    if d.get('reserved'):return 'priority reservation'
    if d['free']<max(3000,d.get('r22_extra',0)+2400):return 'live free memory'
    if not d.get('r22') or d['safe']>=350:return ''
    # Reserve all pending priority allocations, the full peak of the resident
    # graphics clients again and 2600 MiB on top of the peer leases. A low
    # *admission* value alone is insufficient evidence to end an existing wave.
    if 'priority_pending' not in d:return 'no detailed lease sample'
    if d['current_usable']<0:return 'priority pressure'
    if d['free']<d['r22_extra']+d['priority_pending']+1350*n+2600:return 'pending growth'
    return ''
