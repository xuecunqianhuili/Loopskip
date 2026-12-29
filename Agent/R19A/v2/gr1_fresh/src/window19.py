"""Sliding throughput in committed, uniquely signed episodes. Does not start work."""
import collections,statistics,datetime,os,sys
from base19 import *
import tune19
G=tune19.G
def active_sims(pid):
    count=0
    if not pid:return 0
    for path in Path('/proc',str(pid),'task').glob('*/children'):
        try:ids=path.read_text().split()
        except OSError:continue
        for q in ids:
            try:
                cmd=Path('/proc',q,'cmdline').read_bytes()
                count+=b'/simfast19.py\x00' in cmd
            except OSError:continue
    return count
def render(st, t, interval=1200):
    begin=t-interval
    indices=tune19.indexes()
    rows=[x for x in indices if begin<x['finished_s']<=t]
    counted=[x for x in indices if x['finished_s']<=t]
    rate=tune19.rate(indices,begin,t)
    doc=maybe(A/'control/adaptive.json')
    stat=doc.get('devices',{})
    last=st.get('resources',{}).get(G,{})
    peer=maybe(AGENT/'R19B/v2/STATUS.json')
    next_time=(dt.datetime.fromtimestamp(t+1200,tz=dt.timezone(dt.timedelta(hours=8)))).isoformat(timespec='seconds')
    residual=4800-len(counted)
    hours=residual/rate['hourly'] if rate['hourly'] else None
    by_card=[]
    for d in st['devices']:
        i=d['id']
        active=[v for v in st['jobs'] if v['device']['id']==i and v.get('campaign')=='gr1_fresh']
        envs=[r for r in active if r['job']['stage']=='score']
        assigned=[q for r in envs for q in r['job']['items']]
        ui=[x for x in rows if x['gpu']==i]
        by_card.append(dict(gpu=i,uuid=d['uuid'],a_roles=[r['job']['stage'] for r in active],b_roles=st['peer_jobs'].get(str(i),[]),
            external_mib=sum(int(p['memory'].split()[0]) for p in d['jobs'] if p['owner']=='external'),
            free_mib=d['free_mib'],used_mib=d['used_mib'],util=d['util'],memory_util=d.get('memory_util'),power_w=d.get('watts'),
            assigned=len(assigned),sim_processes=sum(active_sims(r.get('worker_pid')) for r in envs),tasks=[(x['case'],x['cell']) for x in assigned],
            headroom_mib=stat.get(str(i),{}).get('head'),episodes=len(ui),episodes_h=len(ui)*3600/interval,
            plans=sum(x['queries'] for x in ui),controls=sum(x['steps'] for x in ui)))
    parts={k:sum(x[k] for x in rows) for k in ('planning_s','queue_s','simulation_wait_s','setup_s','episode_s','queries')}
    times={k:0.0 for k in ('text_s','text_wait_transport_s','policy_queue_s','policy_s')}
    encoders={}
    for x in rows:
        r=signed(A/'results'/G/x['c']/'rows'/(x['k']+'.json'))
        for q in r['plans']:
            e=q.get('remote_text',{}).get('encode_s',0)
            if q.get('remote_text'):
                p=q['remote_text']
                key=p['instance']
                c=encoders.setdefault(key,dict(uuid=p['uuid'],pid=p['pid'],requests=0,encode_s=0.,total_s=0.))
                c['requests']+=1
                c['encode_s']+=e
                c['total_s']+=q['prepare_text_s']
            times['text_s']+=e
            times['text_wait_transport_s']+=q['prepare_text_s']-e
            times['policy_queue_s']+=q['queue_s']
            times['policy_s']+=q['service_s']
    times.update(simulation_ipc_s=parts['simulation_wait_s'],setup_s=parts['setup_s'])
    last20=rate['hourly']
    prior=tune19.rate(indices,begin-interval,begin)
    ready=signed(A/'control/RELEASE.json')
    changes=A/'logs/pressure.jsonl'
    safety=[]
    if changes.exists():
        for line in changes.read_bytes().splitlines(keepends=True):
            if not line.endswith(b'\n'):continue
            e=json.loads(line)
            if begin<dt.datetime.fromisoformat(e['time']).timestamp()<=t:safety.append(e)
    early=t-ready['unix']<interval
    return dict(heartbeat=dt.datetime.fromtimestamp(t,tz=dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds'),
        unix=t,next_check=next_time,controller=st['pid'],domain=G,campaign='gr1_fresh',duration_s=interval,
        includes_startup=early,progress={k:sum(x['c']==k for x in counted) for k in CASES},
        pairs=last.get('paired_BS2'),cumulative=len(counted),remaining=residual,rate=rate,previous_rate=prior,
        by_path={k:sum(x['c']==k for x in rows) for k in CASES},tasks=len({x['task'] for x in rows}),
        eta_hours=hours if not early else None,all_cards_single_path_hours=1200/last20 if last20 and not early else None,
        devices=by_card,host=doc.get('host'),raw_device_utilization_all_zero=all(d['util']==0 for d in by_card),
        peer={k:peer.get(k) for k in ('heartbeat','stage','samples_s_last_100','steps_per_hour','issues')},
        costs_s=times,encoders=encoders,per_request_ms={k:v*1000/parts['queries'] for k,v in times.items()} if parts['queries'] else {},
        bottleneck=max(times,key=times.get) if rows else 'waiting',observed_text_busy=doc.get('encoding_busy'),
        concurrent_change=doc.get('addition'),packing=st.get('packing',{}),admission_feedback=doc.get('extra_hold'),
        safe_releases=safety,risks=st.get('blockers',[]),
        incidents=[p.name for p in (A/'control/incidents').glob('*.json') if begin<p.stat().st_mtime<=t],
        timing=st['latency'],physical_card_hours=st['gpu_hours'])
def save(st,t):
    out=render(st,t)
    write(A/'control/windows'/(str(int(t))+'.json'),dict(data=out,sha256=sig(out)),seal=True)
    write(A/'control/window20.json',out)
    return out
if __name__=='__main__':
    st=read(A/'STATUS.json')
    print(canon(render(st,dt.datetime.fromisoformat(st['heartbeat']).timestamp())))
