"""Live counts are from verified, committed original-wave records. Never aggregate unfinished outcomes."""
from controller import *
from status14 import BJT
DEADLINE=datetime.datetime(2026,12,24,22,0,tzinfo=BJT).timestamp()
def lines(p):
    if not p.exists():return []
    return [json.loads(x) for x in p.read_text().splitlines(True) if x.endswith('\n')]
def progress():
    now=time.time()
    fz=read(PL/'frozen.json')
    owners=get(RT/'owners.json',{})
    owners={k:v for k,v in owners.items() if v in GROUPS+['bench']}
    sample=lines(LOGS/'capacity.jsonl')
    dev=sample[-1]['devices'] if sample else {}
    state=dict(task='R14C',beijing=bj(now),deadline=bj(DEADLINE),owners=owners,devices=dev,
        controller=busy('master'),keeper=busy('keeper'),window_s=900,groups={},
        excluded=128,formal_waves={},remaining_episodes={},ETA={},
        raw_ready=[],quarantine=[p.name for p in RT.glob('quarantine*.json')],
        worker_failures=len(lines(LOGS/'failures.jsonl')),exceptions=len(lines(LOGS/'exceptions.jsonl')),
        benchmark={k:len(list((RES/'bench/bench_raw'/k).glob('round_???.json'))) for k in ('b1','profile1','profile4')},
        timing_verified=[k for k in ('first40','b1','all') if (CHECK/f'bench/{k}.json').exists()],
        verified=get(CHECK/'stats.json',{}).get('cases',[]),accepted=get(CHECK/'acceptance.json',{}).get('status')=='PASS')
    cache=get(RT/'verified_files.json',{})
    n_cards=len(owners)
    b=state['benchmark']
    extra=(0 if 'all' in state['timing_verified'] else (120-b['b1'])*4.5+(120-b['profile1'])*5+(48-b['profile4'])*11+150)
    consumed=0
    gate_time=0
    horizon=0
    for c,base in zip(GROUPS,(66.374,52.060)):
        m=get(RES/c/'spec.json')
        assert m['signature_sha256']==fz['signatures'][c]
        receipts={}
        for f in sorted((D/'recordings'/c).glob('wave_???.json')):
            w=int(f.stem[-3:]); key_=c+'/'+str(w)
            assert 0<=w<500 and w not in receipts
            stat=f.stat()
            stamp=[stat.st_mtime_ns,stat.st_size,m['signature_sha256']]
            if cache.get(key_,{}).get('stamp')!=stamp:
                x=checked(m,'formal',w)
                cache[key_]=dict(stamp=stamp,sha256=x['sha256'],t=x['end_unix_ns']/1e9,duration=x['wave_s'])
            receipts[w]=cache[key_]
        n=len(receipts)
        if (RES/c/'run.json').exists():
            assert n==500
            state['raw_ready'].append(c)
        q=get(RT/f'status_{c}.json',{})
        active=q.get('running',{})
        t0=now-900
        starts=[];dispatched={}
        exposure=0
        for p in (LOGS/c/'formal').glob('*/session.json'):
            s=read(p)
            starts.append(s['start'])
            for job in s['assignments']:
                dispatched[job['wave']]=job['start']
            for j in s['workers'].values():
                exposure+=max(0,min(j.get('end',min(now,s['last']+13)),now)-max(j['start'],t0))
        recent=[k for k in receipts.values() if k['t']>=t0]
        span=min(900,now-min(starts)) if starts else 0
        horizon=max(horizon,span)
        # If the denominator is small, use accepted worker-seconds per wave until it stabilizes.
        cost=exposure/len(recent) if len(recent)>=8 and span>=240 else base
        nrep=[count(c,k) for k in ('repeatA','repeatB')]
        todo=16-sum(nrep)
        has_gate=(CHECK/f'repeat_{c}.json').exists()
        gate_time+=todo*base
        state['groups'][c]=dict(repeats=nrep,gate=has_gate,active=active,stage=q.get('stage'),
            waves=n,remaining=4*(500-n),recent=len(recent),span=round(span,2),
            recent_per_hour=round(len(recent)*3600/span,2) if span else 0,
            worker_s_per_wave=round(cost,2),worker_s_source='window' if cost!=base else 'R14B',
            signature=m['signature_sha256'])
        state['formal_waves'][c]=n
        state['remaining_episodes'][c]=4*(500-n)
        # Waves 496-499 are four distinct reset sequences beginning at episode 48/49.
        # No policy activations are cached. Time these separately for scheduling only.
        ref='P90-B' if c==A else 'P42'
        tails={}
        for w in range(496,500):
            if w in receipts:continue
            historical=read(D.parent/f'R14B/recordings/{ref}/wave_{w:03d}.json')['wave_s']
            age=now-dispatched[w] if w in dispatched and w in active.values() else 0
            tails[w]=round(max(35,historical-age))
        ordinary=500-n-len(tails)
        state['groups'][c]['remaining_special_worker_s']=tails
        consumed+=ordinary*cost
        buffer=120 if n<500 else 0
        extra_here=extra if c==B else (120-b['b1'])*4.5
        if c==A and has_gate and A in owners.values():
            # The leader has its current share. Released cards can all finish the last configuration.
            eta=now+ordinary*cost/list(owners.values()).count(A)+(buffer if ordinary else 0)
        else:
            eta=now+(consumed+gate_time+extra_here)/max(1,n_cards)+buffer
        workers=max(1,n_cards if c==B else list(owners.values()).count(c))
        if tails:
            if ordinary==0:eta=now
            remaining=max(max(tails.values()),sum(tails.values())/workers)
            eta+=remaining
        consumed+=sum(tails.values())
        state['ETA'][c]=bj(max(z['t'] for z in receipts.values())) if n==500 else bj(eta) if n_cards else None
    write(RT/'verified_files.json',cache)
    state.update(recent_waves=sum(q['recent'] for q in state['groups'].values()),
        recent_waves_per_hour=round(sum(q['recent'] for q in state['groups'].values())*3600/horizon,1) if horizon else 0,
        remaining=sum(state['remaining_episodes'].values()),gate_worker_s=round(gate_time),
        benchmark_worker_s=round(extra),review_s=0 if state['accepted'] else 180)
    state['finish_estimate']=bj(now+max(extra,(consumed+gate_time+extra)/max(1,n_cards))+(120 if consumed else 0)+state['review_s']) if n_cards or not consumed else None
    if state['remaining'] and n_cards:
        latest=max(datetime.datetime.fromisoformat(state['ETA'][k]).timestamp() for k in GROUPS if state['remaining_episodes'][k])
        state['finish_estimate']=bj(max(latest,now+extra)+state['review_s'])
    write(D/'STATUS.json',state)
    log(LOGS/'progress.jsonl',state)
    return state
