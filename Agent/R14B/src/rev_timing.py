"""Reconstruct accepted-wave CPU spans, device exposure and trajectory signatures."""
import datetime,itertools,collections,math,json
from rev_raw import OUT,A,F,H,REUSED,HISTORY,read,digest,canonical,identity,save,CHECK


def source(c):
    return 'R10F/F5_42 via R14A_F5' if c==HISTORY else f'R14A_F5/{c}' if c in REUSED else f'R14B/{c}'


def intervals(seq):
    result=[]
    for start,end in sorted(seq):
        assert end>start
        if result and start<=result[-1][1]:
            result[-1]=(result[-1][0],max(result[-1][1],end))
        else: result.append((start,end))
    return result


def seconds(seq):
    return sum(b-a for a,b in intervals(seq))*1.e-9


def stamp(iso):
    stamp=datetime.datetime.fromisoformat(iso)
    return int(stamp.timestamp())*10**9+stamp.microsecond*1000


def loading(path,uuids):
    readings=collections.defaultdict(list)
    with path.open() as fp:
        for line in fp:
            if not line.endswith('\n'):break
            item=json.loads(line)
            ns=stamp(item['utc'])
            dev=item.get('devices',[])
            for d in dev.values() if isinstance(dev,dict) else dev:
                if d.get('uuid') in uuids and d.get('util') is not None:
                    readings[d['uuid']].append([ns,float(d['util'])])
    return readings


def measure(seq):
    return (sum(seq)/len(seq)) if seq else 'NA'


def extract(case,d,fresh=False):
    historical=case in REUSED
    parent=F if case==HISTORY else A if historical else OUT
    raw=parent/'recordings'/(H if case==HISTORY else case)
    wave_digests={w['wave']:w['sha256'] for w in d['devices']}
    assert len(wave_digests)==500
    key=canonical([digest(__file__),case,wave_digests])
    target=OUT/f'cache/review/timing_{case}.json'
    header=CHECK/f'rev_timing_{case}.json'
    if not fresh and target.exists() and header.exists() and (proof:=read(header))['signature']==key and proof['payload']==digest(target):
        return read(target)
    records={}
    windows={}
    for w,sha in wave_digests.items():
        file=raw/f'wave_{w:03d}.json'
        assert digest(file)==sha
        wave=read(file)
        if case==HISTORY:
            end=stamp(wave['end'])
            start=end-round(wave['wave_s']*1.e9)
        else:
            start=wave['start_unix_ns']
            end=wave['end_unix_ns']
        assert math.isclose((end-start)*1.e-9,wave['wave_s'],abs_tol=2.e-9)
        windows[str(w)]=[start,end]
        for row in wave['rows']:
            slot=row['slot']
            k=f'{w}/{slot}'
            assert k not in records
            obs=('initial_state_sha256','rgb_sha256','input_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256',
                 'plan_sha256','active_slots','steps','requests','action_sha256','success','terminal')
            records[k]=dict(raw_wave=str(file),wave_sha256=sha,source=source(case),trajectory_sha256=canonical(
                {f:row[f] for f in obs if f in row}),plan_sequence_sha256=canonical(row['plan_sha256']),
                raw_action_sequence_sha256=canonical(row['raw_plan_sha256']),rgb_sequence_sha256=canonical(row['rgb_sha256']),
                proprio0_sha256=row.get('proprio_sha256',['NA'])[0],normalized_sequence_sha256=canonical(row['normalized_sha256'])
                    if 'normalized_sha256' in row else 'NA',input_sequence_sha256=canonical(row['input_sha256'])
                    if 'input_sha256' in row else 'NA')
    assert len(records)==2000
    payload=dict(index=records,windows=windows)
    save(target,payload)
    save(header,dict(status='PASS',signature=key,payload=digest(target),wave_count=len(windows),episodes=len(records)))
    return payload


def enrich(case,d,fresh=False):
    extra=extract(case,d,fresh)
    for r in d['rows']:
        r.update(extra['index'][f"{r['wave']}/{r['slot']}"])
    paths=collections.defaultdict(list)
    windows=extra['windows']
    for w in d['devices']:
        a,b=windows[str(w['wave'])]
        paths[w['uuid']].append((a,b))
        w.update(start_unix_ns=a,end_unix_ns=b,source=source(case))
    samples=F/'logs/monitor.jsonl' if case==HISTORY else (A if case in REUSED else OUT)/'logs/capacity.jsonl'
    readings=loading(samples,paths)
    all_util=[]
    device_rows=[]
    for uuid,seq in sorted(paths.items()):
        spans=intervals(seq)
        active_s=seconds(seq)
        subset=[[time,u] for time,u in readings[uuid] if any(a<=time<=b for a,b in spans)]
        all_util.extend(u for _,u in subset)
        chunks=[w for w in d['devices'] if w['uuid']==uuid]
        device_rows.append(dict(case=case,uuid=uuid,waves=len(chunks),gpu_active_s=active_s,
             workers_s=sum(w['wave_s'] for w in chunks),peak_GiB=max(w['peak_GiB'] for w in chunks),
             util_mean_pct=measure([u for _,u in subset]),util_samples=len(subset),source=source(case),
             load_file=str(samples),samples_sha256=canonical(subset)))
    for w in d['devices']:
        a,b=windows[str(w['wave'])]
        u=[v for t,v in readings[w['uuid']] if a<=t<=b]
        w.update(util_mean_pct=measure(u),util_samples=len(u))
    net=seconds(windows.values())
    full=(max(b for a,b in windows.values())-min(a for a,b in windows.values()))*1.e-9
    gpu_seconds=sum(r['gpu_active_s'] for r in device_rows)
    assert 0<net<=full+1.e-6 and gpu_seconds>=net-1.e-6
    # Keep historical manager clocks separately from spans of accepted formal scoring waves.
    d.update(manager_net_s=d['net_execution_s'],manager_full_s=d['full_elapsed_s'],net_execution_s=net,full_elapsed_s=full,
             gpu_active_s=gpu_seconds,devices_total=device_rows,util_mean_pct=measure(all_util),
             util_samples=len(all_util),active_workers_s=sum(w['wave_s'] for w in d['devices']))
    return d
