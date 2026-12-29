"""Read-only GR1 throughput diagnostics. Import report() or print JSON on stdout."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = 'robocasa_gr1'
CASES = ('P42', 'BS2-42', 'F60', 'U36')
RESULT = ROOT / 'results' / DOMAIN
SHARD_LOG = re.compile(r'committed robocasa_gr1 (P42|BS2-42|F60|U36) (\d{3}-\d{3}) (\d+)')


def _read(path):
    return json.loads(path.read_bytes())


def _signed(path):
    raw = _read(path)
    content = json.dumps(raw['data'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(content).hexdigest() != raw['sha256']:
        raise ValueError(f'GR1 evidence mismatch {path}')
    return raw['data']


def _fallback(path, case):
    row = _signed(path)
    if (row['domain'], row['route'], row['id']) != (DOMAIN, 'E-'+case, path.stem):
        raise ValueError(f'GR1 row identity mismatch {path}')
    plans = row['plans']
    receipt = plans[0].get('lane_receipt')
    lanes = 1
    if receipt:
        if not re.fullmatch('[a-f0-9]{64}', receipt):
            raise ValueError('invalid lane receipt')
        proof = _signed(ROOT/'checks'/DOMAIN/'lanes'/(receipt+'.json'))
        if proof['pid'] != row['producer_pid']:
            raise ValueError('wrong lane service')
        lanes = len(proof['items'])
    keys = ('finished_s','episode_s','setup_s','planning_s','simulation_wait_s','queries','steps','task')
    return dict({k:row[k] for k in keys}, pid=row['producer_pid'], gpu=row['hardware']['id'],
                placement=plans[0].get('placement','layer-wise'), parallel_envs=lanes,
                queue_s=sum(p.get('queue_s',0) for p in plans))


def _commits(left, now):
    # The controller already verified the immutable rows in wall_index. Compare
    # file stamps for window rows and read signed data only for fresh additions.
    rows, counts = [], {}
    for case in CASES:
        folder = RESULT/case
        index = folder/'wall_index.json'
        cache = _read(index) if index.exists() else {}
        counts[case] = 0
        for path in (folder/'rows').glob('*.json'):
            row = cache.get(path.stem)
            if row and row['finished_s'] <= left:
                counts[case] += 1
                continue
            if not row or 'pid' not in row:
                row = _fallback(path, case)
            else:
                st = path.stat()
                if row['stamp'] != [st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]:
                    row = _fallback(path, case)
            if row['finished_s'] <= now:
                counts[case] += 1
                if row['finished_s'] > left:
                    rows.append(dict(row, case=case, key=path.stem))
    return rows, counts


def _services(left, now):
    records = {}
    for sub in ('running','history'):
        for path in (ROOT/'control'/sub).glob(DOMAIN+'-score-*.json'):
            try:
                if sub == 'history' and path.stat().st_mtime < left-1:
                    continue
                rec = _read(path)
                if sub == 'running':
                    proc = Path('/proc',str(rec['pid']),'stat')
                    if proc.read_text().rsplit(')',1)[1].split()[19] != rec['birth']:
                        continue
            except FileNotFoundError:
                continue  # A supervisor moved this record to history during the scan.
            if rec['started'] > now or rec.get('stop',now) <= left:
                continue
            job = rec['job']
            items = job.get('items',[job])
            log = Path(rec['log'])
            if log.parent != ROOT/'logs' or not log.name.startswith(DOMAIN+'-score-'):
                raise ValueError(f'unexpected GR1 log {log}')
            records[log] = dict(
                name=log.name, start=rec['started'], end=min(now,rec.get('stop',now)),
                active=rec.get('stop',now+1) > now, code=rec.get('code'),
                gpu=rec['device']['id'], uuid=rec['device']['uuid'], pid=rec.get('worker_pid'),
                placement='resident_v1' if job.get('resident') else 'layer-wise',
                parallel_envs=len(items), planned=sum(x['stop']-x['start'] for x in items),
                peak_mib=rec.get('peak_mib'), min_free_mib=rec.get('min_free_mib'))
    for log, rec in records.items():
        try:
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-131072))
                text = f.read().decode(errors='replace')
            rec['log_commits'] = set(SHARD_LOG.findall(text))
        except FileNotFoundError:
            rec['log_commits'] = set()
    return sorted(records.values(), key=lambda x:x['start'])


def _resource_samples(left, now, services):
    # Walk the existing JSONL backwards a chunk at a time. Every sample includes
    # other users' activity. Keep only whole-device counters during GR1 leases.
    result = defaultdict(list)
    log = ROOT/'logs/resources.jsonl'
    if not log.exists():
        return result
    with log.open('rb') as f:
        pos = f.seek(0,2)
        carry = b''
        while pos > 0:
            size = min(pos,131072)
            pos -= size
            f.seek(pos)
            parts = (f.read(size)+carry).split(b'\n')
            carry = parts.pop(0) if pos else b''
            for line in reversed(parts):
                if not line:
                    continue
                try:
                    snapshot = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts = datetime.fromisoformat(snapshot['time']).timestamp()
                if ts < left:
                    return result
                if ts > now:
                    continue
                busy = {s['uuid'] for s in services if s['start'] <= ts <= s['end']}
                for dev in snapshot['devices']:
                    series = result[dev['id']]
                    if dev['uuid'] in busy:
                        series.append((ts,dev['util'],dev['free_mib'],dev.get('watts')))
    return result


def _config(x):
    return x['placement']+' x'+str(x['parallel_envs'])


def _ratio(n, d):
    return n/d if d else None


def _rates(rows, runs, left, now):
    intervals = sorted((max(s['start'],left), s['end']) for s in runs)
    service_s = sum(b-a for a,b in intervals)
    union, cursor = 0, left
    for a,b in intervals:
        union += max(0,b-max(cursor,a))
        cursor = max(cursor,b)
    queries = sum(x['queries'] for x in rows)
    plan = sum(x['planning_s'] for x in rows)
    queue = sum(x['queue_s'] for x in rows)
    steps = sum(x['steps'] for x in rows)
    n = len(rows)
    return dict(
        commits=n, tasks=len({x['task'] for x in rows}), routes=dict(Counter(x['case'] for x in rows)),
        episodes_s=n/(now-left), episodes_h=3600*n/(now-left), queries=queries,
        control_steps=steps, mean_steps=_ratio(steps,n), requests_s=queries/(now-left),
        mean_episode_s=_ratio(sum(x['episode_s'] for x in rows),n),
        mean_setup_s=_ratio(sum(x['setup_s'] for x in rows),n),
        mean_sim_wait_s=_ratio(sum(x['simulation_wait_s'] for x in rows),n),
        mean_plan_s=_ratio(plan,queries), mean_queue_s=_ratio(queue,queries),
        mean_plan_excluding_queue_s=_ratio(plan-queue,queries), queue_fraction=_ratio(queue,plan),
        service_seconds=service_s, busy_wall_s=union, busy_fraction=union/(now-left),
        average_services=_ratio(service_s,now-left), episodes_per_service_h=_ratio(3600*n,service_s),
        episodes_per_busy_h=_ratio(3600*n,union),
        failed_shards=sum(not r['active'] and bool(r['code']) for r in runs),
        peak_mib=max((r['peak_mib'] for r in runs if r['peak_mib'] is not None),default=None),
        min_free_mib=min((r['min_free_mib'] for r in runs if r['min_free_mib'] is not None),default=None))


def _window(rows, services, hardware, now, seconds):
    left = now-seconds
    rows = [x for x in rows if x['finished_s'] > left]
    runs = [s for s in services if s['end'] > left]
    summary = _rates(rows,runs,left,now)
    summary.update(seconds=seconds, by_service={}, by_gpu={})
    for key in sorted({_config(s) for s in runs+rows}):
        subset = [s for s in runs if _config(s)==key]
        sample = [x for x in rows if _config(x)==key]
        entry = _rates(sample,subset,left,now)
        closed = [s for s in subset if not s['active'] and not s['code'] and s['start']>=left
                  and s['confirmed']==s['planned']==s['commits']]
        entry.update(whole_shards=len(closed), whole_shard_episodes_per_service_h=
                     _ratio(3600*sum(s['commits'] for s in closed),sum(s['end']-s['start'] for s in closed)))
        summary['by_service'][key]=entry
    for gpu in sorted(set(hardware) | {s['gpu'] for s in runs+rows}):
        subset = [s for s in runs if s['gpu']==gpu]
        metrics = _rates([x for x in rows if x['gpu']==gpu],subset,left,now)
        readings = [(u,m,w) for t,u,m,w in hardware.get(gpu,()) if t>left]
        watts = [w for u,m,w in readings if w is not None]
        util = [u for u,m,w in readings if u is not None]
        metrics.update(whole_card_samples=len(readings),
                       whole_card_util_status='NO_SAMPLE' if not util else ('SAMPLED' if any(util) else 'ALL_ZERO'),
                       whole_card_mean_util_pct=_ratio(sum(util),len(util)) if any(util) else None,
                       whole_card_mean_watts=_ratio(sum(watts),len(watts)),
                       whole_card_sample_min_free_mib=min((m for u,m,w in readings),default=None),
                       service_mix=dict(Counter(map(_config,subset))))
        summary['by_gpu'][str(gpu)] = metrics
    return summary


def _projection(recent, hour, services, remaining, gaps):
    # All live services of a given placement/lane count are exchangeable only as
    # a provisional planning assumption. Include partial and failed lease time.
    live = [s for s in services if s['active'] and s['commits'] < s['planned']]
    notices, rates = [], {}
    for key in sorted(set(map(_config,live))):
        group = hour['by_service'][key]
        new = recent['by_service'][key]
        observed = (new['episodes_per_service_h'],group['episodes_per_service_h'],
                    group['whole_shard_episodes_per_service_h'])
        rates[key] = min((r for r in observed if r is not None), default=0)
        if group['whole_shards'] < 2 or new['commits'] < 5:
            notices.append('sparse matched service sample: '+key)
    gpu_rates = {}
    for g in sorted({s['gpu'] for s in live}):
        key = str(g)
        proposal = sum(rates[_config(s)] for s in live if s['gpu']==g)
        seen = recent['by_gpu'][key]['episodes_per_busy_h']
        gpu_rates[key] = min(proposal,seen or 0)
        if recent['by_gpu'][key]['commits'] < 3:
            notices.append(f'sparse card sample: GPU {g}')
    if not live:
        notices.append('no active scoring service')
    if gaps:
        notices.append('unmatched log or lease evidence')
    if hour['tasks']<24 or set(hour['routes']) != set(CASES):
        notices.append('incomplete current task or route coverage')
    if abs(recent['episodes_h']-hour['episodes_h']) > 0.2*hour['episodes_h']:
        notices.append('20min and 1h throughput differ by more than 20%')
    if hour['failed_shards']:
        notices.append('failed service during the last hour')
    estimate = sum(gpu_rates.values())
    return dict(status='UNSTABLE' if notices else 'PROVISIONAL', reasons=notices,
                active_services=len(live), active_environment_slots=sum(s['parallel_envs'] for s in live),
                matched_episodes_per_service_h=rates, capped_episodes_per_gpu_h=gpu_rates,
                episodes_s=estimate/3600, episodes_h=estimate,
                remaining_score_hours_if_unchanged=_ratio(remaining,estimate) if remaining is not None else None)


def report(asof=None):
    now = time.time() if asof is None else float(asof)
    left = now-3600
    rows, counts = _commits(left, now)
    services = _services(left, now)
    evidence = _resource_samples(left, now, services)
    gaps = []
    for s in services:
        matched = [x for x in rows if x['pid']==s['pid'] and x['gpu']==s['gpu']
                   and s['start']<=x['finished_s']<=s['end']]
        s['commits'] = len(matched)
        logged = s.pop('log_commits')
        s['confirmed'] = sum((x['case'],x['key'],str(x['steps'])) in logged for x in matched)
        if s['commits'] != s['confirmed'] or any(_config(x)!=_config(s) for x in matched):
            gaps.append(s['name'])
    if sum(s['commits'] for s in services)!=len(rows):
        gaps.append('commit-to-service join mismatch')
    recent = _window(rows,services,evidence,now,1200)
    hour = _window(rows,services,evidence,now,3600)
    baseline = ROOT.parent/'gr1_render/verified.json'
    original = _read(baseline) if baseline.exists() else {}
    reuse = original.get('verified') if original.get('closed_by_owner') and (
        ROOT/'checks'/DOMAIN/'static_instruction_equivalence.json').is_file() else None
    remaining = 4800-sum(counts.values())-reuse if reuse is not None else None
    return dict(asof=datetime.fromtimestamp(now,timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                domain=DOMAIN, new_committed=counts, historical_F60_excluded_from_rates=reuse,
                remaining=remaining, last_20min=recent, last_hour=hour, evidence_gaps=gaps,
                projection=_projection(recent,hour,services,remaining,gaps), services=services,
                notes=['Commit rates use full wall windows. Only new scored GR1 rows enter rates.',
                       'One service is a model worker. xN counts independent simulators on serialized B1 inference.',
                       'Plan time includes the queue. Setup is separate. Whole-card utilization includes other jobs.',
                       'ALL_ZERO utilization counters are inconclusive. Busy time is the union of GR1 scoring leases.',
                       'Use the lowest matched per-service rate across 20min, 1h and complete shards if available.',
                       'Cap each active card at its 20min observed rate per occupied hour. Unobserved cards contribute zero.',
                       'This conditional score-only forecast excludes admission, future downtime and latency acceptance.'])


if __name__ == '__main__':
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
