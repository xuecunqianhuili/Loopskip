"""Offline analysis of R22 simulator memory. Reads three fixed log prefixes only.

All times are UTC. Memory values come from minute samples of child processes.
They are observed maxima and cannot rule out larger peaks between samples.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
CUTOFF = datetime(2026, 12, 28, 11, 19, tzinfo=timezone.utc)
PREFIXES = {
    'samples': (418, '099cc5a8c6c4582b9b83450c0a40d313026f563f00e095356f893b3d59d5b9ad'),
    'commits': (2234, 'ace24ddc9c8064d35d570bd82c0786c0944dcfa39bfab2c7f07356c8eb967689'),
    'dispatch': (199, '3ef1222a5e1b776a201bc358acb4f7ff0023aa9963173f80d90348168367bd76'),
}
TIERS = {2600: (3, 4), 2304: (0, 1, 2, 5), 2048: tuple(range(6, 24))}


def lane_mib(cell):
    return next((mib for mib, cells in TIERS.items() if cell in cells), 2600)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prefix(name):
    count, digest = PREFIXES[name]
    with (ROOT / 'logs' / (name + '.jsonl')).open('rb') as f:
        raw = list(itertools.islice(f, count))
    require(len(raw) == count and hashlib.sha256(b''.join(raw)).hexdigest() == digest, name)
    rows = [json.loads(line) for line in raw]
    require(all(x['ts'] <= CUTOFF.timestamp() for x in rows), 'later timestamp')
    return rows


def inventory():
    samples = [r for r in prefix('samples') if r['sample'].get('stage') == 'collect']
    require(all(r['sample'].get('formal') is None for r in samples), 'collection only')
    commits = {r['path']: r for r in prefix('commits') if r['mode'] in ('F', 'S')}
    dispatch = []
    for row in prefix('dispatch'):
        item = row['item']
        if item['mode'] not in ('F', 'S'):
            continue
        require(item['split'] in ('train', 'dev'), 'unexpected work')
        start = row['ts']
        times = []
        for i in item['indices']:
            mode, cell, split, j = (item[k] for k in ('mode', 'cell', 'split', 'j'))
            key = f'collection/{mode}/{cell:03d}-{split}-{i:03d}-{j}.json'
            receipt = commits.get(key)
            if receipt and receipt['pid'] == item['pid'] and receipt['ts'] >= start:
                times.append(receipt['ts'])
        # Do not infer an end time from an incomplete stream.
        end = times[-1] if len(times) == len(item['indices']) else None
        dispatch.append(dict(cell=cell, parent=item['pid'], card=item['renderer'],
                             start=start, end=end))
    return samples, dispatch


def children(sample):
    parents = {j['pid'] for j in sample['jobs'].values() if j['kind'] == 'model'}
    for card, device in sample['gpus'].items():
        for pid, (mib, parent) in device['ours'].items():
            if parent in parents:
                yield (parent, int(card), int(pid)), mib


def match(samples, dispatch):
    series = defaultdict(list)
    for row in samples:
        for key, mib in children(row['sample']):
            series[key].append((row['ts'], mib))
    exact, broad = {}, {}
    for key, points in series.items():
        parent, card, _ = key
        first, last = points[0][0], points[-1][0]
        pool = [d for d in dispatch if d['parent'] == parent and d['card'] == card]
        # Allow simulator startup, one-minute sampling and cleanup after commit.
        candidates = [d for d in pool if -3 <= first - d['start'] <= 140
                      and (d['end'] is None or -20 <= d['end'] - last < 100)]
        if len(candidates) > 1:
            candidates = [d for d in candidates if 0 <= first - d['start'] <= 100]
        if len(candidates) == 1:
            exact[key] = candidates[0]
        # Sensitivity check. Accept ambiguous dispatches only if all give one tier.
        tiers = {lane_mib(d['cell']) for d in pool if -5 <= first - d['start'] <= 360
                 and (d['end'] is None or -30 <= d['end'] - last < 180)}
        if len(tiers) == 1:
            broad[key] = next(iter(tiers))
            if key in exact:
                require(broad[key] == lane_mib(exact[key]['cell']), 'conflicting assignments')
    require(len({d['start'] for d in exact.values()}) == len(exact), 'duplicate assignments')
    return series, exact, broad


def describe(series, exact, broad):
    rows = []
    for mib, cells in TIERS.items():
        strict = {k: d for k, d in exact.items() if d['cell'] in cells}
        points = [(ts - d['start'], v) for k, d in strict.items() for ts, v in series[k]]
        expanded = [k for k, n in broad.items() if n == mib]
        peak = max(v for _, v in points)
        sensitivity = max(v for k in expanded for _, v in series[k])
        require(peak == sensitivity and peak + 300 <= mib, 'observed tier bound')
        rows.append(dict(cells=cells, proposed_mib=mib, matched_children=len(strict),
                         sample_points=len(points), peak_mib=peak,
                         first_120s_peak_mib=max(v for age, v in points if age < 120),
                         after_120s_peak_mib=max(v for age, v in points if age >= 120),
                         after_1000s_peak_mib=max(v for age, v in points if age >= 1000),
                         sensitivity_children=len(expanded), sensitivity_peak_mib=sensitivity,
                         margin_mib=mib - peak))
    return rows


def replay(samples, broad, cards, minutes):
    # Static opportunity only. Leave peer holds, historical guard, the independent
    # 2600 MiB card cushion, policy and text charges inside the original headroom.
    # Unknown children and pending starts retain the original 2600 MiB reservation.
    before, after = [], []
    for row in samples:
        if row['ts'] < CUTOFF.timestamp() - 60 * minutes:
            continue
        sample = row['sample']
        relief = defaultdict(int)
        for key, actual in children(sample):
            charge = max(broad.get(key, 2600), actual + 300)
            relief[key[1]] += 2600 - charge
        old = new = 0
        for card in cards:
            if sample['gpus'][str(card)]['reserved']:
                continue
            available = sample['headroom'][str(card)]
            old += max(0, available) // 2600
            new += max(0, available + relief[card]) // 2048
        before.append(old)
        after.append(new)
    return dict(minutes=minutes, samples=len(before), candidate_cells='6-23',
                mean_free_slots_before=round(mean(before), 3),
                mean_free_slots_after=round(mean(after), 3),
                mean_additional_slots=round(mean(after) - mean(before), 3))


def main():
    samples, dispatch = inventory()
    series, exact, broad = match(samples, dispatch)
    cards = sorted({d['card'] for d in dispatch})
    report = dict(cutoff_utc=CUTOFF.isoformat(), log_prefix_rows_sha256=PREFIXES,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  stage='collect', observed_cards=cards, sampled_minutes=len(samples),
                  model_children=len(series), matched_children=len(exact),
                  sensitivity_children=len(broad), unclassified_mib=2600,
                  tiers=describe(series, exact, broad),
                  static_headroom=[replay(samples, broad, cards, m) for m in (20, 60)],
                  caveat='Sampled peaks only. Free slot estimates exclude CPU, policy availability and scheduling delays.')
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
