#!/usr/bin/env python3
"""Audit only fresh GR1 pose traces. No environment, GPU or policy import."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE.parents[1] / 'gr1_fresh'
RESULTS = FRESH / 'results/robocasa_gr1'
CASES = ('F60', 'U36', 'P42', 'BS2-42')
TIMES = ('0', '1', '12')
PAIR = 'benchmark task condition trial env_seed noise_seed limit valid_ordinal slot B scene_seed instruction initial_id initial_obs'.split()
PROTOCOL = '30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658'
POSE = 'ff7506be1b1b7e73692cfeb2d287e3bead2cf5aa0af2b8daf5aa294953542d94'
HASH = re.compile('[0-9a-f]{64}')
METRICS = ('tilt_deg', 'sample_tilt_deg', 'axis_from_sample_deg', 'axis_from_reset_deg',
           'tilt_change_deg', 'speed_mm_s', 'speed_change_mm_s', 'spin_rad_s', 'spin_change_rad_s',
           'body_tilt_deg', 'axis_body_vs_qpos_deg')
MAXIMA = ('tilt_deg', 'axis_from_sample_deg', 'axis_from_reset_deg', 'speed_change_mm_s')


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sig(x):
    return sha(encode(x))


def signed(path, expected=None):
    x = json.loads(path.read_bytes())
    need(sig(x['data']) == x['sha256'] and (expected is None or expected == x['sha256']), path)
    return x['data'], x['sha256']


need(sha((HERE / 'pose19.py').read_bytes()) == POSE, 'unexpected pose source')
_spec = importlib.util.spec_from_file_location('pose19', HERE / 'pose19.py')
pose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pose)
SOURCE = sha(Path(__file__).read_bytes())


def metadata(f):
    st = f.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def observation(obj):
    body, sample = obj['actual'], obj['sampled']
    need(pose.pose(body['xyz_m'], body['wxyz']) == body, 'body pose')
    if sample is not None:
        need(pose.pose(sample['xyz_m'], sample['wxyz']) == sample
             and pose.change(sample, body) == obj['from_sample'], 'sample pose')
    free = list(obj['free_joints'].values())
    if not free:
        return body, None, None, None
    need(len(free) == 1, 'multiple free joints')
    joint = free[0]
    p, v = joint['qpos'], joint['qvel']
    need(len(p) == 7 and len(v) == 6 and math.isclose(math.hypot(*v[:3]), joint['speed_m_s'])
         and math.isclose(math.hypot(*v[3:]), joint['spin_rad_s']), 'free joint')
    q = pose.pose(p[:3], p[3:])
    return q, joint['speed_m_s'] * 1000., joint['spin_rad_s'], pose.change(body, q)['delta_axis_deg']


def metrics(objects):
    base = objects[0]
    before, v0, w0, _ = observation(base)
    sample = base['sampled']
    out = []
    for obj in objects:
        need(obj['sampled'] == sample and obj['root_body'] == base['root_body']
             and obj['body_id'] == base['body_id'] and obj['free_joints'].keys() == base['free_joints'].keys(),
             'object identity changed')
        actual, v, w, lag = observation(obj)
        out.append([actual['tilt_deg'], sample and sample['tilt_deg'],
                    sample and pose.change(sample, actual)['delta_axis_deg'],
                    pose.change(before, actual)['delta_axis_deg'] if obj is not base else 0.,
                    actual['tilt_deg'] - before['tilt_deg'], v, None if v is None else v - v0,
                    w, None if w is None else w - w0, obj['actual']['tilt_deg'], lag])
    return out


def extract(case, key, row, trace, scene):
    ref = pose.index()[key]
    cell, i = ref['cell'], ref['trial']
    frozen = ref['nonimage']
    trial = row['trial']
    expected = dict(benchmark='gr1', task=ref['task'], condition='tabletop', trial=i, env_seed=0,
                    noise_seed=42, limit=720, valid_ordinal=i, slot=0, B=1, scene_seed=0,
                    instruction=frozen['instruction'], initial_id=frozen['initial_id'], initial_obs=scene['initial_obs'])
    identity = sig(dict(scene=sig(scene), trial={k: trial[k] for k in PAIR}))
    need({k: trial[k] for k in PAIR} == expected and trial['cell'] == cell
         and row['scene_digest'] == sig(scene) and row['pairing_key'] == identity, 'pairing identity')
    meta = {k: scene[k] for k in frozen}
    meta['fields'] = {k: v for k, v in scene['fields'].items() if k != 'video.ego_view'}
    need(meta == frozen and scene['initial_obs'] == sig(scene['fields']), 'frozen scene')
    need((row['round'], row['domain'], row['route'], row['id'], row['mode'], row['task'],
          row['cell'], row['trial_index']) ==
         ('gr1_fresh', 'robocasa_gr1', 'E-' + case, key, 'tabletop', ref['task'], cell, i), 'row')
    need((trace['mode'], trace['cell'], trace['trial']) == (row['render_mode'], cell, i), 'trace')
    ctrls = trace['controls']
    need(12 <= len(ctrls) == trace['steps'] == row['steps'] == len(row['commands']) <= 720
         and len(trace['plans']) == row['queries'] == len(row['plans']) == (len(ctrls) + 11) // 12
         and trace['plans'][0] == scene['fields']['video.ego_view'][2]
         and row['plans'][0]['raw_sha256'] == scene['initial_obs']
         and all(x['command'] == cmd for x, cmd in zip(ctrls, row['commands'])), 'control binding')
    samples = trace['poses']
    need(set(samples) == set(TIMES), 'missing snapshot')
    initial = samples['0']
    need(initial['initial_id_match'] and initial['initial_id'] == frozen['initial_id'], 'initial state')
    names = sorted(initial['objects'])
    need('obj' in names and (cell < 6 or 'container' in names), 'missing target')
    for t in TIMES:
        s = samples[t]
        need((s['id'], s['task'], s['scene_seed'], s['rng_sha256']) ==
             (key, ref['task'], 0, frozen['rng_sha256']) and s['rng_match'] and s['scene_seed_match']
             and s['control_hz'] == 20 and s['model_dt_s'] == .002
             and math.isclose(s['sim_time_s'], .5 + int(t)/20, abs_tol=1e-9)
             and sorted(s['objects']) == names, 'snapshot identity ' + t)
        if t != '0':
            control = ctrls[int(t)-1]
            need(s['initial_id'] == control['state'] and HASH.fullmatch(control['state'])
                 and s['rng_sha256'] == control['rng'], 'control state ' + t)
    values = {name: metrics([samples[t]['objects'][name] for t in TIMES]) for name in names}
    return dict(case=case, id=key, pair=identity, initial_id=initial['initial_id'], reset=sig(initial),
                sim_trace=row['sim_trace'], values=values)


def load_case(root, case, path, db, full):
    key = path.stem
    need(key in pose.index(), 'bad key ' + key)
    scene = root / 'scenes' / path.name
    trace_dir = path.parent.parent / 'traces'
    cache_id = case + '/' + key
    stamp = [SOURCE, metadata(path), metadata(scene)]
    if not full and db is not None:
        hit = db.execute('select trace, stamp, blob, digest from poses where k=?', (cache_id,)).fetchone()
        if hit and HASH.fullmatch(hit[0]):
            token = sig(stamp + [metadata(trace_dir / (hit[0] + '.json'))])
            if token == hit[1] and sha(hit[2]) == hit[3]:
                entry = json.loads(hit[2])
                if (entry['id'], entry['case'], entry['sim_trace']) == (key, case, hit[0]):
                    return entry, True
    row, digest = signed(path)
    h = row['sim_trace']
    need(HASH.fullmatch(h), 'invalid trace digest')
    tp = trace_dir / (h + '.json')
    before = metadata(tp)
    trace, _ = signed(tp, h)
    entry = extract(case, key, row, trace, signed(scene)[0])
    entry['row_digest'] = digest
    need(stamp == [SOURCE, metadata(path), metadata(scene)] and before == metadata(tp), 'source changed while reading')
    if db is not None:
        body = encode(entry)
        db.execute('insert or replace into poses values (?,?,?,?,?)',
                   (cache_id, h, sig(stamp + [before]), body, sha(body)))
    return entry, False


def stats(seq):
    values = sorted(v for v in seq if v is not None)
    n = len(values)
    if not n:
        return {'n': 0}
    def quantile(frac):
        j = frac * (n - 1)
        a = int(j)
        return values[a] + (values[min(a+1, n-1)]-values[a])*(j-a)
    return dict(n=n, mean=statistics.fmean(values), p50=quantile(.5), p95=quantile(.95),
                min=values[0], max=values[-1])


def role(name):
    return name if name in ('obj', 'container', 'obj_container') else 'other'


def grouped(rows, step):
    groups = defaultdict(list)
    for item in rows:
        for name, v in item['values'].items():
            groups[role(name)].append(v[step])
    return {name: dict(objects=len(g), stats={k: stats(v) for k,v in zip(METRICS, zip(*g))})
            for name,g in groups.items()}


def aggregate(rows):
    unique = {}
    cases = defaultdict(list)
    for r in rows:
        unique.setdefault(r['id'], r)
        cases[r['case']].append(r)
    return dict(unique_resets=len(unique), reset=grouped(unique.values(), 0),
                paths={c: dict(n=len(rs), **{k: grouped(rs, i) for i,k in enumerate(TIMES)})
                       for c,rs in cases.items()})


def ranked(items, step):
    top = {}
    for key in MAXIMA:
        if step == 0 and key not in MAXIMA[:2]:
            continue
        j = METRICS.index(key)
        records = [(r['id'], r['case'] if step else 'reset', r['values']['obj'][step][j])
                   for r in items if r['values']['obj'][step][j] is not None]
        records.sort(key=lambda x: (-abs(x[2]), x[0], x[1]))
        top[key] = [dict(id=k, case=c, value=v) for k,c,v in records[:5]]
    return top


def report(rows):
    init, pairs, tasks = {}, {}, defaultdict(list)
    seen = set()
    for r in rows:
        k, c = r['id'], r['case']
        need((k,c) not in seen, 'duplicate ' + c + '/' + k)
        seen.add((k,c))
        previous = init.setdefault(k, r)
        need(previous['reset'] == r['reset'] and previous['pair'] == r['pair'],
             'different reset for ' + k + ' ' + previous['case'] + ' ' + c)
        need(pairs.setdefault(r['pair'], k) == k, 'duplicate scene')
        tasks[k[:3]].append(r)
    cover = Counter(x['id'] for x in rows)
    counts = Counter(x['case'] for x in rows)
    rt = {c: counts[c] for c in CASES}
    coverage = dict(rows=len(rows), by_case=rt, unique_resets=len(init), reset_denominator=1200,
                    repeated_resets=sum(n >= 2 for n in cover.values()),
                    cross_case_pairs=sum(n*(n-1)//2 for n in cover.values()),
                    all_four=sum(n == 4 for n in cover.values()))
    doc = dict(status='COMPLETE' if len(rows) == 4800 else ('PARTIAL' if rows else 'PENDING'),
               scored=False, source_sha256=SOURCE, pose_sha256=POSE, protocol_sha256=PROTOCOL,
               index_sha256=pose.INDEX_SHA, coverage=coverage,
               observed_digest=sig([[r['case'], r['id'], r['row_digest'], r['sim_trace']] for r in rows]),
               overall=aggregate(rows), tasks={}, examples={'0': ranked(init.values(), 0)},
               note='Pose diagnostics only. No score, threshold or episode filtering. Post-control snapshots remain path-specific.')
    for i in range(24):
        key = f'{i:03d}'
        doc['tasks'][key] = dict(task=pose.index()[key+'-000']['task'], **aggregate(tasks[key]))
    for i in (1,2):
        doc['examples'][TIMES[i]] = {c: ranked([x for x in rows if x['case']==c], i) for c in CASES if counts[c]}
    return doc


def run(root=RESULTS, cache=None, full=False):
    started = time.monotonic()
    need(root.is_dir(), root)
    need(sha((FRESH/'robocasa_gr1/protocol.json').read_bytes()) == PROTOCOL, 'protocol version')
    files = [(c, f) for c in CASES for f in sorted((root / c / 'rows').glob('*.json'))]
    items = []
    hits = 0
    with closing(sqlite3.connect(str(cache) if cache else ':memory:', timeout=30)) as db:
        db.execute('pragma temp_store=memory')
        db.execute('create table if not exists poses(k text primary key,trace text,stamp text,blob blob,digest text)')
        for c,path in files:
            try:
                x, cached = load_case(root, c, path, db if cache else None, full)
            except Exception as exc:
                raise ValueError(f'{c}/{path.name} {exc}') from exc
            hits += int(cached)
            items.append(x)
            if len(items) % 64 == 0:
                db.commit()
        db.commit()
    result = report(items)
    return result, dict(cache_hits=hits, validated=len(files)-hits, elapsed_s=round(time.monotonic()-started, 4))


def markdown(doc):
    if doc['status'] == 'BLOCKED':
        return '# GR1 姿态诊断暂停\n\n证据核验未通过，未发布本次统计。\n\n' + str(doc['reason']) + '\n'
    c = doc['coverage']
    lines = ['# GR1 全新评测的初始化与前 12 步姿态', '',
             f"**{doc['status']}**　已核 {c['rows']:,} 条路径记录，覆盖 {c['unique_resets']:,}/1,200 个初态。"
             f"其中 {c['repeated_resets']} 个初态可跨路径核对，一致的路径对共 {c['cross_case_pairs']} 对，"
             f"{c['all_four']} 个初态已覆盖四路。", '',
             '　'.join(f"E-{case} {n}/1,200" for case,n in c['by_case'].items()), '',
             '本页只报告物理诊断。没有使用成功标签、倾角或速度决定局的去留。'
             '重置时按初态去重，动作后按路径分别统计。不同路径的覆盖可能不同。', '']
    if c['rows'] == 0:
        return '\n'.join(lines + ['等待首批正式逐局文件。静态复放与合成夹具不计入覆盖。', ''])
    def show(s, field='mean'):
        return '—' if not s['n'] else f"{s[field]:.3f}"
    def line(label,n,s):
        return (f"|{label}|{n}|{show(s['tilt_deg'])}|{show(s['tilt_deg'],'p95')}|"
                f"{show(s['axis_from_sample_deg'])}|{show(s['axis_from_reset_deg'])}|"
                f"{show(s['speed_mm_s'])}|{show(s['speed_change_mm_s'])}|"
                f"{show(s['spin_rad_s'])}|{show(s['spin_change_rad_s'])}|")
    header = ['|范围|局|倾角均值|倾角 p95|相对采样|相对重置|线速|线速差|角速|角速差|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines += ['## 目标物体 obj', '',
              '以局部正 Z 轴与竖直方向夹角描述倾角。相对采样与相对重置为轴向夹角的均值，单位均为度。'
              '线速单位为毫米/秒，角速单位为弧度/秒。速度差为同局当前模长减重置模长的均值。', '', *header]
    group = doc['overall']
    lines.append(line('重置去重', group['unique_resets'], group['reset']['obj']['stats']))
    for case, gs in group['paths'].items():
        for t in TIMES:
            lines.append(line('E-'+case+' 第 '+t+' 步', gs['n'], gs[t]['obj']['stats']))
    lines += ['', '## 分任务重置与各路变化', '',
              '每个任务的第一行汇总去重初态。后续行分别列出各路径第 1、12 步。'
              '未覆盖任务保留空行。任务名及各路对应的第 0 步数据见 JSON。', '', *header]
    for key, gs in doc['tasks'].items():
        n = gs['unique_resets']
        lines.append(line(key+' 重置', n, gs['reset']['obj']['stats']) if n else '|'+key+'|0|'+'—|'*8)
        for case, data in gs['paths'].items():
            for t in ('1','12'):
                lines.append(line(key+' '+case+' / '+t, data['n'], data[t]['obj']['stats']))
    lines += ['', '## 便于复查的场景', '',
              '按绝对值从高到低展示目标物体前五项，数值保留原符号。排名只用于定位，统计始终保留全部记录。', '']
    def examples(title, data, metric, unit):
        entries = '，'.join(f"{x['id']}（{x['value']:.3f}）" for x in data[metric])
        return f"- {title}（{unit}）　{entries or '无对应数据'}"
    lines.append(examples('重置倾角', doc['examples']['0'], 'tilt_deg', '度'))
    lines.append(examples('采样至重置的轴向变化', doc['examples']['0'], 'axis_from_sample_deg', '度'))
    for step in ('1','12'):
        for case, data in doc['examples'][step].items():
            label = f"E-{case} 第 {step} 步"
            lines.append(examples(label+' 相对重置的轴向变化', data, 'axis_from_reset_deg', '度'))
            lines.append(examples(label+' 线速变化', data, 'speed_change_mm_s', '毫米/秒'))
    lines += ['', '## 证据与解释', '',
              '本轮证据链从签名逐局文件到同路径下按摘要命名的仿真轨迹。第 0 步对照冻结初态与随机数摘要，并逐字段比对不同路径的重置快照。'
              '第 1、12 步分别对照本局对应原生控制的状态摘要。动作后允许不同路径分叉。', '',
              '有自由关节时使用其 qpos 记录的积分末姿态。物理子步末派生的刚体姿态可能尚未更新，JSON 另列 body_tilt_deg 与 axis_body_vs_qpos_deg。'
              '无自由关节时使用刚体姿态，缺少的速度保留缺测。每个指标单独标注样本数。'
              'JSON 另列目标容器 container、来源容器 obj_container 和其他物体 other，按物体实例计数。', '',
              '角度反映物体局部坐标轴方向。物体形状、自然放置方向及单点残余运动会影响解释。'
              '三次快照无法证明其后是否继续倒伏，也无法将动作后的变化单独归因给控制或重力。', '',
              '本次覆盖摘要为 `' + doc['observed_digest'] + '`。', '']
    return '\n'.join(lines)


def atomic(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(HERE, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(doc):
    text = markdown(doc).encode()
    atomic(HERE/'FRESH_POSE19.md', text)
    atomic(HERE/'fresh_pose19.json', encode(dict(doc, markdown_sha256=sha(text))) + b'\n')


def selftest():
    """No simulation. Copy only signed reset records, then synthesize post-control test data in isolation."""
    import copy
    checks = []
    with tempfile.TemporaryDirectory(dir=HERE, prefix='.pose-test-') as tmp:
        root = Path(tmp)
        cache = root / 'probe.sqlite3'
        def seal(path, data):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(encode(dict(data=data, sha256=sig(data))))
        def fixture(cell, case, rotate=False, drift=False):
            key = f'{cell:03d}-000'
            source = signed(HERE/'reset_probes'/f'{cell:03d}.json')[0]['poses'][0]
            initial = {k:v for k,v in source.items() if k not in ('frame','construction_s','reset_s','scored')}
            if drift:
                initial['ncon'] += 1
            s = signed(RESULTS/'scenes'/(key+'.json'))[0]
            seal(root/'scenes'/(key+'.json'), s)
            task = initial['task']
            t = dict(cell=cell, benchmark='gr1', task=task, condition='tabletop', trial=0, env_seed=0,
                     noise_seed=42, limit=720, valid_ordinal=0, slot=0, B=1, scene_seed=0,
                     instruction=s['instruction'], initial_id=s['initial_id'], initial_obs=s['initial_obs'])
            ctrls = [dict(command=sig(i), state=sig(['state',case,i]), rng=initial['rng_sha256'],
                          camera_clock=[[i,0,0,0],[i+1,0,0,0]],done=False,reward_hex='0x0.0p+0') for i in range(720)]
            samples = {'0': initial}
            for n in (1,12):
                new = copy.deepcopy(initial)
                new.update(initial_id=ctrls[n-1]['state'], initial_id_match=False, sim_time_s=.5+n/20)
                if rotate and n == 12:
                    joint = next(iter(new['objects']['obj']['free_joints'].values()))
                    joint.update(qpos=joint['qpos'][:3]+[.5,.5,.5,.5], qvel=[.07,0,0,.9,0,0],
                                 speed_m_s=.07, spin_rad_s=.9)
                samples[str(n)] = new
            tr = dict(mode='test', cell=cell, trial=0, steps=len(ctrls), poses=samples, controls=ctrls,
                      plans=[s['fields']['video.ego_view'][2]] * 60)
            row = dict(round='gr1_fresh', domain='robocasa_gr1', route='E-'+case, id=key, mode='tabletop',
                       task=task, trial_index=0, trial=t, cell=cell, commands=[x['command'] for x in ctrls],
                       scene_digest=sig(s), pairing_key=sig(dict(scene=sig(s),trial={k:t[k] for k in PAIR})),
                       steps=len(ctrls), queries=60, plans=[dict(raw_sha256=s['initial_obs'])]*60,
                       render_mode='test', sim_trace=sig(tr))
            seal(root/case/'traces'/(sig(tr)+'.json'), tr)
            path = root/case/'rows'/(key+'.json')
            seal(path, row)
            return path, row, tr
        need(run(root, cache)[0]['status'] == 'PENDING', 'empty window')
        for case in CASES:
            fixture(0, case, case == 'P42')
        file, row, trace = fixture(6, 'BS2-42')
        doc, cold = run(root, cache)
        need(doc['coverage']['unique_resets'] == 2 and doc['coverage']['cross_case_pairs'] == 6
             and doc['coverage']['all_four'] == 1, 'dedup')
        need(doc['overall']['reset']['container']['objects'] == 1 and len(doc['tasks']) == 24, 'roles')
        s = doc['overall']['paths']['P42']['12']['obj']['stats']
        need(s['tilt_deg']['mean'] == 90 and s['speed_mm_s']['mean'] == 70
             and s['speed_change_mm_s']['mean'] > 68 and s['axis_body_vs_qpos_deg']['mean'] > 0, 'post-action')
        need('success' not in str(doc) and '000-000' in markdown(doc), 'diagnostics')
        refresh, warm = run(root, cache)
        need(refresh == doc and warm['cache_hits'] == 5, 'cache')
        need(run(root, cache, True)[0] == doc, 'full verification')
        def reject(label):
            try:
                run(root, cache)
            except (ValueError, FileNotFoundError):
                checks.append(label)
            else:
                raise ValueError('accepted invalid ' + label)
        tp = root/'BS2-42/traces'/(row['sim_trace']+'.json')
        original = tp.read_bytes()
        tp.write_bytes(original.replace(b'"steps":720', b'"steps":721'))
        reject('trace tamper after warm cache')
        tp.write_bytes(original)
        file.write_bytes(file.read_bytes().replace(b'"steps":720',b'"steps":721'))
        reject('row tamper')
        seal(file, row)
        trace['poses']['1']['initial_id'] = sig('wrong post-state')
        row['sim_trace'] = sig(trace)
        seal(root/'BS2-42/traces'/(row['sim_trace']+'.json'), trace)
        seal(file, row)
        reject('unbound control state')
        fixture(6, 'BS2-42')
        fixture(0, 'U36', drift=True)
        reject('same key with different reset')
        return dict(status='PASS', simulated=False, synthetic_rows=5, reset_unique=2,
                    rejected=checks, cold=cold, warm=warm)


def example_diagnostics():
    """Non-scoring source checks. Never call this from the live report path."""
    import audit_reset19
    source = audit_reset19.probes()
    static = source['poses']
    rankings = {}
    for name in ('obj', 'obj_container', 'container'):
        observed = []
        for key, r in static.items():
            if name not in r['objects']:
                continue
            obj = r['objects'][name]
            motion = list(obj['free_joint_motion'].values())
            observed.append(dict(id=key, task=pose.index()[key]['task'],
                                 instruction=pose.index()[key]['nonimage']['instruction'],
                                 tilt_deg=obj['post_reset_tilt_deg'], sample_deg=obj['spawn_tilt_deg'],
                                 axis_change_deg=obj['delta_axis_deg'],
                                 speed_m_s=motion[0][0] if motion else None,
                                 spin_rad_s=motion[0][1] if motion else None))
        rankings[name] = dict(n=len(observed), tilt_deg=stats(x['tilt_deg'] for x in observed),
                              speed_m_s=stats(x['speed_m_s'] for x in observed), objects=observed)
    pilot = FRESH/'checks/robocasa_gr1/pilot/native-fast-01'
    proofs = {}
    evidence = {}
    for mode in ('native', 'fast'):
        item, digest = signed(pilot/(mode+'.json'))
        row, trace = item['trajectory'], item['trace']
        need(item['scored'] is False and row['sim_trace'] == sig(trace) and trace['mode'] == mode, mode)
        scene = signed(RESULTS/'scenes'/(row['id']+'.json'))[0]
        entry = extract(row['route'][2:], row['id'], row, trace, scene)
        proofs[mode] = dict(row_id=row['id'], case=row['route'], pilot_digest=digest, trace=sig(trace),
                            pose_digest=sig(trace['poses']))
        obj = entry['values']['obj']
        for step, values in zip(TIMES, obj):
            raw = trace['poses'][step]['objects']['obj']
            free = next(iter(raw['free_joints'].values()))
            record = dict(zip(METRICS, values), xyz_m=free['qpos'][:3], wxyz=free['qpos'][3:])
            need(evidence.setdefault(step, record) == record, 'pilot position ' + step)
    need(proofs['native']['pose_digest'] == proofs['fast']['pose_digest'], 'pilot pose drift')
    return dict(scored=False, official_rows_included=0, script=SOURCE, pose=POSE,
                probe_digests=source['probe_files'], reset_count=len(static), reset=rankings,
                pilot=proofs, example=evidence, note='Unscored checks only. Pilot and reset probes are excluded from all fresh coverage.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='atomically refresh the two reports and private cache')
    parser.add_argument('--full', action='store_true', help='reverify each source even when unchanged')
    parser.add_argument('--selftest', action='store_true', help='use only temporary synthetic rows')
    parser.add_argument('--examples', action='store_true', help='check static reset probes and one unscored pilot only')
    args = parser.parse_args()
    if args.examples:
        print(json.dumps(example_diagnostics(), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.selftest:
        print(json.dumps(selftest(), sort_keys=True))
        return 0
    with open(__file__, 'rb') as handle:
        if args.publish:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            doc, timing = run(cache=HERE/'fresh_pose19.cache.sqlite3' if args.publish else None, full=args.full)
        except Exception as exc:
            doc = dict(status='BLOCKED', scored=False, reason=str(exc), source_sha256=SOURCE)
            if args.publish:
                publish(doc)
            print(json.dumps(doc, ensure_ascii=False))
            return 1
        if args.publish:
            publish(doc)
            print(json.dumps(dict(status=doc['status'], **doc['coverage'], **timing)))
        else:
            print(encode(doc).decode())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
