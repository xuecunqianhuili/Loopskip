"""Read the signed R17 commands, truncate to executed prefixes and align to R18A masks."""
import os
if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
    raise RuntimeError("Run R18A in its CPU-only environment with assertions enabled")
import argparse
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from section2 import BASE, C, EXPECTED, J, KEY, OUT, R, done, dump, sha

PATHS = ['P42'] + [''.join(map(str, p)) for p in itertools.combinations(range(1, 7), 3)]
GROUPS = ('A', 'D', '11_success', '00_fail', '10', '01', 'ALL')
CATEGORIES = ('close', 'open', 'multi', 'hold_close', 'hold_open', 'unknown')
EVENTS = CATEGORIES + ('change',)
WINDOWS = ('before', 'on', 'after', 'near', 'outside')
NA = 'NA'


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def fields():
    sources = {
        BASE / 'src/eval17.py': ['commands=bench.actions', 'proprio_sha256', 'self.chunk[j].copy()'],
        R.parent / 'R10F/src/adapter/harness.py': ['self.actions, self.frames = [], []', 'cmd = to_libero_actions(raw)', 'self._env.step(cmd.tolist())'],
        R.parent / 'R10F/src/adapter/eval_libero.py': ['SETTLING_STEPS = 30', 'np.sign(-(2.0 * actions[:, -1] - 1.0))'],
        Path('/home/shared/RoboSIM/vla-evaluation-harness/src/vla_eval/specs.py'): ['"binary_close_positive"'],
        Path('/home/jmguo/miniconda3/envs/easywam/lib/python3.10/site-packages/robosuite/models/grippers/panda_gripper.py'): ['-1 => open, 1 => closed']
    }
    references = {}
    for src, snippets in sources.items():
        lines = src.read_text().splitlines()
        refs = {s: [i for i, line in enumerate(lines, 1) if s in line] for s in snippets}
        assert all(refs.values()), (src, refs)
        references[str(src)] = dict(sha256=sha(src), source_lines=refs)
    return dict(
        source_checks=references,
        archive=str(BASE / 'recordings/wave_NNN.json'),
        fields={
            'commands': 'rows[slot].commands[step][0:7] 是环境收到的控制命令。末维为 FP32 sign(1−2g)，+1 闭合，−1 张开。稳定 30 步后动作日志清空。每局重置跨块比较。',
            'plans': 'rows[slot].plans[j] 的 8 行为映射后的规划命令。只统计 [8j,min(8j+8,steps))，逐字节比对 commands、action_sha256 和各 plan_sha256。',
            'call_trace': '真实请求 j 读取 call_trace[j].U 和 accepted，对照 active_slots、Gate 严格正判定、proposal 及 episodes.masks。规划和命令均从 0 编号。',
            'initial_state': '每局仅有稳定后的初始仿真状态，按 FP64 校验 initial_state_sha256。',
            'proprio_sha256': '本体含夹爪关节，但仅存每次规划的哈希。input_sha256 包括 contact_delta，即夹爪关节位移范数，未保留其值，不能用作接触标记。',
            'rgb_sha256': '双相机合并哈希。normalized_sha256 与 raw_plan_sha256 也只有摘要，不能反演。',
            'terminal': '每局一次终局标签和终止步，无连续任务谓词。'
        },
        interpretation='正式波中无动态夹爪本体数值、物体位姿、接触或子任务谓词。所有任务只描述夹爪命令。接近、抓取成功、搬运、释放、掉落均不可判定，抽屉等非典型任务不套用抓放阶段。',
        event_rules={
            'close': '执行块内恰一次变化至 +1', 'open': '执行块内恰一次变化至 −1',
            'multi': '同块至少两次变化', 'hold_close': '无变化且均为 +1', 'hold_open': '无变化且均为 −1',
            'unknown': '命令含 0 或块首前一命令为 0。全局第一条控制命令不与稳定动作比较。',
            'change': 'close、open、multi 的并集。每条执行命令与本局上一条比较，含块间边界。',
            'windows': 'before、on、after 是事件前一规划、当次、后一次。near 取三者并集，outside 是同组其他规划。每个类别及窗口内按局和规划去重，只在本局计数。不同事件或不同偏移窗可能交叠。',
            'overlap': 'near 中覆盖至少两个同类事件块的规划计入 overlap_plans，overlap_episodes 为涉及局数。window_hits 是去重前匹配次数，按事件块计，multi 也只计一块。',
            'rates': 'split_rate 为窗口内拆分数除以规划数，split_share 为窗口内拆分数除以该组总拆分数。bounce_rate 以窗口内 j≥2 的规划为机会，010 或 101 归到第三次规划。三连前两次可以在窗口外。',
            'limits': '命令发生在选路之后。仅描述轨迹，不能解释为选路前信息或阶段因果效应。各组均按机会汇总，长局贡献更大。'
        },
        timelines='按 0 起算，RLE 为起止规划序号（含两端）=类别。first_block_change 限相邻均拆分，first_changed_split_ignoring_gaps 忽略中间回退。夹爪变化以实际控制步编号，首次回跳按第三次规划。'
    )


def event(previous, block, start):
    changes = []
    unknown = previous == 0
    for i, value in enumerate(block, start):
        unknown |= value == 0
        if previous in (-1, 1) and value == -previous:
            changes.append((i, 'close' if value == 1 else 'open'))
        previous = value
    if unknown:
        label = 'unknown'
    elif len(changes) > 1:
        label = 'multi'
    elif changes:
        label = changes[0][1]
    else:
        label = 'hold_close' if previous == 1 else 'hold_open'
    return label, changes


def rle(values):
    s, out = 0, []
    for k, group in itertools.groupby(values):
        e = s + sum(1 for _ in group)
        out.append((str(s) if e == s + 1 else f'{s}-{e-1}') + '=' + str(k))
        s = e
    return ' '.join(out)


def first(xs):
    return next(iter(xs), NA)


def changes_str(changes):
    return ' '.join(f'{step}={name}' for step, name in changes) or NA


def summarize_episode(z, row, masks, group, index, events, changes, bounces, source):
    n = len(masks)
    split = [j for j, m in enumerate(masks) if m != 'P42']
    switches = [j for j in range(1, n) if masks[j] != masks[j - 1]]
    blocks = [j for j in switches if 'P42' not in masks[j - 1:j + 1]]
    diff = [j for i,j in zip(split, split[1:]) if masks[i] != masks[j]]
    return dict(
        **index, instruction=z['instruction'], **{k:z[k] for k in 'PBSR'},
        requests=n, steps=row['steps'], terminal=row['terminal'], terminal_plan=n-1,
        last_step=row['steps']-1, splits=len(split), first_split=first(split),
        masks_rle=rle(masks), single_path=int(len(set(masks)) == 1),
        used_other_than_123=int(any(masks[j] != '123' for j in split)),
        first_mask_change=first(switches), first_block_change=first(blocks),
        first_changed_split_ignoring_gaps=first(diff),
        first_jump=first(bounces), jump_plans=' '.join(map(str,bounces)) or NA,
        events_rle=rle(events), gripper_initial=int(row['commands'][0][-1]),
        gripper_change_steps=changes_str(changes), gripper_change_plans=' '.join(f'{j}={e}' for j,e in enumerate(events) if e in ('close','open','multi')) or NA,
        source_R17=source, json_pointer=f"/rows/{row['slot']}", action_sha256=row['action_sha256']
    )


def episode(z, row, w, slot):
    key = (row['suite'], str(row['task_id']), str(row['episode']), row['initial_state_sha256'])
    assert key == tuple(z[k] for k in KEY), key
    assert row['router_sha256'] == EXPECTED and row['case'] == 'R17' and not row['smoke']
    assert row['wave'] == w and row['slot'] == slot and row['H'] == row['E'] == 8
    assert digest(np.asarray(row['initial_state'], dtype='<f8')) == key[-1]
    masks = z['masks'].split()
    n, t = row['requests'], row['steps']
    assert n == len(masks) == int(z['requests']) == (t + 7) // 8 and t == int(z['steps']) > 0
    assert t <= (700 if row['suite'] == 'libero_10' else 400)
    assert int(z['R']) == int(row['success']) == int(row['terminal'] == 'success')
    g = z['group']
    assert g == {('00','1'):'A', ('00','0'):'00_fail', ('11','1'):'11_success', ('11','0'):'D'}.get((z['P']+z['B'],z['R']), z['P']+z['B'])
    for k in ('active_slots', 'call_trace', 'plan_sha256', 'proprio_sha256', 'rgb_sha256', 'input_sha256', 'raw_plan_sha256', 'normalized_sha256'):
        assert len(row[k]) == n
        if k.endswith('_sha256'):
            assert all(len(v) == 64 for v in row[k])
    source = f'../R17/recordings/wave_{w:03d}.json'
    assert Path(z['source_R17']).resolve() == Path(source).resolve()
    plans = np.asarray(row['plans'], dtype='<f4')
    cmds = np.asarray(row['commands'], dtype='<f4')
    assert plans.shape == (n, 8, 7) and cmds.shape == (t, 7) and np.isfinite(cmds).all()
    assert cmds.tobytes() == plans.reshape(-1, 7)[:t].tobytes() and digest(cmds) == row['action_sha256']
    assert [digest(p) for p in plans] == row['plan_sha256']
    grips = cmds[:, -1].tolist()
    assert set(grips) <= {-1,0,1}
    grips = list(map(int, grips))
    index = {**{k:z[k] for k in KEY}, 'wave':w, 'slot':slot, 'group':g}
    gates = ''.join('1' if m != 'P42' else '0' for m in masks)
    requests, changes, events, bounces = [], [], [], []
    for j, m in enumerate(masks):
        trace = row['call_trace'][j]
        assert slot in row['active_slots'][j] and m == (''.join(map(str, trace['U'])) or 'P42')
        assert math.isfinite(trace['gate']) and trace['accepted'] == (trace['gate'] > 0) == (m != 'P42')
        assert 1 <= trace['proposal'] <= 20
        assert not trace['accepted'] or m == PATHS[trace['proposal']]
        start, stop = j * 8, min(t, (j + 1) * 8)
        previous = grips[start - 1] if start else None
        label, variation = event(previous, grips[start:stop], start)
        events.append(label)
        changes.extend(variation)
        triad = gates[j-2:j+1] if j >= 2 else NA
        if triad in ('010','101'):
            bounces.append(j)
        requests.append(dict(**index, replan=j, start_step=start, stop_exclusive=stop, executed_steps=stop-start,
            mask=m, split=int(gates[j]), gate_triple=triad, bounce=int(triad in ('010','101')) if j >= 2 else NA,
            previous_command=previous if previous is not None else NA, first_command=grips[start], last_command=grips[stop-1],
            event=label, changes=len(variation), change_steps=changes_str(variation), source_R17=source))
    for j, req in enumerate(requests):
        req['preceding_event'] = events[j-1] if j else NA
        req['following_event'] = events[j+1] if j+1<n else NA
        req['change_window_hits'] = sum(e in ('close','open','multi') for e in events[max(0,j-1):j+2])
    assert [i for i,_ in changes] == [i for i in range(1,t) if grips[i-1]*grips[i] == -1]
    timeline = summarize_episode(z,row,masks,g,index,events,changes,bounces,source)
    return requests, timeline, Counter(grips)


def ratio(num, den):
    return num / den if den else None


def aggregate(requests):
    hits = defaultdict(Counter)
    for req in requests:
        g, eid = req['group'], (req['wave'], req['slot'])
        assert g in GROUPS[:-1]
        s, b = req['split'], req['bounce']
        eligible = b != NA
        bounce = int(b == 1)
        labels = (req['following_event'], req['event'], req['preceding_event'])
        def put(e, win, multiplicity):
            a = hits[g,e,win]
            a['episodes',eid] = 1
            a['plans'] += 1
            a['splits'] += s
            a['bounces'] += bounce
            a['bounce_opps'] += eligible
            a['window_hits'] += multiplicity
            if multiplicity > 1:
                a['overlap_plans'] += 1
                a['overlap_splits'] += s
                a['overlap_episodes',eid] = 1
        put('all', 'on', 1)
        for e in EVENTS:
            flags = [v in ('open','close','multi') if e == 'change' else e == v for v in labels]
            for win, match in zip(WINDOWS[:3], flags):
                if match:
                    put(e, win, 1)
            if any(flags):
                put(e, 'near', sum(flags))
            else:
                put(e, 'outside', 1)
    for (g,e,win), a in list(hits.items()):
        hits['ALL',e,win].update(a)
    summary = {}
    table = []
    for g in GROUPS:
        total = hits[g,'all','on']
        assert total['plans'] > 0
        summary[g] = {}
        for e in ('all',) + EVENTS:
            summary[g][e] = {}
            for win in (('on',) if e == 'all' else WINDOWS):
                a = hits[g,e,win]
                values = {k:a[k] for k in ('plans','splits','bounces','bounce_opps','window_hits','overlap_plans','overlap_splits')}
                for col in ('episodes','overlap_episodes'):
                    values[col] = sum(v for k,v in a.items() if isinstance(k,tuple) and k[0] == col)
                values.update(plan_share=ratio(a['plans'],total['plans']), split_rate=ratio(a['splits'],a['plans']),
                            split_share=ratio(a['splits'],total['splits']), bounce_rate=ratio(a['bounces'],a['bounce_opps']))
                summary[g][e][win] = values
                table.append(dict(group=g, event=e, window=win, **{k:(v if v is not None else NA) for k,v in values.items()}))
                assert a['splits'] <= a['plans'] and a['bounces'] <= a['bounce_opps'] <= a['plans']
            if e != 'all':
                assert hits[g,e,'near']['window_hits'] == sum(hits[g,e,w]['plans'] for w in WINDOWS[:3])
                for k in ('plans','splits','bounces','bounce_opps'):
                    assert hits[g,e,'near'][k] + hits[g,e,'outside'][k] == total[k]
        for k in ('plans','splits','bounces','bounce_opps'):
            assert sum(hits[g,e,'on'][k] for e in CATEGORIES) == total[k]
            assert sum(hits[g,e,'on'][k] for e in ('open','close','multi')) == hits[g,'change','on'][k]
    return summary, table


def analyze():
    assert event(None,[-1]*8,0) == ('hold_open',[])
    assert event(-1,[1,1],8) == ('close',[(8,'close')])
    assert event(1,[-1,1],16) == ('multi',[(16,'open'),(17,'close')])
    assert event(1,[0],8) == ('unknown',[])
    wfile = BASE / 'checks/waves_audit.json'
    assert sha(wfile) == done(BASE)['checks/waves_audit.json']
    wave_hashes = J(wfile)['per_wave_sha256']
    assert len(wave_hashes) == 500
    entries = C(OUT / 'episodes.csv')
    index = {(int(z['wave']),int(z['slot'])):z for z in entries}
    assert len(index) == len(entries) == len({tuple(z[k] for k in KEY) for z in entries}) == 2000
    requests, timelines = [], []
    counts = Counter()
    row_fields, trace_fields = set(), set()
    static_drifts = []
    coverage = fields()
    for w in range(500):
        src = BASE / 'recordings' / f'wave_{w:03d}.json'
        assert sha(src) == wave_hashes[src.name], src
        data = J(src)
        assert data['execution']['stage'] == 'formal' and len(data['rows']) == 4
        rows = {r['slot']:r for r in data['rows']}
        for slot in range(4):
            row, z = rows[slot], index[w,slot]
            row_fields.update(row)
            for t in row['call_trace']:
                trace_fields.update(t)
            recs, timeline, c = episode(z,row,w,slot)
            requests.extend(recs)
            counts.update(c)
            if z['group'] in ('A','D'):
                timelines.append(timeline)
            if timeline['single_path'] and recs[0]['mask'] in ('P42','123'):
                ref = 'P' if recs[0]['mask'] == 'P42' else 'B'
                if z[ref] != z['R']:
                    static_drifts.append((w,slot,ref))
    assert not static_drifts, ('Inspect same-mask outcomes before releasing the report', static_drifts)
    assert len(timelines) == 22
    groups, table = aggregate(requests)
    all_plans = groups['ALL']['all']['on']
    n, t = len(requests), sum(counts.values())
    assert (n, all_plans['splits'], all_plans['episodes']) == (40451,8489,2000)
    assert all_plans['bounce_opps'] == sum(max(int(z['requests'])-2,0) for z in entries)
    assert t == sum(r['executed_steps'] for r in requests) == sum(int(z['steps']) for z in entries)
    assert not (set(['contact_delta','robot0_gripper_qpos','states','contact','predicates','object_poses']) & (row_fields | trace_fields))
    coverage.update(sha256_wave_index=sha(wfile), sha256_episodes=sha(OUT / 'episodes.csv'),
        row_fields=sorted(row_fields), call_trace_fields=sorted(trace_fields),
        denominator=dict(episodes=len(entries), real_requests=n, control_steps=t, settling_steps_excluded=30*len(entries),
            truncated_last_plans=sum(r['executed_steps']<8 for r in requests), discarded_planned_steps=n*8-t,
            executed_positive=counts[1], executed_negative=counts[-1], executed_zero=counts[0],
            boundary_changes=sum(r['previous_command'] != NA and r['previous_command']*r['first_command']==-1 for r in requests),
            command_changes=sum(r['changes'] for r in requests)),
        unavailable_fraction=dict(commands_per_control_step=0, plans_per_request=0, masks_per_request=0,
             gripper_position_per_control_step=1, objects_per_control_step=1, contact_per_control_step=1, subtask_predicates_per_control_step=1,
             stabilized_state_per_episode=0, terminal_per_episode=0, proprio_hash_per_request=0, rgb_hash_per_request=0))
    summary = dict(groups=groups, denominators=coverage['denominator'], static_mask_outcome_conflicts=static_drifts,
                   timelines={g:dict(n=sum(r['group']==g for r in timelines),
                                     other_than_123=sum(r['used_other_than_123'] for r in timelines if r['group']==g),
                                     single_path=sum(r['single_path'] for r in timelines if r['group']==g)) for g in ('A','D')})
    return {'results/events_requests.csv':requests, 'results/timelines.csv':timelines, 'results/events_stats.csv':table,
            'results/events_summary.json':summary, 'checks/fields.json':coverage}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    data = analyze()
    for name, obj in data.items():
        dump(R / name, obj, args.verify)
    print('events verified' if args.verify else 'events saved', data['checks/fields.json']['denominator'])
