"""One read-only training snapshot, published by the v2 controller. No model imports."""
import json
import os
import time
from datetime import datetime, timedelta
from itertools import islice
from window19 import summarize,describe

from base19 import B, DOMAINS, GB, SWITCH, stamp, write, log, flushdir, sha


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def _markdown(path, lines):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}')
    with tmp.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    flushdir(path.parent)


def _pick(obj, *keys):
    return {k: obj[k] for k in keys if k in obj}


def _hour_totals(root, live, now):
    # A completed supervisor can be present in both the last poll and the ledger.
    by_job = {j['job']: (j['kind'], max(0, now-j['since'])*len(j['devices'])/3600
                        if 'since' in j else j.get('gpu_hours', 0))
              for j in live if j.get('job') and j.get('devices')}
    ledger = root/'logs/jobs.jsonl'
    if ledger.exists():
        with ledger.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    break
                j = json.loads(line)
                if j.get('devices'):
                    by_job[j['job']] = (j['kind'], j.get('gpu_hours', j.get('seconds', 0)*len(j['devices'])/3600))
    hours = dict(train=0., text=0., ahead=0.)
    for k, h in by_job.values():
        hours[k] = hours.get(k, 0.) + h
    return dict(training=hours['train'], encoding=hours['text']+hours['ahead'],
                total=sum(hours.values()), by_kind=hours)


def _coverage(root, plan, step):
    import numpy as np
    cursor = np.load(root/'plans/cursors.npy', mmap_mode='r', allow_pickle=False)[step].tolist()
    counts, modes = {}, {}
    for key, n in zip(plan['stratum_order'], cursor, strict=True):
        meta = plan['strata'][key]
        m = meta['total']
        mode = key.split('/')[-1] if root.name=='robotwin' else 'tabletop'
        counts[key] = dict(positions=n, windows=m, unique=min(n, m), passes=n//m, cursor=n%m,
                           repeat_fraction=1-min(n, m)/n if n else 0.)
        row = modes.setdefault(mode, dict(positions=0, windows=0, unique=0, episodes=0, strata=0))
        row['positions'] += n
        row['windows'] += m
        row['unique'] += min(n, m)
        row['episodes'] += meta['episodes']
        row['strata'] += 1
    s, m = step*GB, plan['windows']
    u = sum(x['unique'] for x in modes.values())
    # The audited prefix already reaches every trajectory. Each layer consumes
    # its unused permutation tail before another pass can begin.
    episodes = plan['coverage'][str(SWITCH)]['episodes']
    if (sum(cursor) != s or u != min(s, m) or episodes != sum(x['episodes'] for x in modes.values())
            or m != sum(x['windows'] for x in modes.values())):
        raise ValueError('schedule and coverage counts disagree')
    for x in modes.values():
        x.update(coverage=x['unique']/x['windows'], repeat_fraction=1-x['unique']/x['positions'])
    row = dict(positions=s, windows=m, unique=u, coverage=u/m, repeat_fraction=1-u/s,
               epochs=s/m, full_passes=min(x['passes'] for x in counts.values()),
               all_windows=u==m, episodes=episodes, modes=modes, strata=counts, cursor=cursor)
    stored = plan['coverage'].get(str(step))
    if stored:
        if any(row[k] != stored[k] for k in ('unique', 'positions', 'episodes', 'cursor', 'full_passes')):
            raise ValueError('milestone coverage mismatch')
        row['future'] = stored['future']
    return row


def _metrics(rec):
    if not rec:
        return {}
    row = _pick(rec, 'global_step', 'beijing', 'main', 'future', 'n', 'n_future', 'n_sc', 'g_main',
                'g_future', 'g_head', 'lr', 'delta_l2', 'head_delta', 'samples_s', 'last_100_samples_s',
                'step_s', 'eta_s', 'eta_bjt', 'raw_wait_s', 'wait_and_encode_s', 'last_100_wait_fraction',
                'last_100_cached', 'vae_cached', 'devices', 'world', 'job', 'sample_key')
    if rec.get('n') and 'n_future' in rec:
        row['valid_label_rate'] = rec['n_future']/rec['n']
    for kind in ('alloc_mib','reserved_mib'):
        row['peak_'+kind] = max((g.get(kind, 0) for g in rec.get('devices', [])), default=None)
    return row


def _saved_update(root, n):
    row = _read(root/'checks'/f'update_{n:06}.json')
    if row:
        return row
    # A crash may follow latest.json publication but precede the per-step summary.
    ledger = root/'logs/updates.jsonl'
    if ledger.exists() and n>SWITCH:
        with ledger.open('rb') as stream:
            raw = next(islice(stream, n-SWITCH-1, None), b'')
        if raw.endswith(b'\n'):
            row = json.loads(raw)
            if row.get('global_step')==n and row.get('n')==GB and row.get('positions')==GB*n:
                return row
    return {}


def _milestones(root, plan, step, saved):
    rows = []
    for i, n in enumerate([SWITCH+1, SWITCH+100, *plan['milestones']]):
        row = dict(step=n, name=['首步','续训 100 步','1 epoch','2 epoch','3 epoch'][i], status='PENDING')
        if n <= saved:
            c = root/'checks'
            update = _saved_update(root, n)
            row.update(status='RECORDED' if update.get('global_step')==n else 'MISSING',
                       update=_metrics(update), coverage=plan['coverage'][str(n)])
            if i >= 2:
                ck = root/'checkpoints'
                pointer = _read(ck/f'epoch_{i-1}.json')
                probe = _read(c/f'probe_{n:06}.json')
                present = (pointer.get('step') == n and all(pointer.get(k) and (ck/pointer[k]).is_file()
                           for k in ('file', 'ema')) and pointer.get('sha256') and pointer.get('ema_sha256'))
                row.update(checkpoint=pointer, probe=_metrics(probe))
                if not present or probe.get('step') != n:
                    row['status'] = 'MISSING'
        elif n <= step:
            row['status'] = 'SAVING'
        rows.append(row)
    return rows


def _summary(d, live, issues, now):
    root = B/d
    run, ck, c = root/'run', root/'checkpoints', root/'checks'
    kinds = [j['kind'] for j in live]
    info = dict(domain=d, accepted=False, issues=list(issues), stage='准备资产', jobs=kinds,
                gpu_hours=_hour_totals(root, live, now),
                gpu_uuids=[g['uuid'] for j in live for g in j.get('devices', [])],
                decode=_read(run/'decode.json'), text=_read(run/'text.json'), ahead=_read(run/'ahead.json'))
    plan = _read(root/'plans/schedule.json')
    sw = _read(c/'switch.json')
    if not plan or sw.get('status')!='PASS':
        info['issues'].append('等待训练计划与切换点核验')
        return info
    if (sw['effective'] != SWITCH or sw['cursor'] != GB*SWITCH or sw['windows'] != plan['windows']
            or plan['batch'] != GB or plan['bench'] != d):
        raise ValueError('switch and schedule mismatch')
    pointer = _read(ck/'latest.json') or sw['latest']
    saved, end = pointer['step'], plan['steps']
    rec = _read(run/'progress.json')
    training = any(j['kind']=='train' and (j.get('job')==rec.get('job') or
                   (j.get('adopted') and j.get('pid') in {g.get('pid') for g in rec.get('devices', [])}))
                   for j in live)
    n = max(saved, rec.get('global_step', saved)) if training else saved
    if not SWITCH <= saved <= n <= end:
        raise ValueError('checkpoint or progress outside schedule')
    if n == SWITCH:
        rec = sw['last']
    elif rec.get('global_step') != n:
        rec = _saved_update(root, n)
    if rec and (rec['global_step'] != n or rec['positions'] != n*GB or rec['n'] != GB):
        raise ValueError('progress outside effective update ledger')
    run_id = next((j['job'] for j in live if j['kind']=='train'), rec.get('job') if n>SWITCH else None)
    if training:
        run_id = rec.get('job')
    gate = _read(c/f'gate-{run_id}.json') if run_id else {}
    info['gate'] = _pick(gate, 'status', 'date', 'origin', 'formal_updates', 'world', 'old_world', 'micro',
                         'topology', 'restored', 'vae')
    marks = _milestones(root, plan, n, saved)
    info['hundred_updates']=[]
    for m in [SWITCH+100,*plan['milestones']]:
        if m<=saved and (c/f'readback_{m:06}.json').exists():
            try:
                info['hundred_updates'].append(summarize(root,m,end))
            except (OSError,ValueError,KeyError,AssertionError) as exc:
                info['issues'].append(f'{m} 步汇总待复核 {exc!r}')
    missing = [x['name'] for x in marks if x['status']=='MISSING']
    if missing:
        info['issues'].append('存档或阶段记录缺失 ' + '、'.join(missing))
    tests = _read(c/'accept_train.json')
    reload = _read(c/'merge.json')
    weights = root/'weights'
    matrices = _read(c/'matrices.json')
    manifest = _read(weights/'manifest.json')
    exported = (saved==end and (weights/'F3ep_merged.pt').is_file() and (weights/'dataset_stats.json').is_file()
                and matrices.get('status')=='PASS' and matrices.get('bench')==d)
    verified = bool(exported and reload.get('status')=='PASS' and reload.get('step')==end
                    and reload.get('sha256')==matrices.get('sha256') and reload.get('checkpoint')==pointer['sha256']
                    and manifest.get('verification_sha256')==sha(c/'merge.json'))
    audited = bool(verified and tests.get('status')=='PASS' and tests.get('steps')==end
                   and tests.get('weight')==reload and tests.get('manifest_sha256')==sha(weights/'manifest.json')
                   and not missing)
    accepted = audited and not live
    speed = rec.get('last_100_samples_s', rec.get('samples_s')) if n>SWITCH else None
    eta = rec.get('eta_bjt') if training and speed and n<end else None
    if audited:
        stage = '已验收' if accepted else '清退作业'
    elif saved==end:
        stage = '最终审计' if verified else '离线重载' if exported else '合并 EMA'
    elif 'train' in kinds:
        stage = '有效训练' if training and n>SWITCH else '恢复与自检'
    elif kinds:
        stage = '准备 ' + '、'.join(kinds)
    else:
        stage = '等待调度'
    next_save = min((m for m in [SWITCH+1,SWITCH+100,*plan['milestones'],(n//500+1)*500] if m>n),default=end)
    boundary = min(end, next_save)
    boundary_eta = None
    if training and speed and rec.get('beijing') and n<end:
        boundary_eta = (datetime.fromisoformat(rec['beijing']) +
                        timedelta(seconds=(boundary-n)*GB/speed)).isoformat(timespec='seconds')
    info.update(stage=stage, start=SWITCH, step=n, saved_step=saved, target=end, positions=n*GB,
                remaining_updates=end-n, remaining_samples=(end-n)*GB, epochs=n*GB/plan['windows'],
                coverage=_coverage(root, plan, n), checkpoint=pointer, milestones=marks,
                batch=GB, horizon=plan['H'], replan=plan['E'], origin=sw['origin'],
                lr_schedule=_pick(sw['lr'],'origin_lr','warmup_updates','warm_lr','final_lr','final'),
                lr=rec.get('lr'), samples_s=speed, eta_bjt=eta, last_update=_metrics(rec),
                next_regular_save=boundary if n<end else None, next_regular_save_eta_bjt=boundary_eta,
                switch_action=_read(c/'switch_action.json').get('status'),
                exported=exported, reloaded=verified, audited=audited, accepted=accepted,
                validation=_pick(reload,'sha256','stats_sha256','dtype','threshold','max_abs_error',
                                 'action_max_abs_error','seed','input_sha','pid','load_command','status'),
                audit=_pick(tests,'time','status','samples_per_compute_second','wait_fraction','log_sha256'))
    if audited:
        info['samples_s'] = tests.get('samples_per_compute_second')
    return info


def _fmt(value, spec='.4g'):
    return format(value, spec) if isinstance(value, (int, float)) else '—'


def _stages(row):
    if not row.get('coverage'):
        return []
    cov = row['coverage']
    lines = [
        f"R13B 已验签起点为 {row['start']} 步。当前可恢复至 {row['saved_step']} 步，"
        f"已消费 {row['positions']:,} 个窗口，余 {row['remaining_samples']:,} 个。"
        f"切换点动作核对 {row.get('switch_action') or '待完成'}。",
        f"全量训练集有 {cov['windows']:,} 个窗口，已见 {cov['unique']:,} 个。"
        f"唯一覆盖 {cov['coverage']:.4%}，重复 {cov['repeat_fraction']:.4%}，"
        f"完整遍历 {cov['full_passes']} 次，轨迹覆盖 {cov['episodes']:,} 条。",
        '',
        '|模式|抽取|唯一窗口 / 总窗口|重复率|轨迹|分层|',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for mode, x in cov['modes'].items():
        lines.append(f"|{mode}|{x['positions']:,}|{x['unique']:,} / {x['windows']:,}|{x['repeat_fraction']:.4%}|"
                     f"{x['episodes']:,}|{x['strata']}|")
    lines += ['', '下表的损失与梯度来自当步更新。探针使用固定训练样本，仅诊断数值健康。',
              '', '|阶段|累计步|记录|主 / 辅损失|有效标签率|主 / 辅 / 头梯度|LoRA / 头 LR|峰值分配 / 保留 MiB|'
                  '样本每秒|等待与编码占比|ETA 北京|',
              '|---|---:|---|---|---:|---|---|---|---:|---:|---|']
    for mark in [dict(name='最近', step=row['step'], status='R13B' if row['step']==SWITCH else '有效',
                      update=row['last_update']), *row['milestones']]:
        x = mark.get('update', {})
        def values(*ks):
            return ' / '.join(_fmt(x.get(k)) for k in ks)
        rates = ' / '.join(_fmt(v,'.8g') for v in x.get('lr', [])) or '—'
        speed = _fmt(x.get('last_100_samples_s', x.get('samples_s')))
        eta = x.get('eta_bjt') if mark['step']>SWITCH and mark['step']<row['target'] else None
        lines.append(f"|{mark['name']}|{mark['step']}|{mark['status']}|{values('main','future')}|"
                     f"{_fmt(x.get('valid_label_rate'),'.2%')}|{values('g_main','g_future','g_head')}|{rates}|"
                     f"{values('peak_alloc_mib','peak_reserved_mib')}|{speed}|"
                     f"{_fmt(x.get('last_100_wait_fraction'),'.2%')}|{eta or '—'}|")
    lines += describe(row.get('hundred_updates',[]))
    for mark in row['milestones'][2:]:
        if not mark.get('probe'):
            continue
        probe, ck = mark['probe'], mark['checkpoint']
        lines += ['', f"- {mark['name']} 探针主损失 {_fmt(probe.get('main'))}，辅助损失 {_fmt(probe.get('future'))}。"
                      f"完整断点 `{ck.get('file','缺失')}`，EMA `{ck.get('ema','缺失')}`。"]
    check = row['validation']
    if check:
        lines += ['', f"离线重载 {check.get('status','待完成')}，精度 {check.get('dtype','待查')}，"
                      f"最大前向误差 {_fmt(check.get('max_abs_error'))}，最大动作误差 {_fmt(check.get('action_max_abs_error'))}，"
                      f"阈值 {_fmt(check.get('threshold'))}。",
                  '', f"权重 SHA-256 `{check.get('sha256','待查')}`，统计量 SHA-256 `{check.get('stats_sha256','待查')}`。"]
    return lines


def _report(st, names, path):
    lines = ['# R19B v2 离线续训与权重导出', '',
             f"北京时间 {st['heartbeat']}。本轮没有闭环成功率结果。", '',
             '|域|阶段|起点 → 当前 / 目标步|累计 epoch|余更新|样本每秒|ETA 北京|训练 / 独立编码卡时|导出 / 重载|',
             '|---|---|---|---:|---:|---:|---|---|---|']
    for d in names:
        x = st['domains'][d]
        h = x.get('gpu_hours', {})
        lines.append(f"|{d}|{x['stage']}|{x.get('start','—')} → {x.get('step','—')} / {x.get('target','—')}|"
                     f"{_fmt(x.get('epochs'),'.6f')}|{x.get('remaining_updates','—')}|{_fmt(x.get('samples_s'))}|"
                     f"{x.get('eta_bjt') or '—'}|{_fmt(h.get('training'),'.4f')} / {_fmt(h.get('encoding'),'.4f')}|"
                     f"{'已有' if x.get('exported') else '待完成'} / {'通过' if x.get('reloaded') else '待完成'}|")
    lines += ['', '本轮按作业计卡时，同卡并发的时段分别计入各作业。训练卡内分时编码计入训练，独立编码包含 VAE 与文本。'
                  '运行中显示当前作业最近至多 100 步的吞吐，ETA 用当前作业实测均速。验收后显示全程有效更新的计算吞吐。']
    for d in names:
        x = st['domains'][d]
        lines += ['', '## ' + d, '']
        if x['issues']:
            lines += ['- ' + str(v) for v in x['issues']] + ['']
        if x.get('stall'):
            lines += [x['stall']['brief'], '']
        if x.get('jobs'):
            lines += [f"作业 {', '.join(x['jobs'])}。{', '.join(x['gpu_uuids']) or '未占卡'}。", '']
        lines += _stages(x)
    lines += ['', '逐层游标、PID、物理 UUID 与最近自检见 `STATUS.json`。'
                  '分域的 `checks/` 保存验签和探针，`checkpoints/epoch_*.json` 索引永久断点和 EMA。'
                  '恢复与证据口径见 ' + ('`RUNBOOK.md`。' if path.parent==B else '`../RUNBOOK.md`。')]
    _markdown(path, lines)


def _stall(st, row, prev, now):
    # A heartbeat, a fresh worker or repeated failed replays must not reset the timer.
    progress = [row.get('step', 0), int(row.get('exported', False)), int(row.get('reloaded', False)),
                int(row.get('audited', False))]
    old = prev.get('progress_high_water', [])
    since = now if progress > old else prev.get('last_progress_unix', now)
    age = max(0, int(now-since))
    row.update(progress_high_water=max(progress, old), last_progress_unix=since, no_progress_seconds=age)
    if row['accepted'] or age < 900:
        return
    last = prev.get('stall', {}).get('published_unix', 0)
    need = st['minimum_mib']
    by_role = {}
    if isinstance(need, dict):
        for key, floor in need.items():
            if isinstance(floor, (int,float)):
                by_role[key] = {str(g['id']): max(0, floor-g.get('available_mib',g['free_mib'])) for g in st['gpus']
                                if isinstance(g.get('free_mib'), (int,float))}
        need = need.get(row['domain'], need.get('train'))
    if isinstance(need, dict):
        need = need.get('train')
    free, gaps = {}, {}
    for g in st['gpus']:
        free[str(g['id'])] = g.get('free_mib')
        if isinstance(need, (int,float)) and isinstance(g.get('free_mib'), (int,float)):
            gaps[str(g['id'])] = max(0, need-g.get('available_mib',g['free_mib']))
    short = '，'.join(f"{i} 卡余 {v}，差 {gaps.get(i,'未知')}" for i,v in free.items()) or '无设备快照'
    next_task = row['stage'] if row.get('remaining_updates')==0 else '复查资源、训练依赖与可信断点'
    detail = '，'.join(str(v) for v in row['issues']) or row['stage']
    release = st['next_release'] or '未知'
    brief = (f"{row['domain']} 已 {age//60} 分钟未推进。{detail}。训练单卡门槛 {need or '待测'} MiB。"
             f"{short} MiB。缺口已计入在跑作业尚未达到峰值的显存。已知释放时间 {release}。下一步{next_task}。")
    row['stall'] = dict(brief=brief, free_mib=free, gap_mib=gaps, gap_by_kind_mib=by_role, next_release=release,
                        published_unix=now if now-last>=900 else last)
    if now-last>=900:
        log(B/'logs/stalls.jsonl', dict(heartbeat=st['heartbeat'], domain=row['domain'],
            stage=row['stage'], step=row.get('step'), gpus=st['gpus'], **row['stall']))
        print(st['heartbeat'], brief, flush=True)


def publish(rows, active, issues, allocation):
    """Called only by the unique controller. Returns the top-level STATUS snapshot."""
    now, when = time.time(), stamp()
    current = list(active.values()) if isinstance(active, dict) else list(active)
    try:
        old = _read(B/'STATUS.json').get('domains', {})
    except (ValueError, OSError):
        old = {}
    controller = allocation.get('controller', os.getpid())
    st = dict(heartbeat=when, pid=controller, controller=controller, domains={}, active=current,
              gpu_uuids=sorted({g['uuid'] for j in current for g in j.get('devices', [])}),
              gpus=rows, allocation=allocation, issues=issues, scope='offline_only', closed_loop_results=None)
    for key, default in dict(demand=0, borrowed=[], reserved=[], minimum_mib=None,
                             minimum_gpus=1, next_release=None, ready_tasks=[]).items():
        st[key] = allocation.get(key, default)
    for d in DOMAINS:
        live = [j for j in current if j.get('domain')==d]
        flags = issues.get(d, []) if isinstance(issues, dict) else issues
        try:
            row = _summary(d, live, flags if isinstance(flags, list) else [flags] if flags else [], now)
        except (KeyError, ValueError, OSError, IndexError, TypeError) as exc:
            row = dict(domain=d, accepted=False, stage='核查训练记录', issues=[str(exc)])
        prev = old.get(d, {})
        _stall(st, row, prev, now)
        state = [row['stage'], [j.get('job') for j in live],
                 [m['status'] for m in row.get('milestones', [])], row.get('switch_action'), row.get('gate', {}).get('status'), row['issues']]
        row.update(heartbeat=when, pid=controller, controller=controller, phase_key=state)
        if prev.get('phase_key') != state:
            before = {m['step']: m['status'] for m in prev.get('milestones', [])}
            changed = [m for m in row.get('milestones', []) if m['status']!='PENDING'
                       and before.get(m['step']) != m['status']]
            log(B/'logs/changes.jsonl', dict(heartbeat=when, domain=d, stage=row['stage'], step=row.get('step'),
                phase_key=state, last_update=row.get('last_update'), gpu_uuids=row.get('gpu_uuids'),
                milestone_changes=changed))
        st['domains'][d] = row
    occupied = [g['uuid'] for g in rows if any(z.get('owner')=='R19B' for z in g.get('processes', []))]
    complete = all(x['accepted'] for x in st['domains'].values())
    done = bool(complete and not current and not occupied and allocation.get('accepted',True))
    st['gpu_uuids'] = sorted(set(st['gpu_uuids']).union(occupied))
    st.update(accepted=done, occupied_uuids=occupied,
              stage='已验收' if done else '清退作业' if complete else allocation.get('phase','离线续训'))
    for d in DOMAINS:
        write(B/d/'STATUS.json', dict(st['domains'][d], active=[j for j in current if j.get('domain')==d],
                                      allocation=allocation))
        _report(st, [d], B/d/'RETURN.md')
    _report(st, DOMAINS, B/'RETURN.md')
    write(B/'STATUS.json', st)
    return st
