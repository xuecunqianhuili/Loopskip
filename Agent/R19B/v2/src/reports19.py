"""One read-only training snapshot, published by the v2 controller. No model imports."""
import json
import os
import time
from datetime import datetime, timedelta, timezone
import math
from itertools import islice
from window19 import summarize,describe

from base19 import B, GB, SWITCH, stamp, write, log, flushdir, sha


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


GR1 = 'robocasa_gr1'
WINDOW_SECONDS = 1200
BASELINES = {'two_gpu': 13.991, 'four_gpu': 25.748}
BJT = timezone(timedelta(hours=8))


def bjt(t):
    return datetime.fromtimestamp(t, BJT).isoformat(timespec='seconds')


def paused_receipt():
    # No manifest, process, cache, data or checkpoint under the paused domain is opened.
    paths = ('robotwin.pause_verified.json', 'robotwin.paused.json')
    for name in paths:
        try:
            proof = _read(B/'control'/name)
        except (ValueError, OSError):
            continue
        if proof:
            return dict(automatic_resume=False, source='control/'+name,
                        verification=_pick(proof,'status','time','request','automatic_resume','verified'))
    return dict(automatic_resume=False, source=None)


def _recent_rows(path):
    # Read the append-only ledger backwards, skipping only a partial tail.
    with path.open('rb') as f:
        pos = f.seek(0,2)
        carry = b''
        first = True
        while pos:
            length = min(pos, 1 << 20)
            pos -= length
            f.seek(pos)
            parts = (f.read(length)+carry).split(b'\n')
            if first:
                parts.pop()
                first = False
            carry = parts.pop(0) if pos else b''
            for line in reversed(parts):
                yield json.loads(line)


def comparisons(speed):
    return {key:dict(samples_s=base, steps_per_hour=base*3600/GB, speedup=speed/base, delta_samples_s=speed-base,
                     delta_steps_per_hour=(speed-base)*3600/GB,
                     relative_change=speed/base-1) for key,base in BASELINES.items()}


def wall_window(root, step, now, marks):
    """Count complete effective ledger rows in the real interval (now-1200, now]."""
    if root.name!=GR1:
        raise ValueError('GR1 only')
    start = now-WINDOW_SECONDS
    rows = []
    preceding = 0
    if step>SWITCH:
        expected = step
        later = None
        for r in _recent_rows(root/'logs/updates.jsonl'):
            i = r['global_step']
            if i>step:  # uncommitted tail or a concurrent next update
                continue
            ts = datetime.fromisoformat(r['beijing']).timestamp()
            if i!=expected or r['step']!=i or r['n']!=GB or r['positions']!=i*GB or (later and ts>later):
                raise ValueError(f'{i} 步的时间或样本游标不连续')
            if ts<=start-WINDOW_SECONDS:
                break
            if ts<=start:
                preceding += 1
            elif ts<=now:
                rows.append(r)
            expected -= 1
            later = ts
        else:
            if expected!=SWITCH:
                raise ValueError('有效更新记录缺失')
    count = len(rows)
    speed = count*GB/WINDOW_SECONDS
    seconds = sum(r['step_s'] for r in rows)
    wait = sum(r['wait_and_encode_s'] for r in rows)
    raw = sum(r['raw_wait_s'] for r in rows)
    compute = count*GB/seconds if seconds>0 else None
    if not all(math.isfinite(x) and x>=0 for x in (seconds,wait,raw)):
        raise ValueError('计时记录无效')
    eta = []
    for k, mark in enumerate(marks,1):
        left = max(0, mark-step)
        t = left*GB/speed if left and speed else None
        eta.append(dict(epoch=k,step=mark,remaining_updates=left,reached=step>=mark,
                        eta_seconds=t,eta_bjt=bjt(now+t) if t else None))
    segments = {'等待原始批次':raw, '批次装载与编码':max(0,wait-raw),'训练与同步':max(0,seconds-wait),
                '更新间隔和停顿':max(0,WINDOW_SECONDS-seconds)}
    delta = count-preceding
    return dict(start_bjt=bjt(start),end_bjt=bjt(now),duration_s=WINDOW_SECONDS,
                first_step=rows[-1]['step'] if count else None,last_step=rows[0]['step'] if count else None,
                updates=count,samples=count*GB,steps_per_hour=count*3600/WINDOW_SECONDS,
                samples_s=speed,baselines=comparisons(speed),compute_samples_s=compute,
                previous_updates=preceding,delta_updates=delta,delta_samples=delta*GB,
                delta_steps_per_hour=delta*3600/WINDOW_SECONDS,delta_samples_s=delta*GB/WINDOW_SECONDS,
                relative_change=delta/preceding if preceding else None,
                bottleneck=max(segments,key=segments.get),time_components_s=segments,
                compute_baselines=comparisons(compute) if compute else None,
                measured_step_s=seconds,wait_and_encode_s=wait,raw_wait_s=raw,
                wait_fraction=wait/seconds if seconds else None,
                cache_hits=sum(bool(r['vae_cached']) for r in rows),
                jobs=sorted({r['job'] for r in rows}),worlds=sorted({r['world'] for r in rows}),
                milestone_eta=eta)


def fixed_probe(root, plan, saved):
    if root.name!=GR1:
        raise ValueError('GR1 only')
    n = max([saved//500*500, *[k for k in plan['milestones'] if k<=saved]])
    if n<=SWITCH:
        return {}
    path = root/'checks'/f'probe_{n:06}.json'
    p = _read(path)
    if (not p or p['step']!=n or p['batch']!=plan['probe_zero_based'] or not p['training_only']
            or p['n']!=GB or not 0<p['n_future']<=GB
            or not all(math.isfinite(p[k]) for k in ('main','future','loss','g_main','g_future','g_head'))
            or min(p[k] for k in ('g_main','g_future','g_head'))<=0):
        raise ValueError(f'第 {n} 步固定训练探针无效或缺档')
    import numpy as np
    w = np.load(root/'plans/windows.npy',mmap_mode='r',allow_pickle=False).reshape(-1,GB)
    if p['n_future']!=int(w[p['batch']]['future'].sum()):
        raise ValueError('固定探针与采样计划不符')
    return dict(sha256=sha(path),**_pick(p,'step','batch','training_only','main','future','loss','g_main',
                'g_future','g_head','n_future','valid_fraction','n','physical_mae','zero_change_mse'))


def _device_summary(jobs):
    return {k:[g['id'] for j in jobs if j['kind']==k for g in j.get('devices',[])]
            for k in ('train','ahead','fill')}


def card_line(roles):
    return '，'.join(label+(' '+', '.join(map(str,roles[k])) if roles.get(k) else '未启用')
                    for k,label in [('train','训练卡'),('ahead','VAE 主编码卡'),('fill','VAE 补充编码卡')])


def window_line(w):
    if not w:
        return '近 20 分钟的有效更新记录待核验'
    b = w['baselines']
    return (f"近 20 分钟 +{w['updates']} 步，{w['steps_per_hour']:.1f} 步/小时，{w['samples_s']:.3f} 样本/秒，"
            f"较双卡 13.991 为 {b['two_gpu']['relative_change']:+.1%}，"
            f"较四卡 25.748 为 {b['four_gpu']['relative_change']:+.1%}")


def eta_line(eta):
    def show(mark):
        return '已到达' if mark['reached'] else mark['eta_bjt'] or '待测'
    return '、'.join(f"{item['epoch']} 轮 {show(item)}" for item in eta)


def vae_state(root, n, target, now, window, jobs):
    key = _read(root/'checks/scale.json').get('signature')
    if not key or len(bytes.fromhex(key))!=32:
        return {}
    loc = root/'cache/visual'/key
    buffered = set()
    # Retain timestamps for a full window despite checkpoint-driven cache collection.
    receipt=root/'run/vae_publications.json'
    previous=_read(receipt)
    first=previous.get('observed_since',now)
    last={name:t for name,t in previous.get('signed_batches',{}).items() if now-WINDOW_SECONDS<t<=now}
    for p in loc.glob('*.ok'):
        if not p.stem.isdigit():
            continue
        try:
            t = p.stat().st_mtime
        except FileNotFoundError:
            continue
        idx = int(p.stem)
        if n<=idx<min(n+33,target):
            buffered.add(idx)
        if SWITCH<=idx<target and now-WINDOW_SECONDS<t<=now:
            last[p.stem]=t
    published=len(last)
    if root==B/GR1:
        write(receipt,dict(observed_since=first,updated=now,signed_batches=last))
    depth = 0
    while n+depth in buffered:
        depth += 1
    producers = {}
    for k in ('ahead','fill'):
        j = next((j for j in jobs if j['kind']==k),None)
        e = _read(root/'run'/(k+'.json'))
        producers[k] = dict(active=bool(j),current=bool(j and j['pid']==e.get('pid')),
                        **_pick(e,'pid','uuid','time','samples_s','count','index','encode_s','reserved_mib'))
        memo=_read(root/'run'/('latent_'+k+'.json'))
        if j and j['job']==memo.get('job'):
            producers[k]['single_frames']=memo.get('stats',{})
    raw=_read(root/'run/rgb_reuse.json')
    decode=_read(root/'run/decode.json')
    if not raw or raw.get('pid')!=decode.get('pid'):raw={}
    elif raw.get('elapsed'):
        raw['samples_s_including_throttle']=raw['packets']*GB/raw['elapsed']
        raw['ready_ahead']=max(0,decode['latest']-n+1)
        # The parent may find the second packet already committed. Measure
        # ordered pairs by the later seal time of each pair.
        last_pair=raw['index']-raw['packets']%2
        if raw['packets']>=32:
            def committed(k):
                source=root/'cache/raw'/decode['source']
                return max((source/f'{i:06}.json').stat().st_mtime for i in (k-1,k))
            try:
                seconds=committed(last_pair)-committed(last_pair-30)
                if seconds>0:raw['last_30_samples_s']=30*GB/seconds
            except FileNotFoundError:pass
    count = window['updates']
    width = max(0,min(33,target-n))
    return dict(producers=producers,raw=raw,published_batches=published,production_samples_s=published*GB/WINDOW_SECONDS,
                consumed_batches=count,consumption_samples_s=window['samples_s'],
                cached_batches=window['cache_hits'],hit_rate=window['cache_hits']/count if count else None,
                buffered_batches=len(buffered),lookahead=width,ready_consecutive=depth,
                coverage=len(buffered)/width if width else None,
                observed_since=first,partial_history=first>now-WINDOW_SECONDS,
                publication_basis='unique VAE batch seals in last 1200 s, retaining observed timestamps across rolling GC')


def vae_line(vae):
    if not vae:
        return 'VAE 数据待核验'
    cpu=vae.get('raw',{})
    extra=(f"。CPU 最近 30 批 {cpu['last_30_samples_s']:.2f} 样本/秒，含队列满时节流，"
           f"已就绪 {cpu['ready_ahead']} 批" if cpu.get('last_30_samples_s') else '')
    return (f"VAE 命中 {_fmt(vae['hit_rate'],'.1%')}，前方 {vae['buffered_batches']}/{vae['lookahead']} 批就绪，"
            f"连续 {vae['ready_consecutive']} 批。20 分钟内可查新封签 {vae['published_batches']} 批"
            f"（{vae['production_samples_s']:.2f} 样本/秒），消费 {vae['consumed_batches']} 批"
            f"（{vae['consumption_samples_s']:.2f} 样本/秒）"+extra)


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
    return dict(training=hours['train'], encoding=hours['text']+hours['ahead']+hours.get('fill',0.),
                total=sum(hours.values()), by_kind=hours)


def _coverage(root, plan, step):
    import numpy as np
    cursor = np.load(root/'plans/cursors.npy', mmap_mode='r', allow_pickle=False)[step].tolist()
    counts, modes = {}, {}
    for key, n in zip(plan['stratum_order'], cursor, strict=True):
        meta = plan['strata'][key]
        m = meta['total']
        mode = 'tabletop'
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
    if d!=GR1:
        raise ValueError('GR1 only')
    root = B/d
    run, ck, c = root/'run', root/'checkpoints', root/'checks'
    kinds = [j['kind'] for j in live]
    info = dict(domain=d, accepted=False, issues=list(issues), stage='准备资产', jobs=kinds,
                gpu_hours=_hour_totals(root, live, now),
                gpu_uuids=[g['uuid'] for j in live for g in j.get('devices', [])],
                decode=_read(run/'decode.json'), text=_read(run/'text.json'), ahead=_read(run/'ahead.json'), fill=_read(run/'fill.json'))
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
    info.update(cards=_device_summary(live),samples_s_last_100=speed,
                steps_per_hour_last_100=speed*3600/GB if speed else None,
                baselines_last_100=comparisons(speed) if speed else None,
                session_eta_bjt=eta)
    try:
        w = wall_window(root,n,now,plan['milestones'])
        info.update(window_20m=w,steps_per_hour=w['steps_per_hour'],wall_samples_s=w['samples_s'],
                    milestone_eta=w['milestone_eta'],eta_bjt=w['milestone_eta'][-1]['eta_bjt'],
                    bottleneck=w['bottleneck'])
        info['vae'] = vae_state(root,n,end,now,w,live)
    except (ValueError,TypeError,OSError,KeyError) as exc:
        info['issues'].append(f'20 分钟统计待核对 {exc}')
    try:
        info['fixed_probe'] = fixed_probe(root,plan,saved)
        receipt = _read(c/f'readback_{saved:06}.json')
        info['ema'] = _pick(receipt,'step','ema','ema_sha256','sha256','verified','time')
    except (ValueError,TypeError,OSError,KeyError) as exc:
        info['issues'].append(f'探针或 EMA 待核对 {exc}')
    if audited:
        info['whole_training_samples_s'] = tests.get('samples_per_compute_second')
    if 'wall_samples_s' in info:
        info['samples_s'] = info['wall_samples_s']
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
    x = st['domains'][GR1]
    h = x.get('gpu_hours',{})
    w = x.get('window_20m',{})
    ema = x.get('ema',{})
    probe = x.get('fixed_probe',{})
    lines = ['# R19B v2 · GR1 离线续训与权重导出', '',
             f"北京时间 {st['heartbeat']}。{x['stage']}，累计 {x.get('step','—')} / {x.get('target','—')} 步，"
             f"{_fmt(x.get('epochs'),'.6f')} epoch，余 {x.get('remaining_updates','—')} 步。"
             f"最近断点 {x.get('saved_step','—')}，EMA {ema.get('ema','待核验')}。", '',
             window_line(w)+'。']
    if w:
        lines += [f"较前 20 分钟 {_fmt(w['delta_steps_per_hour'],'+.1f')} 步/小时，"
                  f"{_fmt(w['delta_samples_s'],'+.3f')} 样本/秒。"
                  f"最近至多 100 步计算吞吐 {_fmt(x.get('samples_s_last_100'),'.3f')} 样本/秒。"
                  f"主要耗时为{w['bottleneck']}，等待与编码占步耗时 {_fmt(w['wait_fraction'],'.2%')}。",
                  '', '|里程碑|累计步|剩余更新|预计到达时间（北京）|','|---|---:|---:|---|']
        for m in w['milestone_eta']:
            eta = '已到达' if m['reached'] else m['eta_bjt'] or '待测'
            lines.append(f"|{m['epoch']} epoch|{m['step']}|{m['remaining_updates']}|{eta}|")
    lines += ['', card_line(x.get('cards',{}))+'。'+vae_line(x.get('vae'))+'。',
              f"本轮训练 / 独立编码卡时 {_fmt(h.get('training'),'.4f')} / {_fmt(h.get('encoding'),'.4f')}。"
              f"导出{'完成' if x.get('exported') else '待完成'}，离线重载{'通过' if x.get('reloaded') else '待完成'}。"
              + (f"下次巡检 {st.get('next_inspection_bjt') or '本轮调度中'}。" if not st.get('accepted') else '巡检结束。'), '',
              'ETA 按最近 1,200 秒的有效更新折算，计入停顿和重启。独立编码包含 VAE 主编码与补充编码，'
              '同卡并发的时段分别计入各作业。RoboTwin 已暂停，自动恢复已关闭。本轮没有闭环成功率结果。']
    if probe:
        lines += ['', f"固定训练探针取第 {probe['step']} 步的第 {probe['batch']} 批，"
                  f"主损失 {probe['main']:.6g}，未来损失 {probe['future']:.6g}，"
                  f"有效标签 {probe['n_future']} / {probe['n']}。"]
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
    current = [j for j in current if j.get('domain')==GR1]
    try:
        old = {GR1:_read(B/GR1/'STATUS.json')}
        last = _read(B/GR1/'INSPECTION.json')
    except (ValueError, OSError):
        old,last = {},{}
    due = last.get('next_due_unix')
    if not due and last.get('time'):
        due = datetime.fromisoformat(last['time']).timestamp()+WINDOW_SECONDS
    if due and now>=due:
        due += (int((now-due)//WINDOW_SECONDS)+1)*WINDOW_SECONDS
    controller = allocation.get('controller', os.getpid())
    st = dict(heartbeat=when, pid=controller, controller=controller, domains={}, active=current,
              gpu_uuids=sorted({g['uuid'] for j in current for g in j.get('devices', [])}),
              gpus=rows, allocation=allocation, issues=issues, scope='offline_only', active_domains=[GR1],paused=paused_receipt(),
              next_inspection_bjt=bjt(due) if due else None,closed_loop_results=None)
    for key, default in dict(demand=0, borrowed=[], reserved=[], minimum_mib=None,
                             minimum_gpus=1, next_release=None, ready_tasks=[]).items():
        st[key] = allocation.get(key, default)
    for d in (GR1,):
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
    gr1 = st['domains'][GR1]
    st.update(_pick(gr1,'window_20m','samples_s','samples_s_last_100','steps_per_hour','wall_samples_s','milestone_eta',
                    'eta_bjt','bottleneck','cards','vae','ema','fixed_probe'))
    parts = [f"GR1 {when}，{gr1.get('step','—')} 步",window_line(gr1.get('window_20m')),
             f"最近至多 100 步 {_fmt(gr1.get('samples_s_last_100'),'.3f')} 样本/秒",
             card_line(gr1.get('cards',{})),vae_line(gr1.get('vae')),
             f"主要耗时为{gr1.get('bottleneck','待测')}，已存断点 {gr1.get('saved_step','待核对')}，"
             f"EMA {gr1.get('ema',{}).get('ema','待核对')}",eta_line(gr1.get('milestone_eta',[]))]
    if st.get('next_inspection_bjt') and not gr1.get('accepted'):
        parts.append('下次巡检 '+st['next_inspection_bjt'])
    st['summary'] = '。'.join(p for p in parts if p)+'。'
    gr1.update(summary=st['summary'],next_inspection_bjt=st.get('next_inspection_bjt'))
    occupied = [g['uuid'] for g in rows if any(z.get('owner')=='R19B' for z in g.get('processes', []))]
    complete = all(x['accepted'] for x in st['domains'].values())
    done = bool(complete and not current and not occupied and allocation.get('accepted',True))
    st['gpu_uuids'] = sorted(set(st['gpu_uuids']).union(occupied))
    st.update(accepted=done, occupied_uuids=occupied,
              stage='已验收' if done else '清退作业' if complete else allocation.get('phase','离线续训'))
    for d in (GR1,):
        write(B/d/'STATUS.json', dict(st['domains'][d], active=[j for j in current if j.get('domain')==d],
                                      allocation=allocation))
        _report(st, [d], B/d/'RETURN.md')
    _report(st, (GR1,), B/'RETURN.md')
    write(B/'STATUS.json', st)
    return st
