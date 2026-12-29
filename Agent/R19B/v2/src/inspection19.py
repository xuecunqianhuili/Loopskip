"""CPU-only v2 inspections called by the existing controller, under its cycle lock."""
from datetime import datetime
from itertools import islice
import hashlib
import json
import math
import time

import numpy as np

from base19 import B, GB, SWITCH, held, log, maybe, owner, proc, read, sha, stamp, write

from reports19 import (GR1, WINDOW_SECONDS, bjt, wall_window, fixed_probe, vae_state,
                       card_line, eta_line, vae_line, window_line, comparisons, paused_receipt)

PERIOD = WINDOW_SECONDS
NAMES = {GR1: 'GR1'}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def _file(root, name, digest):
    path = root/name
    check(path.is_file() and not path.is_symlink(), f'{name} 缺失或路径异常')
    check(sha(path) == digest, f'{name} SHA-256 不符')


def _checkpoint(root, n, indexes, permanent):
    ck = root/'checkpoints'
    receipt = read(root/'checks'/f'readback_{n:06}.json')
    check(receipt['verified'] is True and receipt['permanent'] is permanent, f'{n} 试读证据不符')
    names = {'file': f'update_{n:06}.pt', 'ema': f'ema_{n:06}.pt'}
    check(receipt['step'] == n and all(receipt[k] == v for k,v in names.items()), f'{n} 试读步号不符')
    for label, ptr in indexes:
        keys = ['step', 'file', 'sha256', 'state']
        if label.startswith('epoch_'):
            keys += ['ema', 'ema_sha256']
        check(all(ptr[key] == receipt[key] for key in keys), f'{label} 与 {n} 试读记录不符')
    for kind, name in names.items():
        path = ck/name
        seal = read(path.with_suffix('.ok'))
        expected = receipt['sha256' if kind=='file' else 'ema_sha256']
        check(seal['sha256'] == expected and seal['nbytes'] == path.stat().st_size,
              f'{name} 长度或封签与试读记录不符')
        check(len(bytes.fromhex(seal['state'])) == 32 and (kind!='file' or seal['state']==receipt['state']),
              f'{name} 状态摘要不符')
        _file(ck, name, expected)
    return dict(step=n, indexes=[key for key,_ in indexes], permanent=permanent,
                file=names['file'],ema=names['ema'],ema_verified=True,
                sha256=receipt['sha256'], ema_sha256=receipt['ema_sha256'], readback=receipt['time'])


def _pointers(ck):
    out = {}
    for key in ('latest','previous','epoch_1','epoch_2','epoch_3'):
        try:
            out[key] = (ck/(key+'.json')).read_bytes()
        except FileNotFoundError:
            pass
    return out


def _verify_set(root, raw, marks, saved):
    pointers = {k:json.loads(v) for k,v in raw.items()}
    if not pointers and saved==SWITCH:
        check(not any((root/'checks').glob('readback_*.json')), '存在历史读回记录但最新指针缺失')
        return []
    latest = pointers['latest']['step']
    check(type(latest)==int and SWITCH<latest<=marks[-1], '最新指针步号异常')
    entries = {latest:[('latest',pointers['latest'])]}
    if 'previous' in pointers:
        prev = pointers['previous']['step']
        check(type(prev)==int and SWITCH<prev<latest, '前一指针步号异常')
        entries[prev] = [('previous', pointers['previous'])]
    elif latest>SWITCH+1:
        check(not any(int(p.stem[7:]) < latest for p in (root/'checkpoints').glob('update_*.pt')),
              '前一指针缺失')
    for i, n in enumerate(marks,1):
        if n<=latest:
            label = f'epoch_{i}'
            entries.setdefault(n,[]).append((label,pointers[label]))
    # At the endpoint the rolling pair may differ from latest and previous.
    for n in (latest//500*500-500,latest//500*500):
        if n>SWITCH and (latest==marks[-1] or (root/'checkpoints'/f'update_{n:06}.pt').is_file()):
            entries.setdefault(n,[])
    return [_checkpoint(root,n,v,n in marks) for n,v in sorted(entries.items())]


def _snapshots(root, marks, saved, repairing):
    if repairing:
        return dict(status='REPAIRING')
    ck = root/'checkpoints'
    previous_error = None
    for attempt in range(4):
        before = _pointers(ck)
        try:
            snapshots = _verify_set(root,before,marks,saved)
            err = None
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            err = f'{type(exc).__name__} {exc}'
        after = _pointers(ck)
        if before==after:
            if not err:
                return dict(status='PASS', attempts=attempt+1, snapshots=snapshots)
            if previous_error==(before,err):
                return dict(status='FAIL', attempts=attempt+1, reason=err)
            previous_error = (before,err)
        else:
            previous_error = None
        time.sleep(.4)
    return dict(status='ROTATING', reason='保存指针切换，待下次重读')


def _rates(lr, step):
    age = step-SWITCH
    if age<=500:
        return [a+(b-a)*age/500 if age<500 else b for a,b in zip(lr['origin_lr'],lr['warm_lr'])]
    factor = (1+math.cos(math.pi*(age-500)/(lr['final']-SWITCH-500)))/2
    return [a+(b-a)*factor for a,b in zip(lr['final_lr'],lr['warm_lr'])]


def _updates(root, n, prior, plan):
    if n==SWITCH:
        return dict(updates=0)
    first = max(SWITCH+1,n-99)
    begin = min(first,prior+1) if prior and prior>=SWITCH else first
    rows = []
    with (root/'logs/updates.jsonl').open('rb') as f:
        for i, line in enumerate(islice(f,begin-SWITCH-1,n-SWITCH),begin):
            row = json.loads(line)
            check(line.endswith(b'\n') and row['global_step']==row['step']==i and row['phase_step']==i-SWITCH
                  and row['n']==GB and row['positions']==i*GB, f'{i} 有效步或累计游标不连续')
            if i>=first:
                rows.append(row)
    check(len(rows)==n-first+1, f'更新日志未覆盖到 {n}')
    lr = read(root/'checks/lr.json')
    windows = np.load(root/'plans/windows.npy',mmap_mode='r',allow_pickle=False).reshape(-1,GB)
    grad = ('g_main','g_future','g_head','delta_l2','head_delta')
    for r in rows:
        i = r['step']
        check(all(math.isfinite(v) for v in r.values() if isinstance(v,float))
              and all(math.isfinite(r[k]) and r[k]>0 for k in grad)
              and r['step_s'] > 0 and r['lr']==_rates(lr,i), f'{i} 损失、梯度、参数更新或 LR 异常')
        w = windows[i-1]
        check(r['batch_plan']==plan['sha256']['windows.npy'] and r['n_future']==int(w['future'].sum())>0
              and r['sample_key']==hashlib.sha256(w.tobytes()).hexdigest(), f'{i} 样本或标签签名不符')
    duration = sum(r['step_s'] for r in rows)
    wall = (datetime.fromisoformat(rows[-1]['beijing'])-datetime.fromisoformat(rows[0]['beijing'])).total_seconds()
    wall += rows[0]['step_s']
    count = len(rows)*GB
    return dict(first=first,last=n,updates=len(rows),continuity_from=begin,
                gradient_ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in grad},
                samples_s=count/duration,wall_samples_s=count/wall if wall>0 else None,
                wait_fraction=sum(r['wait_and_encode_s'] for r in rows)/duration,
                cached_batches=sum(int(r['vae_cached']) for r in rows),
                main=sum(r['main'] for r in rows)/len(rows),
                future=sum(r['future']*r['n_future'] for r in rows)/sum(r['n_future'] for r in rows),
                valid_label_rate=sum(r['n_future'] for r in rows)/count,lr=rows[-1]['lr'])


def _inputs(root, n, target, kinds, alerts):
    if n>=target:
        return dict(status='COMPLETE')
    decoder = maybe(root/'run/decode.json',{})
    ahead = maybe(root/'run/ahead.json',{})
    fill = maybe(root/'run/fill.json',{})
    if not decoder:
        return dict(status='PREPARING')
    key = decoder['source']
    sig = read(root/'checks/scale.json')['signature']
    check(len(bytes.fromhex(key))==len(bytes.fromhex(sig))==32, '缓存路径签名异常')
    raw = root/'cache/raw'/key
    vae = root/'cache/visual'/sig
    depth = 0
    for i in range(n,min(target,n+48)):
        if not (raw/f'{i:06}.json').is_file() or not (raw/f'{i:06}.npz').is_file():
            break
        depth += 1
    hits = [i for i in range(n,min(target,n+33)) if (vae/f'{i:06}.ok').is_file()]
    if depth:
        seal = read(raw/f'{n:06}.json')
        check(seal['key']==key and seal['k']==n and seal['n']==GB, '原始预取游标或签名不符')
        _file(raw,f'{n:06}.npz',seal['sha256'])
    elif 'train' in kinds and decoder['latest']>=n:
        alerts.append(f'已提交的原始预取批 {n} 缺失')
    if hits:
        i = hits[0]
        seal = read(vae/f'{i:06}.ok')
        check((vae/f'{i:06}.pt').stat().st_size==seal['nbytes'], f'VAE 缓存长度异常 {i}')
        _file(vae,f'{i:06}.pt',seal['sha256'])
    if 'ahead' in kinds and not hits and ahead.get('time') and time.time()-datetime.fromisoformat(ahead['time']).timestamp()>900:
        alerts.append('VAE 预取 15 分钟没有新提交且队列为空')
    if 'fill' in kinds and not hits and fill.get('time') and time.time()-datetime.fromisoformat(fill['time']).timestamp()>900:
        alerts.append('补充编码器 15 分钟没有新提交且队列为空')
    return dict(raw_batches=depth, raw_checked=n if depth else None, decode_latest=decoder['latest'],
                fill_active='fill' in kinds,fill_index=fill.get('index'),fill_samples_s=fill.get('samples_s'),
                vae_batches=len(hits),vae_checked=hits[0] if hits else None, independent_vae='ahead' in kinds,
                encoder_step=ahead.get('index'),encoder_samples_s=ahead.get('samples_s'),decoder_pid=decoder['pid'])


def _workers(root, active, locks, gpus, alerts):
    rows = []
    roles = {'train':'formal','ahead':'ahead','fill':'fill','decode':'decode','text':'extra'}
    for j in active:
        k = j['kind']
        pid = j['pid']
        supervisor = j.get('supervisor')
        task = owner(B/'control'/f'{root.name}-{k}.lock',locks)
        worker = owner(root/'run'/(roles[k]+'.lock'),locks) if k in roles else None
        alive = str(B) in proc(pid)
        done = not alive and maybe(root/'run'/(k+'.last.json'),{}).get('job')==j['job']
        if not done:
            if not alive or (supervisor and (supervisor!=task or str(B) not in proc(supervisor))):
                alerts.append(f'{k} 进程或监督任务锁不符')
            if k in roles and (not worker or str(B) not in proc(worker)) and (j.get('adopted') or j.get('seconds',0)>180):
                alerts.append(f'{k} 工作进程锁未持有')
        devices = []
        for dev in j.get('devices',[]):
            g = gpus.get(dev['uuid'])
            if not g or g['id']!=dev['id']:
                alerts.append(f'{k} 物理设备映射缺失')
                continue
            workers = [p for p in g.get('processes',[]) if pid in (p.get('pid'),p.get('ppid'))]
            memory = [str(p.get('memory','')).split() for p in workers]
            charged = sum(int(t[0]) for t in memory if t and t[0].isdigit())
            devices.append(dict(id=g['id'],uuid=g['uuid'],free_mib=g['free_mib'],used_mib=g['used_mib'],
                                available_mib=g.get('available_mib'),peak_job_mib=j.get('peak_mib'),
                                job_mib=charged,pids=[p['pid'] for p in workers]))
            if not done and g['free_mib']<1750:
                alerts.append(f"物理卡 {g['id']} 可用显存仅 {g['free_mib']} MiB")
        rows.append(dict(kind=k, job=j['job'],pid=pid,alive=alive,exited=done,supervisor=supervisor,
                         task_lock_pid=task,worker_lock_pid=worker,devices=devices))
    return rows


def _endpoint(root,target,accepted):
    c = root/'checks'
    w = root/'weights'
    if not accepted and not (c/'accept_train.json').exists():
        return dict(status='PENDING')
    a = read(c/'accept_train.json')
    m = read(c/'merge.json')
    manifest = read(w/'manifest.json')
    check(a['status']==m['status']==manifest['status']=='PASS' and a['steps']==m['step']==manifest['step']==target
          and a['weight']==m and a['offline_only'] and len(a['milestones'])==3, '验收记录不符')
    check(a['manifest_sha256']==sha(w/'manifest.json') and manifest['verification_sha256']==sha(c/'merge.json')
          and a['log_sha256']==sha(root/'logs/updates.jsonl') and a['contract_sha256']==sha(c/'contract.json')
          and a['switch_sha256']==sha(c/'switch_action.json'), '验收链哈希不符')
    check(m['checkpoint']==manifest['checkpoint']==read(root/'checkpoints/epoch_3.json')['sha256']
          and m['ema_sha256']==manifest['ema_sha256']==read(root/'checkpoints/epoch_3.json')['ema_sha256']
          and m['comparison_pid']!=m['pid'] and m['comparison']==sha(c/'comparison.json')
          and m['threshold']==m['max_abs_error']==m['action_max_abs_error']==0, '三轮 EMA 或重载证据不符')
    check(manifest['config']=='config.json' and manifest['config_sha256']==sha(root/'config.json')
          and manifest['merged_physical_matrices']==24, '导出配置或物理矩阵数不符')
    for name,tag in [('F3ep_merged.pt','sha256'),('dataset_stats.json','stats_sha256'),('config.json','config_sha256')]:
        check(m[tag]==manifest[tag],f'{name} 清单签名不符')
        _file(w,name,m[tag])
    return dict(status='PASS',weight_sha256=m['sha256'],stats_sha256=m['stats_sha256'],
                config_sha256=m['config_sha256'],max_error=m['max_abs_error'])


def _domain(d, st, previous, locks, gpus, now, next_due):
    check(d==GR1,'GR1 only')
    root = B/d
    state = st['domains'][d]
    alerts = []
    n = state.get('step')
    active = [j for j in st['active'] if j['domain']==d]
    kinds = {j['kind'] for j in active}
    # The controller can dispatch jobs after its inventory snapshot. Account for
    # newly acquired task locks without requiring a GPU to have a single owner.
    for job in st.get('allocation',{}).get('launching',[]):
        if job['domain']!=d or job['kind'] in kinds:
            continue
        path = B/'control'/f"{d}-{job['kind']}.active"
        if owner(path.with_suffix('.lock'),locks)!=job['supervisor']:
            continue
        try:
            fresh = read(path)
        except FileNotFoundError:
            continue
        if fresh.get('supervisor')==job['supervisor']:
            active.append(fresh)
            kinds.add(fresh['kind'])
    rec = dict(domain=d, time=stamp(), started_unix=now,next_due_unix=next_due,
               next_inspection_bjt=bjt(next_due), step=n, saved_step=state.get('saved_step'),
               cards={k:[g['id'] for j in active if j['kind']==k for g in j.get('devices',[])]
                      for k in ('train','ahead','fill')},
               stage=state['stage'], alerts=alerts, accepted=bool(state.get('accepted')), repair_required=False)
    def examine(key, label, fn, *args):
        try:
            rec[key] = fn(*args)
        except Exception as exc:
            alerts.append(f'{label}异常 {exc}')
            rec[key] = dict(status='ERROR', reason=str(exc))
    examine('workers','作业',_workers,root,active,locks,gpus,alerts)
    plan = read(root/'plans/schedule.json')
    target = plan['steps']
    saved = state.get('saved_step',SWITCH)
    rec['target'] = target
    examine('checkpoints','断点',_snapshots,root,plan['milestones'],saved,'repair' in kinds)
    integrity = rec['checkpoints']
    if integrity['status']=='PASS' and integrity['snapshots']:
        tip = integrity['snapshots'][-1]
        rec['saved_step'] = tip['step']
        rec['ema'] = {k:tip[k] for k in ('step','readback','ema','ema_sha256','ema_verified')}
        examine('fixed_probe','固定训练探针',fixed_probe,root,plan,tip['step'])
        if n is not None and n<rec['saved_step']:
            n = rec['step'] = rec['saved_step']
    if integrity['status']=='FAIL':
        rec['repair_required'] = True
        alerts.append('断点复核失败 '+integrity['reason'])
    elif integrity['status']=='ROTATING':
        alerts.append(integrity['reason'])
    if n is None:
        alerts.append('有效步缺失，需检查状态回执')
    else:
        prior = previous.get('step')
        rec.update(delta_steps=n-prior if prior is not None else None,
                   no_progress_seconds=state.get('no_progress_seconds',0))
        if prior and n<prior:
            alerts.append(f'回退 {prior} → {n}，核对恢复记录')
        if rec['no_progress_seconds']>=900 and not rec['accepted']:
            alerts.append(f"连续 {rec['no_progress_seconds']//60} 分钟没有新进度")
        if n>=SWITCH and 'repair' not in kinds:
            examine('updates','有效更新',_updates,root,n,prior,plan)
            recent = rec.get('updates',{}).get('samples_s')
            if recent:
                rec.update(samples_s_last_100=recent,steps_per_hour_last_100=recent*3600/GB,
                           baselines_last_100=comparisons(recent))
            examine('prefetch','预取',_inputs,root,n,target,kinds,alerts)
        rec.update(epochs=n*GB/plan['windows'],positions=n*GB,remaining_updates=target-n)
        examine('window_20m','真实时间窗',wall_window,root,n,now,plan['milestones'])
        w = rec.get('window_20m',{})
        if 'samples_s' in w:
            rec.update(steps_per_hour=w['steps_per_hour'],wall_samples_s=w['samples_s'],samples_s=w['samples_s'],
                       milestone_eta=w['milestone_eta'],eta_bjt=w['milestone_eta'][-1]['eta_bjt'],
                       bottleneck=w['bottleneck'])
            examine('vae','VAE 产消',vae_state,root,n,target,now,w,active)
        start = previous.get('started_unix')
        if start is None and previous.get('time'):
            start = datetime.fromisoformat(previous['time']).timestamp()
        if start and prior is not None and now>start:
            elapsed = now-start
            rec['since_inspection'] = dict(elapsed_s=elapsed,updates=n-prior,samples=(n-prior)*GB,
                steps_per_hour=(n-prior)*3600/elapsed,samples_s=(n-prior)*GB/elapsed)

    examine('endpoint','终点',_endpoint,root,target,rec['accepted'])
    rec['status'] = 'ALERT' if alerts else 'PASS'
    return rec


def _summary(row):
    n = row.get('step')
    parts = [f"GR1 {row['time']}，{row.get('stage','待复核')}，累计 {n if n is not None else '未知'} 步"]
    w = row.get('window_20m',{})
    if 'updates' in w:
        parts += [window_line(w),f"较前窗 {w['delta_steps_per_hour']:+.1f} 步/小时，{w['delta_samples_s']:+.3f} 样本/秒"]
    speed = row.get('updates',{}).get('samples_s')
    if speed:
        parts.append(f"近 {row['updates']['updates']} 步计算吞吐 {speed:.3f} 样本/秒")
    parts.append(card_line(row.get('cards',{})))
    if row.get('vae',{}).get('producers'):
        parts.append(vae_line(row['vae']))
    if row.get('ema'):
        parts.append(f"断点和 EMA 已验至 {row['saved_step']} 步")
    probe = row.get('fixed_probe',{})
    if 'step' in probe:
        parts.append(f"固定探针 {probe['step']} 步主辅损失 {probe['main']:.5g} / {probe['future']:.5g}")
    if row.get('bottleneck'):
        parts.append('主要耗时为'+row['bottleneck'])
    if row.get('milestone_eta'):
        parts.append('预计到达 '+eta_line(row['milestone_eta']))
    if row.get('endpoint',{}).get('status')=='PASS' and row.get('checkpoints',{}).get('status')=='PASS':
        parts.append('导出及重载通过')
    if not row.get('all_accepted') and row.get('next_inspection_bjt'):
        parts.append('下次巡检 '+row['next_inspection_bjt'])
    return '。'.join(parts)


def inspect_if_due(st):
    """Return None when not due. Never launch, stop or repair jobs here."""
    now = time.time()
    try:
        prev = maybe(B/GR1/'INSPECTION.json',{})
    except (OSError,ValueError):
        prev = {}
    prior = {GR1:prev}
    due = prev.get('next_due_unix',0)
    if not due and prev.get('time'):
        due = datetime.fromisoformat(prev['time']).timestamp()+PERIOD
    boundary = any(
        (s.get('accepted') and not prior.get(d,{}).get('accepted')) or
        (s.get('target') and s.get('saved_step')==s['target'] and prior.get(d,{}).get('saved_step')!=s['target'])
        for d,s in st['domains'].items() if d==GR1)
    if now<due and not boundary and not (st.get('accepted') and not prev.get('all_accepted')):
        return None
    next_due = due if now<due else (due+(int((now-due)//PERIOD)+1)*PERIOD if due else now+PERIOD)
    locks = held()
    gpus = {g['uuid']:g for g in st['gpus']}
    alerts = []
    if owner(B/'control/controller.lock',locks)!=st['controller'] or str(B) not in proc(st['controller']):
        alerts.append('总控 PID 或任务锁异常')
    result = dict(time=stamp(),started_unix=now,next_due_unix=next_due,interval_seconds=PERIOD,
                  controller=st['controller'],heartbeat=st['heartbeat'],accepted=st.get('accepted',False),
                  domains={},alerts=alerts,repair_domains=[],next_inspection_bjt=bjt(next_due),
                  paused=paused_receipt(),
                  gpus=[dict({k:g.get(k) for k in ('id','uuid','free_mib','used_mib','available_mib','sm','mem_util','roles','peer_extra_mib')},
                             process_sm=[dict(pid=z['pid'],kind=role['kind'],sm_pct=z['sm_pct'],age_ms=z['age_ms'])
                                 for role in g.get('roles',[]) if role.get('pid')
                                 for z in g.get('processes',[]) if 'sm_pct' in z and role['pid'] in (z['pid'],z.get('ppid'))],
                             peer=any(z.get('owner')=='R19A' for z in g.get('processes',[]))) for g in gpus.values()])
    for d in (GR1,):
        try:
            row = _domain(d,st,prior.get(d,{}),locks,gpus,now,next_due)
        except Exception as exc:
            row = dict(domain=d,time=stamp(),status='ERROR',alerts=[f'巡检异常 {exc}'])
        row.update(next_due_unix=next_due,next_inspection_bjt=bjt(next_due),
                   all_accepted=bool(st.get('accepted') and row.get('status')=='PASS'))
        row['gpus']=result['gpus']
        row['optimizer_steps_s']=(row.get('steps_per_hour') or 0)/3600
        current=next((x for x in st['active'] if x['kind']=='train' and x['domain']==d),None)
        if current and row.get('step'):
            try:
                from profile_summary19 import summarize
                row['timing']=summarize(current,row['step'])
            except Exception as exc:
                row['alerts'].append('计时窗口读取异常 '+repr(exc))
                row['status']='ALERT'
        row['summary'] = _summary(row)
        result['domains'][d] = row
        alerts.extend(f'{NAMES[d]} {a}' for a in row['alerts'])
        if row.get('repair_required'):
            result['repair_domains'].append(d)
        write(B/d/'INSPECTION.json',row)
        log(B/d/'logs/inspections.jsonl',row)
    gr1 = result['domains'][GR1]
    for key in ('window_20m','steps_per_hour','samples_s','wall_samples_s','samples_s_last_100','milestone_eta',
                'eta_bjt','cards','vae','ema','fixed_probe','bottleneck','since_inspection'):
        if key in gr1:
            result[key]=gr1[key]
    parts = [gr1['summary']]
    result.update(status='ALERT' if alerts else 'PASS',elapsed_seconds=time.time()-now,
                  summary='。'.join(parts)+('。发现 '+str(len(alerts))+' 项异常。' if alerts else '。巡检未见异常。'))
    write(B/'INSPECTION.json',result)
    log(B/'logs/inspections.jsonl',result)
    return result
