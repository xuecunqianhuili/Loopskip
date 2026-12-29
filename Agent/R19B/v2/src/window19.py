"""Durable diagnostic over the last 100 consecutive effective updates, even across process restarts."""
from base19 import *
from collections import Counter
from itertools import islice
def summarize(root,step,end):
    last=read(root/'checks'/f'readback_{step:06}.json')
    path=root/'checks'/f'metrics_{step:06}.json'
    if path.is_file():
        old=read(path)
        if old['checkpoint']==last['sha256']:return old
    with (root/'logs/updates.jsonl').open() as f:
        rows=[json.loads(l) for l in islice(f,step-100-SWITCH,step-SWITCH)]
    assert [r['global_step'] for r in rows]==list(range(step-99,step+1))
    assert all(r['n']==GB and r['positions']==GB*r['global_step'] and r['phase_step']==r['global_step']-SWITCH for r in rows)
    secs=sum(r['step_s'] for r in rows)
    label=sum(r['n_future'] for r in rows)
    grad={k:[r[k] for r in rows] for k in ('g_main','g_future','g_head')}
    assert all(math.isfinite(x) and x>0 for arr in grad.values() for x in arr)
    parse=datetime.datetime.fromisoformat
    interval=(parse(rows[-1]['beijing'])-parse(rows[0]['beijing'])).total_seconds()+rows[0]['step_s']
    rate=GB*100/secs
    jobs=list(dict.fromkeys(r['job'] for r in rows))
    rolling=dict(first_step=step-99,last_step=step,updates=100,checkpoint=last['sha256'],samples=GB*100,
        jobs=jobs,updates_by_world=dict(Counter(str(r['world']) for r in rows)),main=sum(r['main'] for r in rows)/100,
        future=sum(r['future']*r['n_future'] for r in rows)/label,label_count=label,valid_label_rate=label/(100*GB),
        gradient_ranges={k:[min(a),max(a)] for k,a in grad.items()},all_gradients_finite_nonzero=True,lr=rows[-1]['lr'],
        peak_alloc_mib=max(g['alloc_mib'] for r in rows for g in r['devices']),
        peak_reserved_mib=max(g['reserved_mib'] for r in rows for g in r['devices']),
        compute_seconds=secs,wall_seconds=interval,samples_s=rate,wall_samples_s=GB*100/interval,
        gpu_hours_effective=sum(r['world']*r['step_s'] for r in rows)/3600,
        wait_fraction=sum(r['wait_and_encode_s'] for r in rows)/secs,raw_wait_s=sum(r['raw_wait_s'] for r in rows),
        cached=sum(int(r['vae_cached']) for r in rows),
        eta_bjt=(parse(rows[-1]['beijing'])+datetime.timedelta(seconds=(end-step)*GB/rate)).isoformat(timespec='seconds'),
        records_sha256=sig(rows))
    write(path,rolling)
    return rolling
def describe(metrics):
    if not metrics:return []
    lines=['','以下为跨作业连续 100 个有效更新的汇总，未来损失按有效标签加权。墙钟吞吐包含期间的保存、切卡、自检和重启。',
           '','|累计步区间|主 / 辅损失|有效标签率|训练 / 墙钟样本每秒|等待与编码|VAE 命中批|峰值保留 MiB|',
           '|---|---|---:|---:|---:|---:|---:|']
    for x in metrics:
        lines.append(f"|{x['first_step']}–{x['last_step']}|{x['main']:.6g} / {x['future']:.6g}|{x['valid_label_rate']:.3%}|"
                     f"{x['samples_s']:.3f} / {x['wall_samples_s']:.3f}|{x['wait_fraction']:.2%}|{x['cached']} / 100|{x['peak_reserved_mib']}|")
    return lines
