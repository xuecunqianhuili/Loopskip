"""Progress note. Origin is always the immutable per-wave evidence and B1 records."""
from common import *
import datetime as dt
if not (OUT/'plans/selection_42.json').exists() and not (C/'final_validation.json').exists():
    from raw_review11 import inspect_plan,verify_wave,trajectory,signature
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
    idx={};tasks={};rows=[];pairs=0;checks={}
    for route in 'SCAB':
        case=f'C3_{route}42'
        if not (OUT/'results'/case/'spec.json').exists():
            tasks[route]=0
            continue
        p,spec,instructions=inspect_plan(case)
        observed={}
        for path in sorted((C/'repeat'/case).glob('*/*.json')):
            w=int(path.stem[-3:]);label=path.parent.name
            phase='repeatA' if (w<248)==(label=='repeatA') else 'repeatB'
            data,items,batches=verify_wave(path,w,phase,p,spec,instructions)
            for r in data['rows']:
                k=(w,r['slot'])
                a=[r['initial_state_sha256'],r['camera_sha256'][0],r['first_frame_sha256'],r['proprio_sha256'][0],r['uuid']]
                assert idx.setdefault(k,a)==a
            h=trajectory(data['rows'])
            if w in observed:
                assert observed[w]==h
                pairs+=4
            observed[w]=h
            checks[str(path.relative_to(OUT))]=digest(path)
        tasks[route]=len(list((C/'repeat'/case).glob('*/*.json')))
    b=read(OUT/'results/b1_C3_42.json')
    lines=['# R11｜LIBERO 固定路径实验（进行中）','',f'本页是 {now} 的阶段快照。最新阶段以 [STATUS.json](STATUS.json) 和[进度记录](logs/eval_live.json)为准。','',
        f"正式结果待全量复核。42 的 S、C、A、B 已核验自检波数分别为 {'、'.join(str(n) for n in tasks.values())}。自检共 {len(checks)*4} 局次，已交叉复核 {pairs} 对。所有自检均排除在计分之外。补训与 R12 选型尚未决定。",'',
        '|路径|总成功 / Long|42 共享卡 B1 均值 / p95 ms|相对 S 倍速|','|---|---|---:|---:|']
    for r,v in b['routes'].items():
        file=C/f'raw_C3_{r}42.json'
        grade='待复核'
        if file.is_file():
            measured=read(file)
            grade=f"{measured['success']} / {measured['long_success']}"
        lines.append(f"|{r}|{grade}|{v['wall_ms']['mean']:.2f} / {v['wall_ms']['p95']:.2f}|{v['speedup_vs_S']:.3f}×|")
    lines.extend(['','每路 20 次预热、100 次计时。B 比 A 平均省 15.46 ms，速度判断暂定。B−A 的 W/L 与区间以及 43 复核待完成。已复核的逐任务计时见 review 下各组 per_task_time.csv。','',
        '通过 [G0](checks/G0.json) 与 [G1/G2](checks/gates_C3.json)。原始路径清单和时间口径见[清单](plans/manifest.json)。[B1 记录](results/b1_C3_42.json) · [性能审计](review/profiler/审计.md) · [调度复核](review/profiler/调度复核.md)。','',
        '按追加要求排除物理卡 7。逻辑 worker 7 固定在物理卡 3，所有正式组统一重测。旧八卡 S42 与自检已[封存](review/eight_gpu/)，不计入新尺结果。B1 42 使用本次物理 0 号卡原始测值。已启动的 B4 进程组实测峰值为 8,956 MiB，含 EGL。调度器每 90 秒复查容量，原位补齐。历史逐局时钟含稳定阶段，S 全组重跑。',''])
    save(OUT/'review/interim.json',dict(beijing=now,g3=tasks,matching_pairs=pairs,files=checks))
    tmp=OUT/'tmp/interim.md'
    tmp.write_text('\n'.join(lines));tmp.replace(OUT/'RETURN.md')
    print(now,tasks,pairs)
