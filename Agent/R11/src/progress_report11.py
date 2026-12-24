"""Progress report after the first locked development decision. Only verified full groups."""
from stats11 import *
from protocol11 import locked,SEL,P
import datetime as dt
def update():
    if (C/'final_validation.json').is_file() or (R/'R12_handoff.json').is_file():return
    dec=locked(P/'decision_42.json')
    b=read(R/'b1_C3_42.json')
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
    intro='原始 C3 的两条快路均未达到基本线，已按约定完成一次共享 LoRA 补训。' if dec['trigger'] else '至少一条快路达到基本线，未触发补训。'
    routes='组合待锁定，43 尚未启动。'
    if SEL.exists():
        s=locked(SEL)
        routes=f"42 已锁定 {s['status']}，权重 {s['model']}，快路 {s['fast']}。43 只用于复核。" if s['model'] else '**42 已锁定 NO_QUALIFIED_PAIR**，未选定部署组合。[选型与签名](plans/selection_42.json)已在 43 组开始前保存。'
    lines=['# R11｜LIBERO 固定路径实验（进行中）','',f'{now} 的阶段快照，最新进度见 [STATUS.json](STATUS.json)。以下只列已经独立复核的完整组。','',intro+routes,'','|权重|噪声|路径|总成功 / 2000|Long / 500|共享 B1 均值 / p95 ms|同场倍速|整局均值 s|累计规划均值 s|逐任务计时|','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    snapshots=[]
    for m in ('C3','M1'):
        for seed in [42,43]:
            b1=R/f'b1_{m}_{seed}.json'
            for path in 'SCAB':
                name=f'{m}_{path}{seed}'
                f=C/f'raw_{name}.json'
                if not f.is_file():continue
                a=read(f)
                assert a['status']=='PASS' and a['episodes']==2000
                task_csv=OUT/'review'/name/'per_task_time.csv'
                assert digest(task_csv)==a['per_task_time_sha256']
                rows=readcsv(task_csv)
                assert len(rows)==40 and {(r['suite'],int(r['task_id'])) for r in rows}==set(TASKS)
                assert all((r['model'],r['path'],int(r['noise_seed']),int(r['n']))==(m,path,seed,50) for r in rows)
                assert sum(int(r['success']) for r in rows)==a['success']
                assert math.isclose(np.mean([float(r['mean_wall_s']) for r in rows]),a['mean_wall_s'],abs_tol=1.e-9)
                assert math.isclose(np.mean([float(r['mean_planning_s']) for r in rows]),a['mean_planning_s'],abs_tol=1.e-9)
                snapshots.extend(rows)
                t=read(b1)['routes'][path] if b1.is_file() else None
                ms=f"{t['wall_ms']['mean']:.2f} / {t['wall_ms']['p95']:.2f}" if t else '待测'
                ratio=f"{t['speedup_vs_S']:.3f}×" if t else '待测'
                lines.append(f"|{m}|{seed}|{path}|{a['success']}|{a['long_success']}|{ms}|{ratio}|{a['mean_wall_s']:.3f}|{a['mean_planning_s']:.3f}|[40 行](review/{name}/per_task_time.csv)|")
    if (C/'raw_M1_B42.json').is_file():
        ma,mb,ms,cs=(read(C/f'raw_{case}.json') for case in ('M1_A42','M1_B42','M1_S42','C3_S42'))
        lines[6:6]=[f"M1-A42 总成功 {ma['success']} 局、Long {ma['long_success']} 局，达到基本线 1,900 和 450，未达到总分期望线 1,920。M1-B42 两项均未达基本线。M1-S42 比 C3-S42 总成功少 {cs['success']-ms['success']} 局，超过 5 局容差，Long 与 C3 持平。两份权重禁止拼接。",'']
        lines.extend(['','S 为 K4N5，C 为 K4N2，A 为 K2N2，B 在 A 的第二轮跳过原槽 21、23、25。训练仅使用 v3.0 示范，四卡每卡微批 16、累积 2 次。2,170 步共 277,713 个窗口，用时 161.6 分钟。仅合并末步 EMA。[训练记录](checks/train_M1.json) · [合并复核](checks/merge_M1.json) · [M1 门禁](checks/gates_M1.json)',''])
    if (C/'timing_42_cpu.json').exists():
        lines[4:4]=['[42 逐任务计时总表，320 行](results/per_task_time_42.csv) · [共同成功局配对耗时，510 行](results/paired_time_42.csv)。均由 CPU 从已核验的逐槽时钟和请求记录复算。','']
    if snapshots:
        snap=OUT/'review'/f'per_task_time_{len(snapshots)}_rows.csv'
        table(snap,snapshots)
        lines[4:4]=[f"[全部已复核组的逐任务计时，共 {len(snapshots)} 行](review/{snap.name})。每行包括同一任务的全部 50 局。整局均值为 `mean_wall_s`，逐次实测的累计规划均值为 `mean_planning_s`，两者单位均为秒。",'']
    win={}
    for route in 'AB':
        d=R/f'C3_{route}42'
        values={}
        for row in map(json.loads,(d/'episodes.jsonl').open()):
            k=row['suite'],row['task_id'],row['episode']
            assert k not in values
            values[k]=int(row['success'])
        assert set(values)==set(KEYS)
        win[route]=np.array([values[k] for k in KEYS],np.int8).reshape(40,50)
    pair=compare(win['B'],win['A'],bootstrap(win['B']-win['A']),SCOPES['all'])
    lines.extend(['',f"C3 B−A 在 42 的主比较共 2,000 对。W/L 为 {pair['W']}/{pair['L']}，差 {pair['delta_pp']:.2f} 个百分点，任务内配对重抽的 95% 区间为 [{pair['ci95_lo_pp']:.2f}, {pair['ci95_hi_pp']:.2f}]，双侧精确 p={pair['mcnemar_p']:.5g}。",'',
        '所有正式组按排除物理 7 号卡后的映射重测。共享 B1 暂定，C3 的 42 计时沿用映射改变前在同一物理 0 号卡实测的 400 个请求，已[核验相同输入](review/b1_C3_42_reuse.json)。','',
        '[资产与来源](checks/G0.json) · [C3 数值与跳层](checks/gates_C3.json) · [清单](plans/manifest.json) · [补训判据](plans/decision_42.json) · [B1 审计](review/profiler/审计.md)'])
    if (R/'R12_handoff.json').exists():return
    tmp=OUT/'tmp/progress.md'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'RETURN.md')
if __name__=='__main__':update()
