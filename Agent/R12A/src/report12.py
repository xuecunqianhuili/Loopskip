"""Human-readable work log and handoff report, regenerated from committed evidence."""
from base12 import *
import csv
def lines(p):return [json.loads(t) for t in Path(p).read_text().splitlines() if t.strip()] if Path(p).exists() else []
def f(x,n=5):return '—' if x is None else f'{x:.{n}f}'
def elapsed(t):return f'{int(t//3600)} 小时 {int(t%3600//60)} 分 {int(t%60)} 秒'
def report(stage,summary=None,detail='',release=None):
    index=read('plans/index.json');state=read('STATUS.json')
    total=read('logs/start.json')['started']
    version=state.get('current_version')
    spec=read(f'plans/{version}/manifest.json',{}) if version else {}
    source=read(summary) if summary else {}
    timing=source.get('timing',{})
    data=source.get('cases',{})
    final=read(release) if release else {}
    if final:data={final['fast']:data[final['fast']]}
    rows=list(data)
    paths=' / '.join('S + '+r for r in rows) if rows else '、'.join(state.get('routes','SAB'))
    report_time=time.time()
    stage_time=state.get('verified_at_epoch',report_time) if summary else report_time
    if final:stage_time=state.get('release_at_epoch',report_time)
    address='bash '+str(OUT/'reproduce_commands.sh')+' selftest'
    out=['# LooSkip R12A · LIBERO Router 离线数据','',
         f"**{stage}**　{detail}",'',
         f"LeRobot v3.0 的 4 个训练分片共 40 个任务、1,712 条示范、{index['frames']:,} 帧。按示范划分后得到 **{index['windows']:,}** 个完整窗口。train 为 1,542 条轨迹和 30,598 个窗口，dev 为 170 条轨迹和 3,372 个窗口。排除 {index['excluded']:,} 个不足 8 步的尾部起点。",
         '',f"策略为 **{spec.get('model','C3')}** 的第 {spec.get('step',6510):,} 步合并 EMA，路径为 **{paths}**。四段 FP32 特征依次为 V4 均值 1,536 维、V4−V3 均值 1,536 维、文本掩码均值 4,096 维、本体 8 维，共 **7,176 维**。", '']
    if final:
        out += [f"R11 锁定 {final['model']} 的 S + {final['fast']}。43 复核为 {final['lock']['validation_43']}。验签见 [记录]({Path(release).relative_to(OUT)})。",'']
        if stage=='READY':out+=['正式入口为 [router_dataset.json](results/router_dataset.json)。','']
    elif data:
        out+=['候选按路径隔离，默认加载器仍关闭。候选清单见 [候选索引]('+str(Path(summary).relative_to(OUT))+')。','']
    else:
        out+=[f"已提交 {state.get('progress',{}).get('features',0):,} 个窗口，距启动 {elapsed(report_time-total)}。全量统计仍在等待核验。",'']
        dev=read(f"checks/{version}/dev-{state.get('routes','SAB')}.json",{})
        if dev:
            for route,d in dev['diagnostics'].items():
                out+=[f"dev 暂报 · {route} 的 y 均值 {d['main']['mean']:.6f}，正值 {d['main']['positive']:.2%}，噪声审计 Pearson {d['audit']['pearson']:.4f}，翻转率 {d['audit']['flip']:.2%}。",'']
    if timing:
        ms=timing['batch_ms']
        out+=[f"从启动到核验共 {elapsed(stage_time-total)}，生成阶段墙钟为 {elapsed(timing['generation_wall_s'])}。生成吞吐为 {timing['generation_samples_s']:.2f} 个有效窗口/秒和 {timing['planning_batches_s']:.2f} 个静态批/秒。从启动到末次提交为 {timing['overall_samples_s']:.2f} 个窗口/秒。已提交构造占用 {timing['gpu_hours_committed']:.3f} GPU 卡时，按工作进程首次到末次提交计为 {timing['gpu_hours_worker_first_to_last_commit']:.3f} 卡时。峰值 allocated / reserved 为 {timing['allocated_peak_MiB']:.1f} / {timing['reserved_peak_MiB']:.0f} MiB，探测进程占用 {timing['probe_peak_MiB']} MiB。",'',
          '同步 B4 平均批耗时包括共享视觉及池化 '+f(ms['visual_s'],2)+' ms、慢路 S '+f(ms['S_s'],2)+' ms、'+'、'.join(r+' '+f(ms[r+'_s'],2)+' ms' for r in rows)+f"。主结果平均 {ms['main_s']:.2f} ms，包含 dev 审计的请求平均 {ms['request_s']:.2f} ms。",'']
    yields=lines('logs/yields.jsonl')
    out+=[f"记录到 {len(yields)} 次让卡或准入退出，详见 [日志](logs/yields.jsonl)。首次缩放检查暴露了抗锯齿浮点舍入，保留 R11 原值。G1 初次审计覆盖了主噪声测试记录，分离后换签名重跑，旧记录没有进入生成。",'']
    if data:
        out+=['| Fast | 划分 | y 均值 | P05 | P50 | P95 | 正值 | 负值 | 近零 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        per_task={};metrics={}
        for r,case in data.items():
            m=read(OUT/case['manifest']['path'])
            metrics[r]=read(OUT/m['statistics']['path'])
            with (OUT/m['per_task']['path']).open() as stream:per_task[r]=list(csv.DictReader(stream))
            for s,v in metrics[r].items():
                out.append(f"| {r} | {s} | {v['y_mean']:.6f} | {v['y_q05']:.6f} | {v['y_q50']:.6f} | {v['y_q95']:.6f} | {v['y_positive']:.2%} | {v['y_negative']:.2%} | {v['y_near_zero']:.2%} |")
        out+=['','| Fast | dev Pearson | Spearman | 符号翻转 | 双侧明显偏好数 | 子集同向率 | 前 20% 重合 | 40 任务耗时与误差 |','|---|---:|---:|---:|---:|---:|---:|---|']
        for r,case in data.items():
            v=metrics[r]['dev']
            link=(final or read(OUT/case['manifest']['path']))['per_task']['path']
            out.append(f"| {r} | {f(v['audit_pearson'],4)} | {f(v['audit_spearman'],4)} | {v['audit_flip']:.2%} | {v['audit_both_clear']} | {f(v['audit_both_clear_agreement'],4)} | {v['audit_top20_overlap']:.2%} | [CSV]({link}) |")
        if all(v['dev']['y_positive']>.95 for v in metrics.values()):
            out+=['','dev 的收益符号高度偏斜。所有连续值和少数负值均原样保留，符号占比不能当作闭环指标。']
        check=read(OUT/source['validation']['path'])
        out+=['',f"独立 FP64 复算的最大标签差为 {check['max_y_abs']:.3g}，近零符号差异 {len(check['near_zero_sign_differences'])} 条。", '']
    out+=['在服务器直接运行加载自检。若仍在构造，该命令仅检查已提交部分。','','```bash',address,'```','',
          '## 监督定义和适用范围','',
          'E6 是归一化动作前六维 48 个绝对误差的均值，Eg 是八个离散夹爪命令的不匹配率。E = E6 + 0.1 × Eg，y = E(Fast) − E(S)。正值表示慢路更接近示范，负值表示快路更接近示范。一次夹爪命令分歧贡献 0.0125。保留所有连续值，不做二值化、加权或过采样。','',
          '近零指 |y| ≤ 0.001，可能与正负比例重叠。翻转要求两次收益乘积小于零。两次 |y| 都大于 0.001 才归入明显偏好诊断子集，该阈值没有统计显著性的含义。前 20% 按 y 降序并按窗口键哈希打破并列，向上取整。审计重置 CPU seed 42，和主结果共用当前视觉、B4 槽位及物理卡，审计记录单独保存。','',
          'dev 只用于 Router 轨迹级开发，底座可能见过示范。示范误差差值是离线代理，不能证明闭环成功率提高，也不参与 R11 选路。本轮没有训练 Router、修改策略、启动模拟器或逐局评测。','',
          '## 复核与接续','',
          f"权重文件为 `{spec.get('path',str(C3))}`，SHA256 为 `{spec.get('sha256',C3_SHA)}`。原生统计量 SHA256 为 `{STAT_SHA}`。",'',
          '轨迹排序、切分和键协议见 [split](plans/split.json)、[索引](plans/index.json)、[批计划](plans/batches.npz)、[测试向量](plans/key_vectors.json) 及 [G0](checks/G0.json)。固定 H=E=8、Kv=4、同步 B4，执行 FP32 权重、BF16 autocast。原槽 20、26 取残差更新后输出，全部 392 个视觉 token 有效，文本取追加本体前的有效 token。本体直接存原生 Min-Max 值。没有额外标准化。','',
          '在本目录运行 `bash reproduce_commands.sh inspect` 查看进度，`resume` 接续，`verify` 独立复算，`finalize` 核对交接。发布前只可通过显式候选入口检查。正式发布后运行 `source env.sh`，再在 Python 中使用 `from router_data import load_router_data`。按 train 或 dev 迭代，每次返回一片 `(X, y)`，形状分别为 [n,7176] 和 [n]。','']
    if data:
        out+=['## 逐任务构造耗时','',
              '每个真实槽从预处理请求进入到该批结果可用计时，含同批等待，跨任务批按槽归属。占位无标签。主结果耗时包含当时计算的全部候选，dev 完整请求另含审计。批耗时不折算为 B1。GPU 卡时按已提交推理和落盘区间求和，不含门禁、冷启动、失败重试和监控。整局逐任务耗时沿用 R11，动态路径留待 R12B。','',
              '| 套件/任务 | train 窗口 | dev 窗口 | 主结果 ms | 含审计请求 ms |','|---|---:|---:|---:|---:|']
        for v in per_task[rows[0]]:
            out.append(f"| {v['task']} | {v['train_windows']} | {v['dev_windows']} | {float(v['mean_main_ms']):.2f} | {float(v['mean_request_ms']):.2f} |")
    out.extend(['',f"记录时间为北京时间 {now()}。"])
    put(OUT/'RETURN.md',('\n'.join(out)+'\n').encode(),True)
