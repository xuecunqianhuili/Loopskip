"""Current status, replaced by the evidence-based final report once all runs finish."""
from common import *
from devices import now
import time
from eval_cases import CASES,RULERS
from pathlib import Path

def optional(path):
    return read(path) if path.exists() else {}

def update():
    state=optional(LOG/'pipeline.json')
    status=state.get('stage','gate1')
    if status in ('report','verify','done') or (OUT/'summary_metrics.json').exists(): return
    live=optional(LOG/'train_live.json')
    gate=optional(C/'checkpoint_gate.json')
    dry=gate.get('dry') or optional(C/'tmp_ckpt_test/dry_done.json')
    ruler=optional(C/'deterministic_ruler.json')
    lines=['# R08　原生 LoopedWAM-E 8/8 执行记录','',
           f"**尚未完成全量验收**　阶段 `{status}`，更新时间 {now()}。",
           '','未完成全部 2,000 局的配置不计正式总分。收敛判断、配对检验和架构建议等待完整结果。','',
           '## 训练与门禁','',
           f"Gate 0 为 {optional(C/'gate0.json').get('status','待核验')}，Gate 1 为 {gate.get('status','测试中')}。"
           ' 单权重联合训练 40 任务、1,712 条示范、277,713 个有效窗口。'
           ' 视觉和动作均为 3+6×4+3，官方 Min-Max。详见 [架构与历史审计](audit_architecture.md)。','']
    if dry:
        lines.extend([f"八卡试跑稳定段 {dry['sec_step']:.3f} 秒/步，峰值分配 {dry['peak_alloc_gib']:.2f} GiB，"
            f"最低余量 {dry['minimum_free_gib']:.2f} GiB，最大数据等待 {dry['max_data_wait']:.3%}。"
            f"共用 GPU，按测速折算纯训练约 {dry['eta_train_h']:.2f} 小时，保存、离线探针和评测另计。",''])
    if dry and dry["config"].get("use_gradient_checkpointing"):
        lines.extend([f"已启用 `use_gradient_checkpointing=true`。每 {dry['config']['checkpoint_stride']} 个视觉虚拟层重算一层，动作侧不重算。",''])
    if live:
        lines.extend([f"最近更新 {live['step']:,} / 65,100 步，第 {live['epoch']} 轮。"
           f" 当前总损失 {live['loss_total']:.6f}，FM {live['loss_fm']:.6f}，自洽 {live['loss_sc']:.6f}，"
           f"梯度范数 {live['grad_norm']:.5f}。近期 {live['steps_s']:.3f} 步/秒，"
           f"按此估计剩余更新耗时 {live['eta_s']/3600:.2f} 小时。",'',
           f"训练进程累计 {live['elapsed']/3600:.3f} 小时，约 {8*live['elapsed']/3600:.2f} 卡时。"
           ' [逐步训练记录](train_metrics.csv) · [监控](logs/last_health.json)',''])
    if ruler:
        lines.extend([f"Long 自检 {ruler['status']}，两次各 20 局，首动作一致 {ruler['first_identical']}/20，"
           f"全轨迹一致 {ruler['trajectory_identical']}/20，成功数 {ruler['successes']}。",''])
    for p in [LOG/'restarts.jsonl',LOG/'errors.jsonl']:
        if p.exists(): lines.extend([f"异常与恢复记录见 [{p.name}](logs/{p.name})。",''])
    files=optional(OUT/'manifest.json').get('files',{})
    if files:
        lines.extend(['## 已归档权重和断点','','|路径|步数|字节|SHA256|','|---|---|---|---|'])
        for k,v in sorted(files.items()):
            lines.append(f"|{v['path']}|{v['step']}|{v['size_bytes']}|`{v['sha256']}`|")
    lines.extend(['','## 正式评测进度','','|配置|已归档完整任务|','|---|---|'])
    for case in dict.fromkeys(CASES+("H8_ep15_N5",)):
        lines.append(f"|{case}|{len(list((OUT/'results'/case).glob('*/task*.json')))}/40|")
    lines.extend(['','在本目录用 `bash reproduce_commands.sh inspect` 检查进度。完整归档生成后可用 `bash reproduce_commands.sh verify` 离线复核。',''])
    p=OUT/'RETURN.md'
    tmp=p.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(p)
if __name__=='__main__': update()
