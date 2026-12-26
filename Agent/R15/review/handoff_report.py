from pathlib import Path
import json
from labels_index import atomic
from common import read,digest
def publish():
    h=read('checks/handoff.json')
    a=read('plans/run.json')
    assert h['release']==digest('plans/run.json')
    msg=['# R15 交接记录','',f"北京时间 {h['time']} 的快照。后续以 [实时状态](STATUS.json)、[总控日志](logs/supervisor.log) 和 [返回报告](RETURN.md) 为准。北京时间 12 月 25 日 10:00 生成 MORNING.md，若先完成则立即写入。",'',
        f"tmux 独立 socket 位于 `{h['socket']}`，会话 `r15:night`。父进程链为 PID 1 → tmux {h['server']} → 总控 {h['pane']}。总控持有独占锁，worker 分进程组，输入关闭。无需 Codex、SSH、转发或交互确认。主机重启、强制清理及驱动故障仍可中断运行。",'',
        '|北京时间|阶段|片数|train|dev|正式步数|已交波数|预计完成|','|---|---|---:|---:|---:|---:|---:|---|']
    for x in h['heartbeat']:
        msg.append(f"|{x['heartbeat']}|{x['stage']}|{x['shards']}|{x['train']}|{x['dev']}|{x['step']}|{x['waves']}|{x['eta']}|")
    msg+=['','打标阶段的总 ETA 由实测候选吞吐和历史 BS2-42 墙钟估算，尚未计入新等卡、门禁及训练。进入正式闭环后使用实测波吞吐。','','|GPU|UUID|进程号|最近提交|峰值预留 MiB|提交时可用 MiB|','|---:|---|---:|---|---:|---:|']
    for w in sorted(h['workers'],key=lambda r:r['gpu']):
        x=w['last_two'][-1]
        msg.append(f"|{w['gpu']}|{w['uuid']}|{w['pid']}|{x['split']} {x['shard']}|{x['peak_mib']}|{x['free_mib']}|")
    msg+=['','## 运行边界','',
      '仅冻结的 R10F F5 第 10,850 步合并 EMA 与原生统计量参与推理。已隔离系统 cuDNN 9.10 的早期产物，新进程使用 easywam 随附的 9.19。只训练路由头，固定 CPU 四线程。二选一仅作独立离线诊断。',
      '', '已通过资产与窗口检查、8 卡标签一致性、隔离短训与重启、部署重载、全部 21 条掩码、B4 混合及占位、4 局隔离测试、计时回放及报告复核。小样本路径为 run/smoke 和 review/labels，不计正式成绩。',
      '', '其后按全量标签复核 → 正式训练与选权 → 冻结部署 → 双冷启动 → 500 波闭环 → 原始数据独立复核自动执行。最终以 DONE 的 SHA256 校验为准。异常仅在修复原因后执行 `bash launch.sh` 续接。',
      '', f"运行签名 `{a['signature']}`。详见 [发布清单](plans/run.json)、[进程证据](checks/handoff.json) 和 [隔离验收](run/smoke/checks/acceptance.json)。"]
    atomic('HANDOFF.md',('\n'.join(msg)+'\n').encode())
if __name__=='__main__':publish()
