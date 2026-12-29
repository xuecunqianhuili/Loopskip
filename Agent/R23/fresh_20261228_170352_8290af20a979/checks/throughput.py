"""R23. Explicit evaluation identifiers only. Cross-check two matched harness runs."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone, timedelta
from itertools import combinations
import json
import os
from pathlib import Path
import shlex
import sqlite3
import sys

import numpy as np

from recheck import RID, W, local, read, rows, sha, verify_episode

BJ = timezone(timedelta(hours=8))


def fmt(ns):
    return datetime.fromtimestamp(ns/1e9,tz=BJ).isoformat(timespec="milliseconds")


def _memory(start,end,pids):
    snapshots=[]
    high={}
    with local(W/"logs/telemetry.jsonl").open() as file:
        for line in file:
            if not line.endswith("\n"):
                continue  # writing current measurement
            record=json.loads(line)
            t=record["ts_ns"]
            if t < start or t > end:
                continue
            assert record["run_id"] == RID
            procs=[p for p in record["procs"] if p["pid"] in pids]
            for p in procs:
                high[p["pid"]] = max(high.get(p["pid"],0),p["used_mib"])
            if procs:
                snapshots.append(dict(ts_ns=t, processes=procs, total_mib=sum(p["used_mib"] for p in procs)))
    return {"peak_sample":max(snapshots,key=lambda e:e["total_mib"],default=None),
            "sample_count":len(snapshots),"pid_max_sampled_mib":high}


def _intersections(a,b):
    i=j=0
    hits=[]
    while i<len(a) and j<len(b):
        x,y=a[i],b[j]
        start=max(x["ts"],y["ts"])
        end=min(x["end_ts"],y["end_ts"])
        if start<end:
            hits.append(dict(step_a=x["step"], step_b=y["step"], start_s=start, end_s=end, duration_s=end-start))
        if x["end_ts"]<=y["end_ts"]:
            i+=1
        else:
            j+=1
    return hits


def measure(eval_id):
    out=local(W/"records"/eval_id)
    assert out.parent == W/"records" and out.name==eval_id
    manifest=read(out/"manifest.json")
    assert manifest["run_id"]==RID and manifest["eval_id"]==eval_id and manifest["policy"]=="F60"
    db=local(out/f"recording-{eval_id}.sqlite")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as conn:
        conn.row_factory=sqlite3.Row
        items=list(conn.execute("SELECT * FROM work_queue ORDER BY item"))
        results=list(conn.execute("SELECT * FROM episode_results ORDER BY rowid"))
        shards=list(conn.execute("SELECT * FROM eval_shards"))
        assert len(items)==len(manifest["rows"]) and all(x["done"] for x in items)
        assert len(shards)==manifest["num_shards"] and all(x["complete"] for x in shards)
    ok=[x for x in results if x["status"] in ("success","fail")]
    err=[dict(x) for x in results if x["status"]=="error"]
    assert len(ok)==len(items)>0 and len(ok)+len(err)==len(results)
    audits=[]
    intervals={}
    for x in ok:
        audit, control, _ = verify_episode(out/"episodes"/x["eid"]/"result.json",True)
        audits.append(audit)
        intervals[x["eid"]]=control
    episodes=sorted([a["result"] for a in audits],key=lambda e:e["start_ns"])
    pids={e["env_pid"] for e in episodes}
    replicas={e["service_pid"] for e in episodes}
    plans=sorted([dict(p, key=a["result"]["key"], eid=a["result"]["eid"],service_pid=a["result"]["service_pid"])
                  for a in audits for p in a["plans"]],key=lambda p:p["request_ns"])
    start,end=min(e["start_ns"] for e in episodes),max(e["end_ns"] for e in episodes)
    elapsed=(end-start)/1e9
    assert elapsed>0 and len({x["key"] for x in episodes})==len(episodes)
    queue=[p["queue_ms"] for p in plans]
    overlaps=[]
    resets=[]
    for x,y in combinations(episodes,2):
        assert x["eid"]!=y["eid"]
        if x["env_pid"] == y["env_pid"]:
            assert x["end_ns"]<=y["start_ns"] and x["sid"]==y["sid"]
            resets.append(dict(env_pid=x["env_pid"],sid=x["sid"],from_eid=x["eid"],to_eid=y["eid"],
                               before=x["key"],after=y["key"],before_instruction=x["instruction"],
                               after_instruction=y["instruction"],unused_executable_rows=24*x["plans"]-x["steps"],
                               new_first_step=0, first_command_validated=True, reset_checked=True))
            continue
        a,b=intervals[x["eid"]],intervals[y["eid"]]
        window=min(x["end_ns"],y["end_ns"])-max(x["start_ns"],y["start_ns"])
        if window <= 0:
            continue
        hits=_intersections(a,b)
        overlaps.append(dict(a=x["key"],b=y["key"],eid_a=x["eid"],eid_b=y["eid"],pid_a=x["env_pid"],
                             pid_b=y["env_pid"],shard_a=x["shard_id"],shard_b=y["shard_id"],
                             service_pid=x["service_pid"] if x["service_pid"]==y["service_pid"] else None,
                             environment_overlap_s=window/1e9, control_overlap_s=sum(h["duration_s"] for h in hits),
                             simultaneous_controls=len(hits), longest=max(hits,key=lambda h:h["duration_s"],default=None)))
    return dict(eval_id=eval_id, database=str(db), rows=manifest["rows"], shards=len(shards),
                environments=len(pids), replicas=len(replicas), batch=1, episodes=episodes, plans=plans,
                memory=_memory(start,end,pids|replicas), start_ns=start,end_ns=end,elapsed_s=elapsed,
                completed=len(ok),errors=err,error_rate=len(err)/len(results),episodes_per_hour=len(ok)*3600/elapsed,
                build_mean_s=float(np.mean([e["build_s"] for e in episodes])),queue_mean_ms=float(np.mean(queue)),
                queue_p95_ms=float(np.percentile(queue,95)),predict_mean_ms=float(np.mean([p["predict_ms"] for p in plans])),
                torch_peak_mib=max(p["peak_bytes"] for p in plans)/2**20,
                torch_reserved_peak_mib=max(p["peak_reserved_bytes"] for p in plans)/2**20,
                overlaps=overlaps,resets=resets)


def describe_pair(lines, pair):
    assert pair["run_id"]==RID and pair["valid"] and "harness" in pair
    n=pair["native"]["result"]
    b=pair["harness"]
    h=b["result"]
    p=b["plans"][0]
    c=pair["comparison"]
    lines.extend([
        f"## {h['setting']} 工程局",
        "",
        f"场景键 `{h['key']}`，候选种子 {h['seed']}，原生指令 “{h['instruction']}”。",
        f"框架 eval ID 为 `{h['eval_id']}`。SQLite 领取行号 {b['recording']['task_idx']}，shard {h['shard_id']}，"
        f"session `{h['sid']}`，episode `{h['eid']}`。",
        f"环境 PID {h['env_pid']} 使用渲染设备 `{h['render']['uuid']}`，Vulkan PCI `{h['render']['render_pci']}`。"
        f"预测 PID {h['service_pid']} 使用 `{h['gpu']}`。",
        "",
        "|入口|实际规划|控制步/任务上限|原生终局|成功位|建场至终局 s|",
        "|---|---:|---:|---|---:|---:|",
        *[f"|{name}|{x['plans']}|{x['steps']}/{x['step_limit']}|{x['termination']}|{int(x['success'])}|{x['wall_s']:.3f}|"
          for name,x in (("作者 deque",n),("harness",h))],
        "",
        f"第一包请求于北京时间 {fmt(p['request_ns'])}。客户端与服务端逐字节核对三路 RGB、本体和原始指令。"
        f"噪声 SHA-256 为 `{p['sha256']['noise']}`。"
        f"服务实际调用 {p['calls']} 块，两次分别按原槽 {p['slots'][0][0]}–{p['slots'][0][-1]}、"
        f"{p['slots'][1][0]}–{p['slots'][1][-1]} 顺序执行。"
        f"32×14 动作包 SHA-256 为 `{p['sha256']['actions']}`。本局累计调用 {b['calls']} 次。",
        "",
        f"第一条绝对 qpos 命令为 `{b['first_command']}`。",
        f"环境在执行前的状态为 `{b['first_before']}`，执行后为 `{b['first_after']}`。"
    ])
    if b["feedback"]:
        t=b["feedback"][0]
        lines.extend(["",f"第 {t['step']} 个命令在 {fmt(int(t['previous_control_end_s']*1e9))} 执行完成。"
                      f"重新观测时刻为 {fmt(int(t['new_env_observation_s']*1e9))}。"
                      f"第二次服务请求于 {fmt(t['server_request_ns'])} 抵达。"
                      f"新本体向量与上一次执行后逐元素相同，和上个规划边界相比有变化的相机为 `{t['views_changed']}`。"
                      f"新本体向量为 `{t['new_state']}`。"])
    else:
        lines.extend(["","本局只有一包动作，跨规划反馈需另用独立工程局核验。"])
    lines.extend(["",f"同噪声核验{'通过' if c['same_noise'] else '失败'}。"
                  +("两端复核字段全部精确一致。" if c["exact"] else
                    f"执行 {c['first_difference']['step_before']} 步后首次分歧字段为 `{c['first_difference']['field']}`。"
                    f"终局{'相同' if c['same_terminal'] else '不同'}。"),
                  "",
                  f"* 原生逐步记录 `{n['steps_file']}`",
                  f"* 框架逐步记录 `{h['steps_file']}`",
                  f"* 仿真反馈 `{h['record_dir']}/sim_steps.jsonl`",
                  f"* 客户端请求 `{h['plans_file']}`",
                  f"* 服务端请求 `{h['record_dir']}/service_requests.jsonl`",
                  f"* 首包输入、动作及张量目录 `{p['folder']}`",
                  f"* 原始数据库 `{h['db']}`",
                  f"* 复核报告 `{pair['report_path']}`",
                  ""])


def matched_inputs(single,parallel):
    left={r["key"]:r for r in single["episodes"]}
    right={r["key"]:r for r in parallel["episodes"]}
    assert left.keys()==right.keys()
    matches=[]
    for key in left:
        x,y=left[key],right[key]
        for field in ("task","setting","seed","instruction","step_limit","policy"):
            assert x[field]==y[field],(key,field)
        matches.append(dict(key=key,same_initial=x["initial"]==y["initial"],
                            same_scene=x["initial"]["scene_sha256"]==y["initial"]["scene_sha256"],
                            same_cameras=x["initial"]["camera_sha256"]==y["initial"]["camera_sha256"],
                            observations={f:x["initial"]["hashes"][f]==y["initial"]["hashes"][f]
                                          for f in ("head","left","right","state")}))
    return matches


def describe_runs(lines,single,parallel):
    lines.extend(["## 同清单吞吐与重置","",
                  "|运行|进程 / 副本 / shards / B|有效局|总时长 s|有效局/h|建场均值 s|排队均值 / P95 ms|模型峰值 MiB|进程合计采样峰值 MiB|异常数 / 尝试数|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name,d in (("单环境",single),("多环境",parallel)):
        pm=d["memory"]["peak_sample"]
        peak=pm["total_mib"] if pm else "无样本"
        lines.append(f"|{name}|{d['environments']} / {d['replicas']} / {d['shards']} / {d['batch']}|{d['completed']}|"
                     f"{d['elapsed_s']:.3f}|{d['episodes_per_hour']:.2f}|{d['build_mean_s']:.3f}|"
                     f"{d['queue_mean_ms']:.2f} / {d['queue_p95_ms']:.2f}|{d['torch_peak_mib']:.1f}|"
                     f"{peak}|{len(d['errors'])}/{d['completed']+len(d['errors'])}|")
    lines.extend(["","同一输入清单从首次开始建场计时至最后一个原生终局，包含专家筛选、二次建场、推理、仿真与录制，"
                  "不含加载常驻模型。模型峰值取 PyTorch 实际分配高水位，进程合计使用每 5 秒 nvidia-smi 采样的本轮进程，短峰可能漏采。"
                  "排队时间从服务端完成解码计算至开始单请求处理，不能据此推断独立 B1 延迟。",""])
    markers=[]
    for e in parallel["episodes"]:
        cfg=read(local(e["db"]).parent/f"shard_{e['shard_id']}_{e['sid']}.config.json")
        argv=cfg["argv"]
        if "--job" in argv:
            job=read(argv[argv.index("--job")+1])
            if job["run_id"]==RID and job.get("align_start"):
                markers.append(e["eid"])
    if markers:
        lines.append("本次并发测试在各分片完成第一帧观测后同步开始推理，等待时间计入总墙钟。单环境连续重置可复用已初始化的仿真资源。")
    lines.append("这是同清单工程测试。局数和各进程的首次初始化开销会影响吞吐估计。")
    matches=matched_inputs(single,parallel)
    count=sum(x["same_initial"] for x in matches)
    lines.append(f"输入行逐项一致，重建后场景、相机和首帧哈希精确相同的局数为 {count}/{len(matches)}。")
    lines.append("")
    for d in (single,parallel):
        lines.append(f"* `{d['eval_id']}` 的录制原件为 `{d['database']}`。")
    lines.append("")
    for r in single["resets"][:1]:
        lines.append(f"同一环境 PID {r['env_pid']} 由 `{r['before']}` 切换至 `{r['after']}`。"
                     f"前一局还有 {r['unused_executable_rows']} 条可执行命令。后一局从第 0 次请求开始，"
                     f"第一条命令逐元素等于其新动作包行 0。指令分别为 “{r['before_instruction']}” 和 “{r['after_instruction']}”。")
    for o in parallel["overlaps"]:
        hit=o["longest"]
        if not hit:
            continue
        lines.append(f"分片 {o['shard_a']} 与 {o['shard_b']} 的环境 PID {o['pid_a']} 和 {o['pid_b']} 同时存活 "
                     f"{o['environment_overlap_s']:.3f} 秒。两个进程的原生 take_action 调用时间交集之和为 "
                     f"{o['control_overlap_s']:.3f} 秒。第 {hit['step_a']} 与第 {hit['step_b']} 个控制调用在北京时间 "
                     f"{fmt(int(hit['start_s']*1e9))} 至 {fmt(int(hit['end_s']*1e9))} 重叠。"
                     +(f"二者共享预测服务 PID {o['service_pid']}。" if o['service_pid'] else "两者使用不同的服务。"))
        break
    else:
        lines.append("未观察到两个环境的控制调用同时推进。")
    lines.append("")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,required=True,action="append")
    p.add_argument("--single")
    p.add_argument("--parallel")
    p.add_argument("--out",type=Path,default=W/"checks/harness.md")
    args=p.parse_args()
    if bool(args.single)!=bool(args.parallel):
        p.error("--single and --parallel must be supplied together")
    out=local(args.out)
    pairs=[dict(read(x),report_path=str(local(x))) for x in args.pair]
    lines=["# R23 原生与框架闭环核验","",f"run_id 为 `{RID}`。实现和版本见 [harness_api.md](harness_api.md)。",""]
    for pair in pairs:
        describe_pair(lines,pair)
    if args.single:
        s,t=measure(args.single),measure(args.parallel)
        assert s["rows"]==t["rows"] and s["eval_id"]!=t["eval_id"]
        path=out.with_suffix(".timing.json")
        raw={"run_id":RID,"single":s,"parallel":t,"manifest_rows_sha256":sha(s["rows"]),
             "matched_scenes":matched_inputs(s,t),"throughput_ratio":t["episodes_per_hour"]/s["episodes_per_hour"]}
        path.write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
        describe_runs(lines,s,t)
        lines.append(f"分片明细、时间戳及显存采样证据位于 `{path}`。")
    else:
        lines.extend(["## 并发核验","","尚未计入单环境和多环境吞吐对照。",""])
    lines.extend(["","## 复算","","在本轮 WORK 内执行以下命令。","","```bash","source bin/active"])
    for pair in pairs:
        lines.append(shlex.join(["python","checks/recheck.py","--native",pair["native_path"],
                                 "--harness",pair["other_path"],"--out",pair["report_path"]]))
    lines.extend([shlex.join(["python",*sys.argv]),"```",""])
    temp=out.with_suffix(".md.pending")
    temp.write_text("\n".join(lines))
    temp.replace(out)
    print(out)


if __name__=="__main__":
    main()
