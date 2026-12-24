"""Produce a compact independent throughput table after all native checks."""
import csv,json
from pathlib import Path
from bench_query import root
R=root.parent.parent
def read(path):return json.loads(path.read_text())
rows=list(csv.DictReader((R/'harness_benchmark.csv').open()))
sums=read(root/'service_windows.json')
assert [r['name'] for r in rows]==['B1','B2','B1warm']
out=['## 逐批与逐局复核','',
'|组|开始/模型就绪/结束 UTC|eval_id|有效局|成功|总秒|总局/h|活跃局/h|步/s|相对 B1|相对 B1warm|批1/批2 调用|框架错误/重试|',
'|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    t='/'.join(r[k][11:19] for k in ['start_utc','model_ready_utc','end_utc'])
    distr=json.loads(r['distribution'])
    out.append(f"|{r['name']}|{t}|{r['eval_id']}|{r['valid']}|{r['success']}|"+
      ''.join(f"{float(r[k]):.3f}|" for k in ['wall_s','episodes_h','active_episodes_h','steps_s','speedup','speedup_vs_B1warm'])+
      f"{distr.get('1',0)}/{distr.get('2',0)}|{r['errors']}/{r['restarts']}|")
out.extend(['','单次规划以各次实际等待统计，单位毫秒，列出 p50 / p95。末列为两局各自客户端累计规划等待秒。批量服务时间按请求感知的整批耗时统计。','',
    '|组|客户端|排队|通信残差|服务其他|模型|Spatial / Long|','|---|---:|---:|---:|---:|---:|---:|'])
for r in rows:
    j=read(root/r['name']/'verified.json')
    fields=['roundtrip_ms','queue_ms','transport_residual_ms','server_other_ms','total_ms']
    out.append('|'+r['name']+'|'+''.join(f"{j['timing'][k]['p50']:.2f} / {j['timing'][k]['p95']:.2f}|" for k in fields)+
        ' / '.join(f"{v['timing']['roundtrip_ms']['sum']/1000:.3f}" for v in j['episodes'].values())+'|')
out.extend(['',
    'B2 第一个 Long 请求单样本。从两个客户端都曾开始规划，至第一个任务最后一步结束的 99.47 秒内，10 批均为 2，余下 23 批 Long 全为 1。以相同规划位置对照，20 个请求服务耗时按每批只计一次，三组结果如下。轨迹分叉后，同一位置的实际图像会变化。',
    '',
    '|组|20 请求服务秒|折合每请求秒|尾段 23 请求服务秒|尾段排队秒|',
    '|---|---:|---:|---:|---:|'])
for name,w in sums.items():
    a,b=w['overlap'],w['tail']
    assert (a['queries'],b['queries'])==(20,23)
    out.append(f"|{name}|{a['server_seconds']:.3f}|{a['mean_server_ms_per_query']/1000:.3f}|{b['server_seconds']:.3f}|{b['queue_seconds']:.3f}|")
result='\n'.join(out)
print(result)
doc=R/'bench.md'
if '## 逐批与逐局复核' in doc.read_text():assert result in doc.read_text()
else:
    with doc.open('a') as f: print('\n'+result,file=f)
