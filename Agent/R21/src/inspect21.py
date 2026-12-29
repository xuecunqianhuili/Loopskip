"""Check live receipts without touching training or formal decisions. No success metrics during the run."""
from pathlib import Path
import time,sys,json,datetime,os,hashlib,subprocess,fcntl
from collections import Counter
def read(p):return json.loads(Path(p).read_bytes())
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def inspect():
    s=read('STATUS.json');stage=s['stage']
    report=dict(at=stamp(),stage=stage,heartbeat=s['heartbeat'],pid=s['pid'],error=s['error'],gpus=s['gpus'],workers=len(s['active']),
                rate_per_hour=s.get('rate_per_hour'),eta=s.get('eta'),last_commit=s.get('progress_at'),retries=s.get('retries'),
                suffix_steps=s['suffix_steps'],cpu_idle_cores=s.get('cpu_idle_cores'),b1=s['timing'])
    waiting=[]
    for pid,v in s['active'].items():
        if v['unit']=='loading':
            data=Path(v['log']).read_text(errors='replace')
            if 'waiting without CUDA' in data and 'admission ready' not in data:waiting.append(pid)
    report.update(waiting_without_gpu=waiting,workers=len(s['active'])-len(waiting))
    files={};recent=[];sig=read('plans/collection.json')['signature']
    for name,folder,scale in [('main','collection/branch',4),('A','collection/smoke/branch',4),('suffix','collection/suffix/branch',1),
                              ('Adaptive','recordings/Adaptive',4),('Shuffle','recordings/Shuffle',4)]:
        entries=list(Path(folder).glob('*.json'))
        if name=='A':
            files['B']=4*sum(p.stem.endswith('_u') for p in entries)
            entries=[p for p in entries if p.stem.endswith('_null')]
        files[name]=len(entries)*scale if name!='suffix' else sum(len(read(p)['rows']) for p in entries)
        if entries:recent.append(max(entries,key=lambda p:p.stat().st_mtime))
        if name=='main':
            for k in ('fast','slow'):files[k]=4*sum(p.stem.endswith('_'+k) for p in entries)
    for f in recent:
        x=read(f);assert canonical(x['rows'])==x['sha256']
        if f.parts[0]=='collection':
            assert x['signature']==sig and x['cert']==hashlib.sha256(Path(f"checks/collection_gpu{x['gpu']}.json").read_bytes()).hexdigest()
        else:assert x['execution']['signature']==read('plans/run.json')['spec']['inference'][f.parts[1]]
    report.update(files=files,last_validated=list(map(str,recent)))
    report['clean']=not bool(report['error']) and (stage=='DONE' or Path('/proc',str(s['pid'])).exists())
    report['time_since_heartbeat']=round(time.time()-datetime.datetime.fromisoformat(s['heartbeat']).timestamp(),1)
    report['timing_rounds']={k:len(list(Path('results/latency_raw').glob('*/'+k+'_*.json'))) for k in ('plain','replay')}
    report['gpu_free_mib']={k:d['free'] for k,d in s.get('capacity',{}).items()}
    report['free_GiB']=int(os.statvfs('.').f_bavail*os.statvfs('.').f_frsize/2**30)
    checks=Path('logs/active_inspections.jsonl')
    if checks.exists():
        previous=[json.loads(t) for t in checks.read_bytes().splitlines() if t]
        old=previous[-1]
        report['increment']={k:v-old['files'].get(k,0) for k,v in files.items()}
        report['since']=old['at']
    with checks.open('a') as log:print(json.dumps(report),file=log)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if stage not in ('DONE','VERIFY','FINAL_AUDIT','B1_PENDING') and not Path('checks/report.json').exists():
        measured=s['timing']=='PASS' and Path('results/latency.json').is_file()
        stats=read('results/latency.json')['cases'] if measured else {}
        def ms(k):
            return f"{stats[k]['mean_ms']:.2f}" if measured else "待测"
        interim=f"""# R21 · LIBERO 动态计算预算与 Block-Skip

**进行中 · {stage} · {'B1 已复核' if measured else 'B1_PENDING'}**　最近巡检 {report['at']}。实时进度见 [STATUS.json](STATUS.json)。

| 策略 | 成功 | Long | 39 / 42 / 45 | 调用/请求 | 调用/局 | 同场 B1 ms | 净胜 R17 | 净胜 Shuffle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adaptive | 待核验 | — | — | — | — | {ms('Adaptive')} | — | — |
| Shuffle | 待核验 | — | — | — | — | {ms('Shuffle')} | — | — |
"""
        for k,v in read('checks/history.json').items():
            assert v['verified']==2000
            tiers='0 / 100% / 0' if v['cost']==42 else '—'
            interim+=f"| {k} | {v['success']}/2000 | {v['long']}/500 | {tiers} | {v['cost']} | {v['cost']*v['requests']/2000:.2f} | {ms(k)} | — | — |\n"
        interim+=f"""
[旧数据核验](checks/old.json)确认 2,560 根、7,680 组 A/B 均可复用，与正式初态无重合。
[预注册](plans/protocol.json)在第一批干预前写入，签名为 `{read('plans/protocol.json')['signature']}`。

- 本轮 P42 空干预已提交 {files['A']}/48，原提案 B 复核 {files['B']}/48，另有 {files['suffix']}/45 根生产后缀复核。
- 增量分叉 {files['main']}/15,360 条。Fast 有 {files['fast']} 条，Slow 有 {files['slow']} 条。
- 正式闭环已提交 Adaptive {files['Adaptive']}/2,000 局、Shuffle {files['Shuffle']}/2,000 局。冷启动工程波单列。
- 总控 PID {s['pid']}，有 {report['workers']} 个 GPU 工作进程。使用的 GPU 为 {s['gpus']}。当前阶段预计结束时间为 {s.get('eta') or '待实测'}。
- 详见 [巡检日志](logs/active_inspections.jsonl)、[进程记录](logs/jobs.jsonl)、[断点](collection/) 和 [复现入口](reproduce.sh)。

正式报告在两组闭环按预定口径独立重算后发布。当前不统计正式测试胜负。
"""
        t=Path('run')/f'interim-{os.getpid()}'
        t.write_text(interim);t.replace('RETURN.md')
    return report
if __name__=='__main__':
    with open('run/inspect.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);inspect()
