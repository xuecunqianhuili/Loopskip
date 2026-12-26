"""Compute paired and per-task tables directly from complete wave records."""
import csv,io,math,os,sys,time,json,datetime as dt,collections as coll
import numpy as np
from pathlib import Path
from evalproto import checked,make,read,digest,canonical,region,target,PATHS,P
from history15 import identity
from labels_index import atomic as replace_bytes
def atomic(p,s):replace_bytes(p,s.encode())
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
NAMES=['P42' if not u else ''.join(map(str,u)) for u in PATHS]
BASE=['BS2-42','P42','F60']
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
def table(path,rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    atomic(path,stream.getvalue())
def exact(w,l):
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
def pair_summary(name,rows,scope):
    rows=[r for r in rows if scope=='all' or r['suite']=='libero_10']
    if not rows:return None
    task=coll.defaultdict(list)
    common=[]
    for z in rows:
        task[z['suite'],z['task_id']].append(int(z['success'])-int(z['ref_success']))
        if z['success'] and z['ref_success']:common.append(z)
    rng=np.random.default_rng(42);net=np.zeros(20000,dtype='int64');w=l=0
    for k,d in sorted(task.items()):
        a,b=d.count(1),d.count(-1)
        w+=a;l+=b
        counts=rng.multinomial(len(d),[a/len(d),b/len(d),(len(d)-a-b)/len(d)],size=len(net))
        net+=counts[:,0]-counts[:,1]
    n=len(rows);low,high=np.percentile(net*100/n,[2.5,97.5])
    return dict(baseline=name,scope=scope,n=n,W=w,L=l,net=w-l,pp=(w-l)*100/n,low95_pp=float(low),high95_pp=float(high),
        p_exact=exact(w,l),common_success=len(common),**{field:float(np.mean([z[field] for z in common])) if common else None for field in ['episode_s','ref_episode_s']})
def histories():
    records=read('checks/history.json');hist={}
    for name in BASE:
        data=records[name];hist[name]={}
        if not data['verified']:continue
        path=Path('review')/(name+'.json')
        assert digest(path)==data['rows_sha256']
        for r in read(path):
            k=(r['suite'],r['task_id'],r['episode'])
            assert k not in hist[name]
            hist[name][k]=r
    return hist
def scan(stage):
    smoke=stage=='smoke'
    root=region(stage);out=root/'results'
    hist=histories()
    records=[];plans=[];paired=[];batches=physical=0;peaks={};mask_count=coll.Counter()
    for w in range(1 if smoke else 500):
        x=checked(stage,w)
        g=str(x['execution']['physical']['gpu'])
        peaks[g]=max(peaks.get(g,0),x['reserved_GiB'])
        for r in x['rows']:
            route=[]
            k=tuple(r[t] for t in identity[:3])
            for j,a in enumerate(r['call_trace']):
                u=tuple(a['U'])
                nm=NAMES[PATHS.index(u)];route.append(nm);mask_count[nm]+=1
                assert a['last_depth']==(27 if u else 30) and sum(map(len,a['steps_slots']))==42
                if r['slot']==min(r['active_slots'][j]):
                    batches+=1;physical+=a['physical_calls']
                plans.append(dict(suite=k[0],task_id=k[1],init_state=k[2],wave=w,slot=r['slot'],replan=j,U=nm,
                       last_depth=a['last_depth'],step1=' '.join(map(str,a['steps_slots'][0])),step2=' '.join(map(str,a['steps_slots'][1])),
                       physical_calls_B4=a['physical_calls'],active=len(r['active_slots'][j]),request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j]))
            z={name:r[name] for name in identity+['success','terminal','action_sha256','requests','steps','planning_s','episode_s','wall_s']}
            z.update(gpu_physical=g,uuid_physical=r['physical']['uuid'],source=str(target(stage,w).relative_to(root)),
                switches=sum(a!=b for a,b in zip(route,route[1:])),full_last=route.count('P42'),route_sequence=' '.join(route))
            records.append(z)
            for name in BASE:
                old=hist[name].get(k)
                if old is None:continue
                assert all(old[f]==r[f] for f in identity),(k,name,'pair mismatch')
                paired.append(dict(baseline=name,**{key:r[key] for key in identity},success=r['success'],ref_success=old['success'],
                    episode_s=r['episode_s'],ref_episode_s=old['episode_s'],difference=int(r['success'])-int(old['success'])))
    n=len(records)
    assert n==(4 if smoke else 2000)==len({(z['suite'],z['task_id'],z['episode']) for z in records})
    assert sum(mask_count.values())==len(plans)
    a=read(root/'checks/waves_audit.json')
    assert a['status']=='PASS' and a['smoke']==smoke and not a['violations']
    assert a['success']==sum(z['success'] for z in records) and a['episodes']==n
    assert a['full_last']==mask_count['P42'] and a['requests']==len(plans) and a['batches']==batches and a['physical_calls']==physical
    assert all(a['mask_counts'].get(m,0)==mask_count[m] for m in NAMES)
    tasks=[];freq=[];summ=[]
    for suite in SUITES:
        for tid in range(10):
            group=[z for z in records if (z['suite'],z['task_id'])==(suite,tid)]
            if not group:
                assert smoke;continue
            if not smoke:assert sorted(z['episode'] for z in group)==list(range(50))
            cnt=coll.Counter(m for z in group for m in z['route_sequence'].split())
            total=sum(cnt.values())
            for name in NAMES:
                freq.append(dict(suite=suite,task_id=tid,U=name,requests=cnt[name],fraction=cnt[name]/total))
            length=[r['episode_s'] for r in group]
            succ=sum(z['success'] for z in group);sw=sum(z['switches'] for z in group)
            item=dict(suite=suite,task_id=tid,n=len(group),success=succ,failures=len(group)-succ,timeouts=sum(z['terminal']=='timeout' for z in group),
                mean_s=float(np.mean(length)),p95_s=float(np.percentile(length,95)),planning_s=sum(z['planning_s'] for z in group),
                requests=total,control_steps=sum(z['steps'] for z in group),full_last=cnt['P42'],split_last=total-cnt['P42'],
                switches=sw,adjacent=total-len(group),switch_rate=sw/max(1,total-len(group)),distinct_masks=len(cnt),top_mask=cnt.most_common(1)[0][0])
            for name in BASE:
                ref=[v for v in paired if v['suite']==suite and v['task_id']==tid and v['baseline']==name]
                both=[v for v in ref if v['success'] and v['ref_success']]
                item.update({name+'_n':len(ref),name+'_success':sum(r['ref_success'] for r in ref),name+'_both':len(both),
                    name+'_R15_common_s':float(np.mean([z['episode_s'] for z in both])) if both else None,
                    name+'_common_s':float(np.mean([z['ref_episode_s'] for z in both])) if both else None})
            tasks.append(item)
    for name in BASE:
        group=[r for r in paired if r['baseline']==name]
        for scope in ['all','Long']:
            stat=pair_summary(name,group,scope)
            if stat:summ.append(stat)
    for f,rows in [('episodes',records),('requests',plans),('routes',freq),('per_task_time',tasks),('paired',summ),('pairs_by_episode',paired)]:
        if rows:table(out/(f+'.csv'),rows)
    if not summ:atomic(out/'paired.csv','baseline,scope,n,W,L,net,pp,low95_pp,high95_pp,p_exact,common_success,episode_s,ref_episode_s\n')
    offline=read(out/'offline.json')
    assert offline['package_sha256']==digest(root/'weights/router.pt')
    stats=dict(episodes=n,success=sum(z['success'] for z in records),suite_success={s:sum(z['success'] for z in records if z['suite']==s) for s in SUITES},
        requests=len(plans),masks={m:mask_count[m] for m in NAMES},batches=batches,physical_calls=physical,full_last=mask_count['P42'],
        split_last=len(plans)-mask_count['P42'],padding=4*batches-len(plans),peak_reserved_gib=peaks,switches=sum(z['switches'] for z in records),
        steps=sum(z['steps'] for z in records),planning_s=sum(z['planning_s'] for z in records),mean_s=float(np.mean([z['episode_s'] for z in records])),
        p95_s=float(np.percentile([z['episode_s'] for z in records],95)),pairs=summ,
        varying_tasks=sum(t['distinct_masks']>1 for t in tasks),smoke=smoke,signature=make(stage))
    return stats,offline,tasks
def resources():
    sessions=[read(p) for p in Path('logs/R15/formal').glob('*/session.json')]
    wall=max(q['last'] for q in sessions)-min(q['start'] for q in sessions)
    net=sum(q['net_s'] for q in sessions)
    wait=sum(q['wait_s'] for q in sessions)
    hours=coll.Counter()
    t0=dt.datetime.fromisoformat(read('plans/run.json')['spec']['valid_launch']).timestamp()
    for line in Path('logs/jobs.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['unix']>=t0 and r.get('gpu') is not None and 'elapsed' in r:
            job=r['job'].split('_')[0]
            hours[job]+=r['elapsed']/3600
    return dict(eval_wall_s=wall,active_s=net,waiting_s=wait,interruption_s=max(0,wall-net-wait),episodes_per_h=7200000/wall,
        gpu_h_by_stage=dict(hours),total_gpu_h=sum(hours.values()),run_elapsed_s=time.time()-t0)
def render(stats,off,tasks,root,smoke):
    out=root/'results'
    tr=read(root/'run/train.json');lat=read(out/'latency.json') if (out/'latency.json').exists() else None
    assert tr['status']=='TRAINED' and tr['best_epoch']==off['best_epoch']
    if smoke:
        lines=['# R15 隔离管线检查','',f"仅用于验通格式，{stats['episodes']} 局隔离回放，{stats['requests']} 个请求。以下数据不参与选权或正式计分。"]
    else:
        assert stats['episodes']==2000 and lat and lat['status']=='PASS'
        lines=['# R15 · 两步互补式 Block Router','',
            f"**已完成** · 北京时间 {now()} · 正式训练 {tr['step']} 步，最佳第 {off['best_epoch']} 轮 · 已验收 2,000/2,000 局 · 无剩余工作。",
            '',f"R15 成功 **{stats['success']}/2,000**，其中 Long {stats['suite_success']['libero_10']}/500。阶段目标 1,950 局{'已达到' if stats['success']>=1950 else '未达到'}，最终目标 1,970 局{'已达到' if stats['success']>=1970 else '未达到'}。"]
        main=next((x for x in stats['pairs'] if x['baseline']=='BS2-42' and x['scope']=='all' and x['n']==2000),None)
        if main:lines+=['',f"相比 BS2-42 净差 {main['net']:+d} 局，双侧精确 McNemar p={main['p_exact']:.5g}。"+('差异未达到 0.05 显著性水平。' if main['p_exact']>=.05 else '')]
        lines+=['','## 逐局配对','',
            '|方案|全部|Spatial|Object|Goal|Long|','|---|---:|---:|---:|---:|---:|',
            '|R15|'+str(stats['success'])+'|'+'|'.join(str(stats['suite_success'][s]) for s in SUITES)+'|']
        hist=histories()
        for name in BASE:
            sub=list(hist[name].values())
            if len(sub)!=2000:lines.append(f'|{name}|已核 {len(sub)} 局，记录有缺口|—|—|—|—|');continue
            lines.append('|'+name+'|'+str(sum(v['success'] for v in sub))+'|'+'|'.join(str(sum(v['success'] for v in sub if v['suite']==s)) for s in SUITES)+'|')
        lines+=['','每套件 500 局。W 为仅 R15 成功，L 为仅参照成功。按任务在配对初态内有放回重抽 20,000 次，区间以百分点计。共同成功耗时按 R15 与参照顺序列出。','','|参照|范围|配对数|W/L|净差|差值及 95% 区间|精确 p|共同成功局数|共同成功整局均值 s|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for a in stats['pairs']:
            secs=f"{a['episode_s']:.2f} / {a['ref_episode_s']:.2f}" if a['common_success'] else '—'
            lines.append(f"|{a['baseline']}|{a['scope']}|{a['n']}|{a['W']}/{a['L']}|{a['net']:+d}|{a['pp']:+.2f} [{a['low95_pp']:.2f}, {a['high95_pp']:.2f}]|{a['p_exact']:.5g}|{a['common_success']}|{secs}|")
    n=stats['requests'];b=stats['batches'];phys=stats['physical_calls']
    lines+=['','## 末步保护及 B4 代价','',
        f"{n:,} 次请求中，末步完整 30 层 {stats['full_last']:,} 次（{stats['full_last']/n:.2%}），27 层 {stats['split_last']:,} 次（{stats['split_last']/n:.2%}），违规 0 次。{stats['varying_tasks']} 个任务选用过多条路径。同局相邻重规划切换 {stats['switches']:,}/{n-stats['episodes']:,} 次。",
        '',f"每请求逻辑调用固定 42 层。{b:,} 个 B4 批次实际调用 {phys:,} 层，平均 {phys/b:.3f} 层，每批上限 48 层。相对固定批次多 {phys-42*b:,} 层（{phys/(42*b)-1:.2%}）。空槽占 {stats['padding']/(4*b):.2%}。",
        '',f"整局均值 {stats['mean_s']:.2f} s，p95 {stats['p95_s']:.2f} s。累计规划 {stats['planning_s']:.2f} 槽秒，控制步 {stats['steps']:,}。整局从稳定后到本槽终止，保留超时。共享负载和评测时段影响整局时长。"]
    if not smoke:
        r=stats['resources']
        lines+=['',f"正式闭环墙钟 {r['eval_wall_s']/3600:.3f} h，吞吐 {r['episodes_per_h']:.1f} 局/h，等卡 {r['waiting_s']:.1f} s，进程间隔 {r['interruption_s']:.1f} s。闭环占用 {r['gpu_h_by_stage'].get('formal',0):.3f} 卡时。本次启动至汇总 {r['run_elapsed_s']/3600:.3f} h，共 {r['total_gpu_h']:.3f} 卡时（按 GPU 进程墙钟累计，含门禁与计时）。"]
    lines+=['','## 同卡 B1 端到端延迟','']
    if lat:
        lines+=[f"GPU {lat['gpu']}，每条路径预热 {lat['protocol']['warmup']} 次，交错正式测量 {lat['protocol']['rounds']} 次。各路径均为两步。节省取同一输入下参照耗时减 R15，负值表示变慢。包含池化、标准化、MLP、分派和同步。插桩回放见 [模块计时](results/module_latency.csv)，主机与 GPU 时段有重叠。",'','|路径|均值 ms|p50 ms|p95 ms|成对平均节省 ms|节省比|','|---|---:|---:|---:|---:|---:|']
        for name in ['R15',*BASE]:
            t=lat['cases'][name];save=lat['savings'].get(name)
            delta=f"{save['mean_ms']:+.2f}|{save['percent']:+.2f}%" if save else '—|—'
            lines.append(f"|{name}|{t['mean_ms']:.2f}|{t['p50_ms']:.2f}|{t['p95_ms']:.2f}|{delta}|")
    lines+=['','## 离线选权','',f"仅使用 train 的逐维统计，按 dev 实际选路后的平均 E 最低选权，共 {off['epochs']} 轮。采样概率校正的 train 最佳固定三块为 {NAMES[off['fixed']['best_triple']]}。Router 在 dev 上{'优于' if off['beats_best_fixed'] else '未优于'}最佳固定方案。逐窗最优仅作离线参照。",'','|方法|E|E6|Eg|末步完整|任务内多路径数|','|---|---:|---:|---:|---:|---:|']
    cases=dict(off['methods'])
    if not smoke:cases['二选一']=read(out/'binary.json')['selected']
    for name,v in cases.items():
        lines.append(f"|{name}|{v['E']:.7f}|{v['E6']:.7f}|{v['Eg']:.7f}|{v['full_last_fraction']:.2%}|{v['varying_tasks']}|")
    d=off['diagnostics']
    lines+=['',f"主头在开发集使用 {len(d['selected_masks'])} 条路径。全部选 P42 为 {d['all_P42']}，单一掩码为 {d['single_mask']}，g 标准差 {d['g_std']:.7g}。全量分布见 [离线记录](results/offline.json)。"]
    if not smoke:
        lines+=['','## 40 个任务','', '完整频率和共同成功耗时见 [逐任务表](results/per_task_time.csv) 与 [分布](results/routes.csv)。失败包含超时。','','|套件|任务|成功|失败|超时|均值 s|p95 s|规划 s|请求|控制步|切换|主要路径|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for t in tasks:
            lines.append(f"|{t['suite']}|{t['task_id']}|{t['success']}|{t['failures']}|{t['timeouts']}|{t['mean_s']:.2f}|{t['p95_s']:.2f}|{t['planning_s']:.1f}|{t['requests']}|{t['control_steps']}|{t['switches']}|{t['top_mask']}|")
        lines+=['','[逐局索引](results/episodes.csv) · [每次规划原槽](results/requests.csv) · [配对表](results/paired.csv) · [逐局配对](results/pairs_by_episode.csv) · [部署签名](plans/deployment.json) · [冷启动](checks/repeat.json) · [独立复核](checks/acceptance.json)','',
            'F5 第 10,850 步合并 EMA 全冻结，共享 CPU 训练的单路由头。运行环境使用 easywam 自带 cuDNN 9.19。早期系统 cuDNN 9.10 的分片与小样本已隔离，未参与任何正式结果。二选一仅作离线对照，历史闭环均只读复用。']
    atomic(out/'final.md','\n'.join(lines)+'\n')
def main(smoke):
    stage='smoke' if smoke else 'formal'
    root=region(stage)
    stats,off,tasks=scan(stage)
    if not smoke:stats['resources']=resources()
    render(stats,off,tasks,root,smoke)
    atomic(root/'results/summary.json',json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('report parsed',stage,stats['episodes'],stats['requests'])
if __name__=='__main__':main('--smoke' in sys.argv)
