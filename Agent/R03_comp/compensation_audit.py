"""仅在全量结束、40 份任务 JSON 导出后运行 python compensation_audit.py。

compensation.json 的同挡、换挡、升挡、降挡与 49 种具体路径均按实际规划计数，
包含只执行部分前缀的末次规划。动作层数含首尾，共享槽 0 每步计一次，核心另列。
按规划等权求均值，因此可能与框架对任务均值再次平均的 summary.json 不同。

修正幅度在实际启用的规划内统计。每样本取第二步读出前 10×512 个元素的
RMS(h)、RMS(h′−h)、两者比值 RMS(h′−h)/RMS(h)，再按规划等权平均。
median_example 取距各组相对修正中位数最近的规划，只用于说明在线行为。

开销按 GPU、服务 PID、批调用序号、视觉深度、第二步挡位识别一次共享计算。
同组不同第一步挡位一起送入补偿模块。cuda_ms_total 按组去重汇总 CUDA 事件，
计两挡索引、模块前向及执行段更新，排除诊断统计。计时不能直接当作墙钟增量。
compensation_plans.csv 的 cuda_ms 是所在组整次调用的耗时，share_ms 才是按组内
样本数均摊到该规划的时间，旁路为零。若有异常提交导致同组仅部分规划有效，
assigned_ms 仅分配有效成员份额，incomplete_groups 单列。各组分位数线性插值。
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# FullEval's seven physical schedules, including prelude and coda.
DEPTH = (4, 6, 9, 12, 18, 24, 30)
CORE = (0, 2, 3, 6, 12, 18, 24)


def stats(values):
    x = sorted(values)
    if not x:
        return None
    def quantile(p):
        z = (len(x)-1)*p
        k = int(z)
        return x[k]+(z-k)*(x[math.ceil(z)]-x[k])
    return dict(n=len(x), mean=math.fsum(x)/len(x), p50=quantile(.5), p95=quantile(.95),
                p99=quantile(.99), maximum=x[-1])


def read_rows(root, name):
    files = sorted((root/'results'/name).glob('*/task*.json'))
    assert len(files)==40, 'Incomplete task exports'
    rows = []
    seen = set()
    for path in files:
        d = json.loads(path.read_text())
        s,t = d['suite'],d['task_id']
        assert s in SUITES and t in range(10) and d['seed']==42
        assert d['action_horizon']==32 and d['executed_actions']==10
        assert len(d['episodes'])==50
        assert d['run_config']['steps']==2 and not d['run_config']['rolling_noise']
        hist = Counter()
        for ep in d['episodes']:
            i = ep['episode']
            key = s,t,i
            assert key not in seen and i in range(50)
            seen.add(key)
            assert 0 < ep['steps'] <= (700 if s=='libero_10' else 400)
            assert [q['physical_step'] for q in ep['trace']]==list(range(0,ep['steps'],10))
            for q in ep['trace']:
                g1,g2 = q['action_gears']
                assert g1 in range(7) and g2 in range(7)
                hist.update([g1,g2])
                assert q['action_depths']==[DEPTH[g1],DEPTH[g2]]
                assert q['total_action_blocks']==DEPTH[g1]+DEPTH[g2]
                assert q['video_gate_used'] and q['video_mode'] in ('full30','fast12')
                fast = q['video_mode']=='fast12'
                assert q['video_depth']==(12 if fast else 30)
                assert not fast or max(g1,g2)<=3
                assert 1<=q['inference_batch']<=4
                row = dict(suite=s,task=t,episode=i,step=q['physical_step'],gpu=q['gpu'],
                           pid=q['server_pid'],batch_call=q['batch_call'],batch_size=q['inference_batch'],
                           total_ms=q['total_ms'],video=q['video_depth'],g1=g1,g2=g2)
                if name=='comp':
                    c = q['correction']
                    assert c['active'] is (not fast and g2<6), (key,q)
                    assert all(math.isfinite(c[k]) and c[k]>=0
                               for k in ['hidden_rms','residual_rms','relative_rms','cuda_ms'])
                    if c['active']:
                        assert 1<=c['group_size']<=row['batch_size'] and c['hidden_rms']>0
                        assert math.isclose(c['residual_rms']/c['hidden_rms'],c['relative_rms'],
                                            abs_tol=1e-6,rel_tol=1e-4), (key,c)
                    else:
                        assert all(c[k]==0 for k in ['hidden_rms','residual_rms','relative_rms','cuda_ms','group_size'])
                    row.update({k:c[k] for k in ('active','hidden_rms','residual_rms','relative_rms','cuda_ms','group_size')})
                    row['share_ms'] = c['cuda_ms']/c['group_size'] if c['active'] else 0.
                rows.append(row)
        assert [hist[j] for j in range(7)]==d['gear_histogram']
    assert len(seen)==2000
    return rows


def summarize(rows, n, comp):
    m = len(rows)
    result = dict(plans=m,fraction=m/n,episodes=len({(r['suite'],r['task'],r['episode']) for r in rows}))
    if not rows:
        return result
    for key,depths in (('action',DEPTH), ('core',CORE)):
        counts=[sum(depths[r[g]] for r in rows) for g in ('g1','g2')]
        result[key] = dict(calls=counts,step1=counts[0]/m,step2=counts[1]/m,
                           per_step=sum(counts)/(2*m),per_plan=sum(counts)/m)
    result['vision_per_plan'] = sum(r['video'] for r in rows)/m
    result['fast12'] = sum(r['video']==12 for r in rows)
    result['g2_full'] = sum(r['g2']==6 for r in rows)
    result['eligible'] = m-result['fast12']-result['g2_full']
    result['skips_core_slots'] = sum(r['g1']<6 or r['g2']<6 for r in rows)
    if not comp:
        return result
    active = [r for r in rows if r['active']]
    assert len(active)==result['eligible']
    result.update(active=len(active),trigger_rate=len(active)/m,
                  nonzero=sum(r['residual_rms']>0 for r in active),
                  episodes_with_correction=len({(r['suite'],r['task'],r['episode']) for r in active}),
                  amortized_ms_per_plan=math.fsum(r['share_ms'] for r in rows)/m)
    if active:
        for k in ('hidden_rms','residual_rms','relative_rms','share_ms'):
            result[k]=stats(r[k] for r in active)
        target=result['relative_rms']['p50']
        result['median_example']=min(active,key=lambda r:abs(r['relative_rms']-target))
    return result


def aggregate(rows, comp):
    n=len(rows)
    batches=defaultdict(list)
    groups=defaultdict(list)
    by=defaultdict(list)
    for r in rows:
        b = r['gpu'], r['pid'], r['batch_call']
        batches[b].append(r)
        i,j = r['g1'],r['g2']
        if comp and r['active']:
            groups[b+(r['video'],j)].append(r)
        by['all'].append(r)
        by[r['suite']].append(r)
        by['same' if i==j else 'switch'].append(r)
        if i!=j:
            by['up' if i<j else 'down'].append(r)
        by[f'{i}/{j}'].append(r)
    for key,batch in batches.items():
        assert len({r['batch_size'] for r in batch})==len({r['total_ms'] for r in batch})==1,key
        assert len({(r['suite'],r['task'],r['episode']) for r in batch})==len(batch)
        assert len(batch)<=batch[0]['batch_size']
    out={k:summarize(by[k],n,comp) for k in ['all','same','switch','up','down',*SUITES]}
    out['pairs']={f'{i}/{j}':summarize(by[f'{i}/{j}'],n,comp) for i in range(7) for j in range(7)}
    out['observed_pairs']=sum(v['plans']>0 for v in out['pairs'].values())
    out['gear_counts']=[[sum(r[f'g{i}']==g for r in rows) for g in range(7)] for i in (1,2)]
    out['batches']=len(batches)
    out['mean_batch']=n/len(batches)
    out['batch_wall_ms']=stats(b[0]['total_ms'] for b in batches.values())
    out['incomplete_batches']=sum(len(b)<b[0]['batch_size'] for b in batches.values())
    if not comp:
        return out
    for key,group in groups.items():
        assert len({(r['group_size'],r['cuda_ms']) for r in group})==1,key
        assert len(group)<=group[0]['group_size'],key
        batch=batches[key[:3]]
        if len(batch)==batch[0]['batch_size']:
            assert len(group)==group[0]['group_size'],key
    timed=[g[0]['cuda_ms'] for g in groups.values()]
    assigned=math.fsum(r['share_ms'] for r in rows)
    incomplete=sum(len(g)<g[0]['group_size'] for g in groups.values())
    if not incomplete:
        assert math.isclose(assigned,math.fsum(timed),rel_tol=1e-9)
    out['cost']=dict(invocations=len(groups),cuda_ms_per_group=stats(timed),cuda_ms_total=math.fsum(timed),
                     incomplete_groups=incomplete,assigned_ms=assigned,
                     group_size_counts=Counter(g[0]['group_size'] for g in groups.values()),
                     assigned_ms_per_active=assigned/out['all']['active'] if groups else None,
                     assigned_ms_per_plan=assigned/n,
                     assigned_ms_per_server_batch=assigned/len(batches))
    return out


def main():
    assert __debug__, 'Run without -O'
    reports={}
    for root,name in [(ROOT.parent/'FullEval','j32'),(ROOT,'comp')]:
        rows=read_rows(root,name)
        reports[name]=aggregate(rows,name=='comp')
    (ROOT/'compensation.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
    with (ROOT/'compensation_plans.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k:{g:v[g] for g in ('all','same','switch','up','down','observed_pairs','batches',
                     'mean_batch','incomplete_batches','cost') if g in v} for k,v in reports.items()},indent=2))


if __name__=='__main__':
    main()
