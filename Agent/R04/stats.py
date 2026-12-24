"""CPU-only statistics from verified, committed LIBERO episodes.

Layers mean per-request block applications, including shared slot 0 exactly once
per denoising step.  A batched invocation can serve multiple requests. total_ms is
the complete predict_many wall time seen by that request, including cold calls.
"""
from collections import Counter, defaultdict
import math
import statistics

# Same slots as loopskip.wam.model.ACTION_GEAR_SLOTS, indexed by logical K/V slot.
DEPTH = (4, 6, 9, 12, 18, 24, 30)
CORE = (0, 2, 3, 6, 12, 18, 24)


def mean(xs):
    return round(statistics.fmean(xs), 6)


def profile(trace):
    """Plan-weighted metrics. These intentionally differ from unweighted task means."""
    if not trace:                     # No timing or gear observability in official Ka4
        return {}
    n = len(trace)
    routes = Counter(tuple(r['action_gears']) for r in trace)
    gears = [Counter(r['action_gears'][j] for r in trace) for j in range(2)]
    times = sorted(r['total_ms'] for r in trace)
    video = sum(r['video_depth'] for r in trace)
    action = sum(r['total_action_blocks'] for r in trace)
    core = sum(count*CORE[g] for hist in gears for g,count in hist.items())
    same = sum(count for (a,b),count in routes.items() if a==b)
    result = dict(action_blocks=action,core_blocks=core,video_blocks=video,
        action_per_step=round(action/(2*n),6),action_per_plan=round(action/n,6),
        core_per_step=round(core/(2*n),6),video_per_plan=round(video/n,6),
        full30=sum(r['video_depth']==30 for r in trace), fast12=sum(r['video_depth']==12 for r in trace),
        total_ms=mean(times), p50_ms=round(statistics.median(times),6),
        p95_ms=times[math.ceil(.95*n)-1], p99_ms=times[math.ceil(.99*n)-1],
        same_gear=same, switched=n-same, route_count=len(routes))
    for j,hist in enumerate(gears,1):
        result[f'step{j}_depth'] = mean(r['action_depths'][j-1] for r in trace)
        for g in range(7):
            result[f'step{j}_G{g}'] = hist[g]
    assert sum(count*DEPTH[g] for hist in gears for g,count in hist.items()) == action
    for k in ('vae_ms','video_prefill_ms','router_ms','action_denoise_ms'):
        result[k] = mean(r[k] for r in trace)
    return result


def batches(trace):
    """Cross-check co-batched logs and infer grouped calls from batched.dispatch.

    When an interrupted attempt has peers outside the accepted episodes, their
    requests are excluded. In this case do not infer totals across whole batches.
    """
    groups = defaultdict(list)
    for r in trace:
        assert r['server_pid']>0 and r['batch_call']>0 and math.isfinite(r['end'])
        groups[r['gpu'],r['server_pid'],r['batch_call']].append(r)
    hist = Counter()
    partial = video = action = 0
    for items in groups.values():
        b = items[0]['inference_batch']
        assert 1<=len(items)<=b<=4
        assert len({(r['inference_batch'],r['total_ms']) for r in items})==1
        assert len({r['eid'] for r in items})==len(items)
        partial += len(items)<b
        hist[b] += 1
        for depth in {r['video_depth'] for r in items}:
            video += depth
            for j in range(2):
                selected = {r['action_gears'][j] for r in items if r['video_depth']==depth}
                action += 1 + sum(DEPTH[g]-1 for g in selected)
    out = dict(batches=len(groups),partial_batches=partial,
               batch_histogram=dict(sorted(hist.items())),mean_batch=round(len(trace)/len(groups),6))
    if not partial:
        assert sum(k*v for k,v in hist.items())==len(trace)
        out.update(grouped_action_calls=action,grouped_video_calls=video,
                   batch_ms=mean(x[0]['total_ms'] for x in groups.values()))
    return out


def route_table(name,trace):
    counts = Counter((r['video_depth'],*r['action_gears']) for r in trace)
    return [dict(config=name,video_depth=d,g1=a,g2=b,plans=n,
                 fraction=round(n/len(trace),9),action_per_plan=DEPTH[a]+DEPTH[b])
            for (d,a,b),n in sorted(counts.items())]


def pair(baseline,candidate,base,new,suites):
    """Never use the episode number alone to classify a flip."""
    assert base.keys()==new.keys() and len(base)==2000
    labels = {(1,1):'both_success',(1,0):'new_failure',(0,1):'rescue',(0,0):'both_fail'}
    rows = []
    for s,t,i in base:
        a,b = base[s,t,i],new[s,t,i]
        match = a['initial_state_sha256']==b['initial_state_sha256']
        label = labels[a['success'],b['success']] if match else 'unmatched'
        rows.append(dict(baseline=baseline,candidate=candidate,suite=s,task=t,
                    episode=i,hash_match=match,pair=label,**{
                        prefix+'_'+k:v for prefix,x in [('base',a),('new',b)] for k,v in x.items()}))
    summary = []
    for s in [*suites,'total']:
        group = [r for r in rows if s=='total' or r['suite']==s]
        counts = Counter(r['pair'] for r in group)
        a,b = (sum(r[k+'_success'] for r in group) for k in ('base','new'))
        unmatched = sum(r['new_success']-r['base_success'] for r in group if not r['hash_match'])
        assert b==a+counts['rescue']-counts['new_failure']+unmatched
        summary.append(dict(baseline=baseline,candidate=candidate,suite=s,n=len(group),
            base_success=a,new_success=b,delta_pp=round(100*(b-a)/len(group),2),
            **{k:counts[k] for k in [*labels.values(),'unmatched']},unmatched_delta=unmatched))
    return rows,summary
