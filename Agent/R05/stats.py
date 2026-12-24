"""CPU-only summaries of audited R04/R05 episodes. Each trace row is one planning request."""
from collections import Counter, defaultdict
import math
import statistics

DEPTH = (4,6,9,12,18,24,30)
CORE = (0,2,3,6,12,18,24)


def mean(xs):
    return round(statistics.fmean(xs),6)


def motion(fields,E):
    """Norm of successive raw XYZ commands in the native SQL, split by replanning step."""
    groups = {'boundary': [], 'inner': []}
    flips=0
    for j,(a,b) in enumerate(zip(fields,fields[1:]),1):
        phase = 'inner' if j%E else 'boundary'
        x,y = a['action'],b['action']
        groups[phase].append(math.dist(x[:3],y[:3]))
        flips+=x[-1]!=y[-1]
    return dict(gripper_flips=flips,**{k+'_n':len(z) for k,z in groups.items()},
                **{k+'_xyz_sum':math.fsum(z) for k,z in groups.items()})


def controls(group,trace):
    count = sum(r['steps'] for r in group)
    n = len(trace)
    out = dict(physical_steps=count,replans=n,plans_per_episode=round(n/len(group),6),
        action_per_control=round(sum(r['total_action_blocks'] for r in trace)/count,8),
        video_per_control=round(sum(r['video_depth'] for r in trace)/count,8),
        core_per_control=round(sum(CORE[g] for r in trace for g in r['action_gears'])/count,8))
    for k in ('boundary','inner'):
        size = sum(r[k+'_n'] for r in group)
        total = math.fsum(r[k+'_xyz_sum'] for r in group)
        out[k+'_n'] = size
        out[k+'_xyz_mean'] = round(total/size,8) if size else None
    assert out['boundary_n']==n-len(group)
    assert out['inner_n']==count-n
    return out


def profile(trace):
    """Per-plan and per-denoising-step metrics, with all N steps represented."""
    n = len(trace)
    routes = Counter(tuple(r['action_gears']) for r in trace)
    N = len(trace[0]['action_gears'])
    assert all(len(seq)==N for seq in routes)
    gears = [Counter(r['action_gears'][j] for r in trace) for j in range(N)]
    times = sorted(r['total_ms'] for r in trace)
    video = sum(r['video_depth'] for r in trace)
    action = sum(r['total_action_blocks'] for r in trace)
    core = sum(count*CORE[g] for hist in gears for g,count in hist.items())
    same = sum(count for seq,count in routes.items() if len(set(seq))==1)
    down = sum(cnt*sum(g>h for g,h in zip(seq,seq[1:])) for seq,cnt in routes.items())
    up = sum(cnt*sum(g<h for g,h in zip(seq,seq[1:])) for seq,cnt in routes.items())
    # Coverage on the original path only. Any changed step could alter later inputs.
    mono = sum(cnt*sum(g<max(seq[:j]) for j,g in enumerate(seq) if j) for seq,cnt in routes.items())
    mono_plans = sum(cnt for seq,cnt in routes.items() if list(seq)!=sorted(seq))
    result = dict(denoise_updates=N*n,action_blocks=action,core_blocks=core,video_blocks=video,
        action_per_step=round(action/(N*n),6),action_per_plan=round(action/n,6),
        core_per_step=round(core/(N*n),6),video_per_plan=round(video/n,6),
        full30=sum(r['video_depth']==30 for r in trace),fast12=sum(r['video_depth']==12 for r in trace),
        fast12_fraction=round(sum(r['video_depth']==12 for r in trace)/n,8),
        total_ms=mean(times),p50_ms=round(statistics.median(times),6),
        p95_ms=times[math.ceil(.95*n)-1],p99_ms=times[math.ceil(.99*n)-1],
        same_gear=same,switched=n-same,route_count=len(routes),upshifts=up,downshifts=down,
        monotone_affected_plans=mono_plans,monotone_affected_steps=mono,
        skipped_core_steps=sum(c for h in gears for g,c in h.items() if CORE[g]<24),
        gear_counts=[sum(h[g] for h in gears) for g in range(7)])
    for j,hist in enumerate(gears,1):
        result[f'step{j}_depth'] = mean(r['action_depths'][j-1] for r in trace)
        for g in range(7):
            result[f'step{j}_G{g}'] = hist[g]
    assert sum(count*DEPTH[g] for hist in gears for g,count in hist.items())==action
    for k in ('vae_ms','video_prefill_ms','router_ms','action_denoise_ms'):
        result[k] = mean(r[k] for r in trace)
    return result


# Logical slots in loopskip/wam/model.py, independently specified for the ledger check.
SLOTS = ((0,2,27,29), (0,2,23,26,27,29), (0,1,2,22,24,26,27,28,29),
         (0,1,2,*range(21,30)), (0,1,2,*range(15,30)), (0,1,2,*range(9,30)),tuple(range(30)))
assert tuple(map(len,SLOTS))==DEPTH


def physical(slot):
    return slot if slot<3 else slot-18 if slot>=27 else 3+(slot-3)%6


def slot_signature(calls,b,N):
    """Parse real _run_slot invocations into N updates per vision group.

    The order of peers is not in the episode traces. Compare complete
    per-update multisets of (gear, subgroup size), retaining slot order.
    """
    chunks=[]
    update=[]
    gear=[]
    prelude=None
    total=0
    for index,slot,count in calls:
        assert 0<=slot<30 and index==physical(slot) and 1<=count<=b
        if slot==0:
            assert not gear
            if prelude is not None:
                assert sum(x[1] for x in update)==prelude
                chunks.append(tuple(sorted(update)))
            prelude=count
            update=[]
        else:
            assert prelude is not None and count<=prelude
            if not gear:
                width=count
            assert width==count
            gear.append(slot)
            if slot==29:
                g=SLOTS.index((0,*gear))
                update.append((g,count))
                gear=[]
        total+=count
    assert prelude and not gear and sum(x[1] for x in update)==prelude
    chunks.append(tuple(sorted(update)))
    assert len(chunks) in (N,2*N)
    groups=sorted(tuple(chunks[j:j+N]) for j in range(0,len(chunks),N))
    assert all(sum(width for group in groups for g,width in group[j])==b for j in range(N))
    return groups,total


def expected_signature(items,N):
    result=[]
    for depth in {r['video_depth'] for r in items}:
        group=[r for r in items if r['video_depth']==depth]
        result.append(tuple(tuple(sorted(Counter(r['action_gears'][j] for r in group).items()))
                            for j in range(N)))
    return sorted(result)


def verify_slots(trace,root,name,details):
    """Verify sample and grouped block totals against the actual online slot logs."""
    groups=defaultdict(dict)
    for row in trace:
        groups[row['server_pid']].setdefault(row['batch_call'],[]).append(row)
    N=len(trace[0]['action_gears'])
    call_count=sample_count=skipped_batches=matched=0
    for pid,batches in groups.items():
        path=root/f'raw/slots_{name}_{pid}.jsonl'
        import json
        with path.open() as f:
            for line in f:
                call,b,calls=json.loads(line)
                if call not in batches:
                    skipped_batches+=1
                    continue
                peers=batches.pop(call)
                assert peers[0]['inference_batch']==b
                actual,total=slot_signature(calls,b,N)
                if len(peers)<b:
                    # A co-batched peer from an interrupted episode may be excluded.
                    # Only verify coverage of committed requests, never count uncommitted peers.
                    ledger=Counter()
                    for k,slot,n in calls:
                        ledger[slot]+=n
                    used=Counter(s for r in peers for g in r['action_gears'] for s in SLOTS[g])
                    assert used<=ledger
                    continue
                assert actual==expected_signature(peers,N),(pid,call)
                assert total==sum(r['total_action_blocks'] for r in peers)
                call_count+=len(calls)
                sample_count+=total
                matched+=1
        assert not batches, ('missing slot logs',pid,list(batches)[:5])
    assert matched+details['partial_batches']==details['batches']
    if not details['partial_batches']:
        assert sample_count==sum(r['total_action_blocks'] for r in trace)
        assert call_count==details['grouped_action_calls']
    return dict(slot_batches=matched,slot_calls=call_count,slot_samples=sample_count,
                unselected_slot_batches=skipped_batches)


def batches(trace):
    """One shared slot-0 per video group and update. One tail per unique selected gear."""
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
            for j in range(len(items[0]['action_gears'])):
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
    return [dict(config=name,video_depth=d,N=len(seq),route='/'.join(map(str,seq)),plans=n,
                 fraction=round(n/len(trace),9),action_per_plan=sum(DEPTH[g] for g in seq),
                 **{f'g{i}':g for i,g in enumerate(seq,1)})
            for (d,*seq),n in sorted(counts.items())]


def pair(baseline,candidate,base,new,suites):
    """Condition all paired comparisons on an exact post-settle state hash match."""
    assert base.keys()==new.keys() and len(base)==2000
    labels = {(1,1):'both_success',(1,0):'new_failure',(0,1):'rescue',(0,0):'both_fail'}
    rows = []
    for s,t,i in base:
        a,b = base[s,t,i],new[s,t,i]
        x,y = a['initial_state_sha256'],b['initial_state_sha256']
        status = 'missing' if not x or not y else 'mismatch' if x!=y else 'matched'
        match = status=='matched'
        label = labels[a['success'],b['success']] if match else 'unmatched'
        rows.append(dict(baseline=baseline,candidate=candidate,suite=s,task=t,
                    episode=i,hash_match=match,hash_status=status,pair=label,**{
                        prefix+'_'+k:v for prefix,x in [('base',a),('new',b)] for k,v in x.items()
                        if not k.startswith(('boundary_','inner_'))}))
    summary = []
    for s in [*suites,'total']:
        group = [r for r in rows if s=='total' or r['suite']==s]
        counts = Counter(r['pair'] for r in group)
        a,b = (sum(r[k+'_success'] for r in group) for k in ('base','new'))
        unmatched = sum(r['new_success']-r['base_success'] for r in group if not r['hash_match'])
        assert b==a+counts['rescue']-counts['new_failure']+unmatched
        tasknet = Counter()
        for r in group:tasknet[r['suite'],r['task']]+=r['new_success']-r['base_success']
        (ms,mt),best=tasknet.most_common(1)[0]
        net=b-a
        summary.append(dict(baseline=baseline,candidate=candidate,suite=s,n=len(group),
            base_success=a,new_success=b,delta_pp=round(100*net/len(group),2),
            **{k:counts[k] for k in [*labels.values(),'unmatched']},unmatched_delta=unmatched,
            hash_missing=sum(r['hash_status']=='missing' for r in group),
            hash_mismatch=sum(r['hash_status']=='mismatch' for r in group),net=net,
            top_task=f'{ms}/{mt}',top_task_delta=best,without_top=net-best,
            evidence='unmatched' if counts['unmatched'] else 'negative' if net<0 else
                     'flat' if net==0 else 'weak' if net<=2 or net-best<=0 else 'follow'))
    return rows,summary
