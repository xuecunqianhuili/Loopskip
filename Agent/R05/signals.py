"""Read-only diagnostics for a completed group. No model, simulator or GPU use.

Usage: python signals.py E3   # original R04
       python signals.py A    # only after audit.py A
"""
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import closing
import argparse
import hashlib
import json
import math
import re
import sqlite3
import statistics
import struct

R = Path(__file__).resolve().parent
REF = R.parent / 'R04'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
LIMITS = dict(zip(SUITES, [400, 400, 400, 700]))
DEPTH = (4, 6, 9, 12, 18, 24, 30)
HIST = ('P1', 'E1', 'E2', 'E3')
F32 = struct.Struct('<7f')


def require(flag, why):
    if not flag:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verified(name):
    require(re.fullmatch(r'[A-Za-z0-9_-]+', name), 'invalid group')
    root = REF if name in HIST else R
    plan = root / 'plans' / (name + '.json')
    out = root / 'results' / name
    summary = out / 'summary.json'
    require(summary.is_file(), f'No closed-group summary for {name}. Run the complete audit first.')
    require(digest(plan) == dict(x.split() for x in (root/'raw/plan.sha256').read_text().splitlines() if x.strip())[name],
            'plan not frozen')
    p, info = read(plan), read(summary)
    require(p['name'] == name and p['H'] == info['action_horizon'] == 32 and p['E'] == info['executed_actions']
            and p['N'] == info['steps'] and p['seed'] == 42, 'configuration mismatch')
    require(info['overall']['trials'] == 2000 and len(p['tasks']) == 40 and
            {(job['suite'], job['task']) for job in p['tasks']} == {(s,t) for s in SUITES for t in range(10)},
            'incomplete group')
    return root, out, p, info, digest(plan)


def rows(root, out, p):
    for job in p['tasks']:
        s, t, uid = job['suite'], job['task'], job['eval_id']
        task = read(out/s/f'task{t:02d}.json')
        require(task['evaluator']['eval_id'] == uid and task['trials'] == 50 and
                len(task['episodes']) == 50 and task['executed_actions'] == p['E'], 'task / protocol')
        dbfile = root/'recordings'/p['name']/s/f'task{t:02d}'/f'recording-{uid}.sqlite'
        require(dbfile.is_file(), 'missing SQLite')
        wal = Path(str(dbfile)+'-wal')
        require(not Path(str(dbfile)+'-journal').exists() and
                (not wal.exists() or Path(str(dbfile)+'-shm').is_file()), 'pending recovery')
        uri = dbfile.as_uri() + '?mode=ro' + ('' if wal.exists() else '&immutable=1')
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only = ON')
            require(db.execute('select complete from eval_shards').fetchone()[0] == 1, 'incomplete shard')
            results = db.execute("SELECT * FROM episode_results WHERE status IN ('success','fail') ORDER BY episode_id").fetchall()
            require([z['episode_id'] for z in results] == list(range(50)), 'incomplete or duplicate episodes')
            for i, (sql, ep) in enumerate(zip(results, task['episodes'])):
                m = json.loads(sql['metrics'])
                n = sql['steps']
                require(ep['episode'] == i and n == ep['steps'] and 0 < n <= LIMITS[s], 'invalid length')
                require(ep['success'] == m['success'] == (sql['status']=='success') and
                        (ep['success'] or n == LIMITS[s]), 'invalid outcome')
                require(ep['initial_state_sha256'] == m['initial_state_sha256'], 'state mismatch')
                actions = []
                buf = hashlib.sha256()
                for j, body in db.execute('SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id',
                                           (sql['sid'],sql['eid'])):
                    fields = json.loads(body)
                    a = fields['action']
                    require(len(actions) == j < n and len(a) == 7 and a[-1] in (-1.,0.,1.) and
                            all(map(math.isfinite,a)) and fields['done'] == (ep['success'] and j == n-1), 'step')
                    buf.update(F32.pack(*a))
                    actions.append(a)
                require(len(actions) == n and buf.hexdigest() == ep['action_sha256'] == m['action_sha256'],
                        'native actions mismatch')
                require([q['physical_step'] for q in ep['trace']] == list(range(0,n,p['E'])), 'queue boundaries')
                require(all(actions[q['physical_step']][-1] == q['gripper_cmd'] for q in ep['trace']), 'gripper')
                yield s,t,i,ep,actions


def avg(xs):
    return round(statistics.fmean(xs), 7) if xs else None


def ratio(a,b):
    return round(a / b,7) if b else None


def jump(u,v):
    # u and v are consecutive environment commands, not Cartesian poses.
    a,b,c,d = u[:3],v[:3],u[3:6],v[3:6]
    speed = (math.hypot(*a)+math.hypot(*b))/2
    xyz = math.dist(a,b)
    return (xyz, speed, math.dist(c,d), int(u[6]!=v[6]),
            int(sum(x*y for x,y in zip(a,b))<0), xyz/speed if speed else 0.)


def neighbors(actions, E):
    # The transition indexed t is command[t-1] -> command[t].
    transitions = [None] + [jump(a,b) for a,b in zip(actions,actions[1:])]
    n = len(actions)
    if E == 1:  # no interior transition for the local control
        return []
    result = []
    for t in range(E,n-1,E):
        left,center,right = transitions[t-1:t+2]
        # For E>=2 left and right are both strictly inside plans.
        inner = tuple((a+b)/2 for a,b in zip(left,right))
        flips = sum(tr[3] for tr in transitions[max(1,t-2):min(n,t+3)])
        result.append((t,center,inner,flips))
    return result


def describe(xs):
    if not xs:
        return dict(n=0)
    out = dict(n=len(xs))
    for j,key in enumerate(('translation','speed','rotation','grip_change','xyz_reversal','relative_xyz')):
        a = [x[1][j] for x in xs]
        b = [x[2][j] for x in xs]
        item = dict(boundary=avg(a),adjacent=avg(b),ratio=ratio(sum(a),sum(b)),
                    excess=avg([x-y for x,y in zip(a,b)]))
        if j in (0,1,2):
            k = math.ceil(.95*len(xs))-1
            item.update(boundary_p95=round(sorted(a)[k],7),adjacent_p95=round(sorted(b)[k],7),
                        fraction_larger=avg([int(x>y) for x,y in zip(a,b)]))
        out[key] = item
    return out


def routing(trace, N):
    c = Counter(episodes=1, plans=len(trace))
    for q in trace:
        g = q['action_gears']
        require(len(g)==N and all(isinstance(x,int) and x in range(7) for x in g), 'gear sequence')
        require(q['total_action_blocks'] == sum(DEPTH[x] for x in g), 'depth')
        require(q['video_depth'] == 30 or q['video_depth']==12 and max(g)<=3, 'fast path')
        up = sum(a<b for a,b in zip(g,g[1:]))
        down = sum(a>b for a,b in zip(g,g[1:]))
        monotone = [max(g[:i+1]) for i in range(N)]
        c.update(dict(gear_calls=N,transitions=N-1,up=up,down=down,same=N-1-up-down,
                      any_up_plans=int(up>0),any_down_plans=int(down>0),
                      any_switch_plans=int(up+down>0),both_directions_plans=int(up>0 and down>0),
                      nondecreasing_changed_steps=sum(x!=y for x,y in zip(g,monotone)),
                      nondecreasing_extra_blocks=sum(DEPTH[x]-DEPTH[y] for x,y in zip(monotone,g)),
                      first_gear_hold_changed_steps=sum(x!=g[0] for x in g),
                      first_gear_hold_block_delta=N*DEPTH[g[0]]-q['total_action_blocks'],
                      fast12=int(q['video_depth']==12),action_blocks=q['total_action_blocks']))
    c.update(dict(any_down_episodes=int(c['down']>0),any_up_episodes=int(c['up']>0),
                  any_switch_episodes=int(c['up']+c['down']>0)))
    return c


def cohort(episodes):
    totals = Counter()
    for x in episodes:
        totals.update(x['totals'])
    xs = [triplet for x in episodes for triplet in x['points']]
    stable = [x for x in xs if x[3] == 0]
    early = [x for x in xs if x[0]+1 < 60]
    equal = [avg([v[1][0]-v[2][0] for v in x['points']]) for x in episodes if x['points']]
    return dict(counts=dict(totals),monotone_plan_coverage=ratio(totals['any_down_plans'],totals['plans']),
                monotone_step_coverage=ratio(totals['nondecreasing_changed_steps'],totals['gear_calls']),
                equal_episode_xyz_excess=avg(equal),episodes_with_larger_jump=sum(v>0 for v in equal),
                boundary=describe(xs),no_grip_change_within_two=describe(stable),
                first60=describe(early),first60_stable=describe([x for x in early if x[3]==0]),
                repeated_grip_nearby=describe([x for x in xs if x[3]>=2]))


def main(name):
    root,out,p,summary,ph = verified(name)
    ref = {}
    if name != 'E3':
        _,eo,ep,_,_ = verified('E3')
        for job in ep['tasks']:
            s,t = job['suite'],job['task']
            for e in read(eo/s/f'task{t:02d}.json')['episodes']:
                ref[(s,t,e['episode'])] = (e['initial_state_sha256'], e['success'])
    groups=defaultdict(list)
    hist=Counter()
    transitions=Counter()
    support=Counter()
    for s,t,i,e,actions in rows(root,out,p):
        totals=routing(e['trace'], p['N'])
        for rec in e['trace']:
            g = rec['action_gears']
            hist.update(g)
            transitions.update(zip(g,g[1:]))
        points=neighbors(actions,p['E'])
        flips=[j for j,(a,b) in enumerate(zip(actions,actions[1:]),1) if a[-1]!=b[-1]]
        totals.update(dict(success=int(e['success']),steps=len(actions),grip_changes=len(flips),
                           closely_spaced_changes=sum(b-a<=4 for a,b in zip(flips,flips[1:])),
                           physical_boundaries=len(e['trace'])-1,paired_boundaries=len(points),
                           first60_complete=int(len(actions)>=60)))
        unit=dict(totals=totals,points=points)
        label='success' if e['success'] else 'failure'
        tags=['all',label,s,f'{s}/{t}']
        if s=='libero_10' and t in (4,6,8):
            tags.extend(['Long468','Long468/'+label])
        if ref:
            h,old=ref[s,t,i]
            cls='unmatched' if h!=e['initial_state_sha256'] else {
                (1,1):'both_success',(1,0):'new_failure',(0,1):'rescue',(0,0):'both_fail'}[old,e['success']]
            tags.append('relative_E3/'+cls)
            if s=='libero_10' and t in (4,6,8):
                tags.append('Long468_relative_E3/'+cls)
        for tag in tags:
            groups[tag].append(unit)
        if points:
            support[s,t] += sum(v[1][0]-v[2][0] for v in points)
    require(len(groups['all'])==2000 and sum(x['totals']['success'] for x in groups['all'])==
            summary['overall']['successes'], 'score mismatch')
    results = {k:cohort(v) for k,v in groups.items()}
    total = results['all']
    report = dict(name=name,H=p['H'],E=p['E'],N=p['N'],plan_sha256=ph,
                  definitions=dict(
                      boundary='Command jump from action t-1 to t for each positive multiple t of E. Require commands on both sides and adjacent control transitions t-1 and t+1.',
                      adjacent='Mean of the two within-plan jumps at t-1 and t+1, paired in the same rollout. At E=2 adjacent controls can overlap. No comparison at E=1.',
                      translation='L2 of the first three command differences. Rotation uses the next three. Both are control quantities, not realized pose changes.',
                      speed='Mean of the two command translation norms in the transition.',
                      relative_xyz='Translation jump divided by speed for each transition before averaging, zero for two zero vectors.',
                      xyz_reversal='Dot product of the two translation commands < 0. Sensitive to tiny commands.',
                      grip_change='Change in postprocessed command, not physical contact. Stable and repeated subsets have 0 or at least 2 sign changes in transitions t-2 through t+2, clipped to available actions.',
                      first60='Use transitions with t+1 < 60 in every available episode. first60_complete counts episodes with at least 60 commands.',
                      weighting='Transition weighted unless explicitly marked. Equal-episode excess is the mean of per-episode paired mean differences. Longer episodes may have more events.',
                      nondecreasing='Cumulative maximum applied separately to each observed gear sequence. Only first violation per planning call necessarily indicates an intervention on that original input. Later decisions may change on-policy.',
                      first_gear_hold='All denoising calls assigned first observed gear, descriptive coverage only. Neither hypothetical cost is a realized run. No causal inference.',
                      source='Original per-step SQLite controller actions matched to task JSON by SHA-256 and checked against gripper at each replan. No unexecuted tail used.'),
                  gear_histogram={str(i):hist[i] for i in range(7)},
                  transitions={f'{a}->{b}':n for (a,b),n in sorted(transitions.items())},
                  tasks_with_positive_xyz_excess=sum(x>0 for x in support.values()),groups=results)
    dest=R/'raw'/('signals_'+name+'.json')
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(dest)
    print('counts',total['counts'])
    for key in ('boundary','no_grip_change_within_two','first60','first60_stable','repeated_grip_nearby'):
        z=total[key]
        print(key,z['n'],{k:z[k]['ratio'] for k in ('translation','speed','rotation','grip_change','relative_xyz') if k in z})
    print('task support',report['tasks_with_positive_xyz_excess'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    main(parser.parse_args().name)
