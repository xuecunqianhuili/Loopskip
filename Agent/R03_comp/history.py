"""Read-only historical coverage and training audit. No training or inference."""
import hashlib
import json
import sqlite3
import random
from collections import Counter
from contextlib import closing
from pathlib import Path

R = Path(__file__).resolve().parent
F = R.parent / 'FullEval'
P = R.parents[1]
T = P / 'experiments/2026-12-15/05-ten-hour'
J = T / 'outputs/router'
L = P / 'outputs/wam_libero/stage1_skip7/metrics.jsonl'
DEPTH = (4, 6, 9, 12, 18, 24, 30)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training():
    metrics = [json.loads(s) for s in L.read_text().splitlines()][:4340]
    assert [x['update'] for x in metrics] == list(range(1, 4341))
    assert metrics[-1]['epoch'] == 2
    for src in ('train.py', 'model.py', 'stage2.py'):
        assert digest(T / 'source/wam' / src) == digest(F / 'work/loopskip/wam' / src)
    names = [f'g{g}_n{n}' for g in range(7) for n in (2, 5, 10)]
    rng = random.Random(f"loopskip-wam-v1:42:{','.join(names)}")
    seq = []
    while len(seq) < 4340:
        block = list(names)
        rng.shuffle(block)
        seq.extend(block)
    assert [x['schedule'] for x in metrics] == seq[:4340]
    counts = Counter()
    for m in metrics:
        assert m['schedule'] == f"g{m['gear']}_n{m['steps']}"
        counts[m['schedule']] += 1
    assert len(counts) == 21
    stages = load(J / 'labels_manifest.json')
    assert stages['backbone_identity'] == '15bd96a62c456c2cf3507b6d8d8978d2'
    cfg = stages['extract_config']
    assert cfg['action_horizon'] == 32 and cfg['exec_prefix'] == 10
    assert cfg['steps_list'] == [2, 5, 10] and cfg['family'] == 'joint'
    logs = [json.loads(line) for line in (J / 'joint_train.jsonl').read_text().splitlines()]
    return dict(stage1_updates=len(metrics), stage1_schedule_exact_matches=len(metrics), stage1_schedules=dict(sorted(counts.items())),
                stage1_N2=[counts[f'g{i}_n2'] for i in range(7)],
                stage2_identity=stages['backbone_identity'], stage2_steps=cfg['steps_list'],
                stage2_log_epochs=len(logs), stage2_samples_last_epoch={
                    split: logs[-1][split]['samples'] for split in ('train', 'valid')})


def baseline():
    current = load(F / 'manifest.json')['runs']['j32']
    plan = load(F / 'plans/j32.json')
    assert digest(F / 'plans/j32.json') == current['plan_sha']
    assert (plan['H'], plan['E'], plan['N'], plan['epsilon']) == (32, 10, 2, [.08, .16])
    hist = {x: Counter() for x in ('all', 'eligible', 'fast12', 'second_g6')}
    bygroup = {}
    for j in plan['tasks']:
        s, task, uid = j['suite'], j['task'], j['eval_id']
        t = load(F / f'results/j32/{s}/task{task:02d}.json')
        assert t['evaluator']['eval_id'] == uid
        rec = F / f'recordings/j32/{s}/task{task:02d}'
        path = rec / f'recording-{uid}.sqlite'
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            entries = list(db.execute('select episode_id, eid, steps, status from episode_results order by episode_id'))
        assert [x[0] for x in entries] == list(range(50))
        assert len(t['episodes']) == 50
        for ep, (idx, eid, steps, status) in zip(t['episodes'], entries):
            assert ep['episode'] == idx and ep['steps'] == steps
            assert status == ('success' if ep['success'] else 'fail')
            traces = [json.loads(x) for x in (rec / 'traces' / (eid + '.jsonl')).read_text().splitlines()]
            assert traces == ep['trace'] and [x['physical_step'] for x in traces] == list(range(0, steps, 10))
            c = Counter(episodes=1)
            for tr in traces:
                g1, g2 = tr['action_gears']
                assert tr['action_depths'] == [DEPTH[g1], DEPTH[g2]]
                key = f'{g1}/{g2}'
                mode = tr['video_mode']
                assert mode in ('fast12', 'full30') and (mode == 'full30' or max(g1, g2) <= 3)
                category = 'fast12' if mode == 'fast12' else 'second_g6' if g2 == 6 else 'eligible'
                hist['all'][key] += 1
                hist[category][key] += 1
                c['plans'] += 1
                c[category] += 1
                direction = 'same' if g1 == g2 else 'up' if g1 < g2 else 'down'
                c[direction] += 1
                if category == 'eligible':
                    c['eligible_' + direction] += 1
                    c['eligible_executed_actions'] += min(10, steps - tr['physical_step'])
            c['covered'] = int(c['eligible'] > 0)
            c['covered_switch'] = int(c['eligible_up'] + c['eligible_down'] > 0)
            c['covered_same'] = int(c['eligible_same'] > 0)
            c['eligible_switch'] = c['eligible_up'] + c['eligible_down']
            c['switch'] = c['up'] + c['down']
            for group in ('all', status, s, s + '/' + status):
                bygroup.setdefault(group, Counter()).update(c)
    assert hist['all'] == current['route_counts']
    assert bygroup['all']['plans'] == current['requests'] == 35392
    assert bygroup['all']['fast12'] == current['vision_counts']['fast12']
    assert bygroup['fail']['episodes'] == 119 and bygroup['success']['episodes'] == 1881
    pairs = {pair: {name: hh[pair] for name, hh in hist.items()} for pair in sorted(hist['all'])}
    return dict(groups=bygroup, pairs=pairs,
                step_counts=[[sum(n for pair,n in hist['all'].items() if pair.split('/')[k] == str(g))
                              for g in range(7)] for k in range(2)])


if __name__ == '__main__':
    paths = [F / 'manifest.json', F / 'plans/j32.json', L, J / 'labels_manifest.json', J / 'joint_train.jsonl',
             T / 'config/stage1.yaml', T / 'config/stage2.yaml', F / 'work/loopskip/wam/batched.py',
             F / 'work/third_git/LoopedWAM/src/loopedwam/models/action_dit.py',
             *(T / 'source/wam' / f for f in ['train.py', 'model.py', 'stage2.py'])]
    stats = dict(training=training(), baseline=baseline(), source_sha256={str(p.relative_to(P)):digest(p) for p in paths})
    (R / 'history.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats['training']))
    for key, x in stats['baseline']['groups'].items(): print(key, dict(x))
