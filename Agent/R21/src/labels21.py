"""Verify R21 raw branches and reconstruct both target columns without model execution.

The verifier has its own slot and dispatch reconstruction. It never imports the
collector, model, policy, environment, official episodes or training code.
Full invocation publishes immutable tables. --readonly recomputes and compares
them. --smoke and --wave N audit subsets without publishing training inputs.
"""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from old21 import (PREV, ROOT, SUITES, SPLITS, NOISE, TRIPLES, canonical, sha, digest,
                   put_data, put_csv, read, signed, verify)

HEX = re.compile('[0-9a-f]{64}')
BEFORE = ('slot', 'step', 'remaining', 'state', 'input_sha256', 'rgb_sha256',
          'proprio_sha256', 'cameras', 'noise_sha256')
SAME = BEFORE + ('id', 'steps_slots', 'action_sha256', 'raw_plan_sha256', 'normalized_sha256')
COST = {'fast': 39, 'slow': 45, 'u': 42, 'null': 42, 'mother': 42}


def expected_path(route):
    """Construct Fast and Slow from intersection and union of the 42 paths."""
    assert type(route) is int and 0 <= route <= 60
    a = [set(range(3)) | set(range(21, 30)), set(range(30))]
    if route == 0:
        return list(map(sorted, a))
    u = {b + 2 for b in TRIPLES[1 + (route-1) % 20]}
    b = [a[0] | u, a[1] - u]
    op = (lambda x, y: y) if route <= 20 else (set.intersection if route <= 40 else set.union)
    return [sorted(op(x, y)) for x, y in zip(a, b)]


LOGICAL = [expected_path(i) for i in range(61)]
assert len({canonical(x) for x in LOGICAL}) == 61


def finite(x):
    assert type(x) in (float, int) and math.isfinite(x) and x >= 0


def validate_row(row, root, anchor, first_id, kind):
    slot, start, limit = root['slot'], anchor['step'], root['limit']
    assert row['root_key'] == root['root_key'] and row['slot'] == slot
    assert row['start'] == start and start % 8 == 0
    end = row['steps']
    assert type(end) is int and 0 <= start < end <= limit
    assert type(row['success']) is bool and row['terminal'] == ('success' if row['success'] else 'timeout')
    assert row['success'] or end == limit
    assert HEX.fullmatch(row['end_state'])
    plans = row['plans']
    assert len(plans) == (end-start+7)//8 and len(row['commands']) == end-start
    for k in ('planning_s', 'episode_s', 'reset_s'):
        finite(row[k])
    for j, p in enumerate(plans):
        assert p['step'] == start + 8*j and p['remaining'] == limit-p['step'] > 0
        assert p['slot'] == slot and p['noise_sha256'] == NOISE
        assert len(p['cameras']) == 2 and all(HEX.fullmatch(h) for h in p['cameras'])
        for k in ('state', 'input_sha256', 'rgb_sha256', 'proprio_sha256', 'raw_plan_sha256', 'normalized_sha256'):
            assert HEX.fullmatch(p[k])
        target = first_id if j == 0 else 0
        assert p['id'] == target and p['steps_slots'] == LOGICAL[target], (slot, kind, start, j)
        assert sum(map(len, p['steps_slots'])) == (COST[kind] if j == 0 else 42)
        finite(p['ms'])
    assert abs(math.fsum(p['ms'] for p in plans)*.001-row['planning_s']) < 1e-8
    planned = np.asarray([p['action'] for p in plans], dtype='<f4')
    assert planned.shape == (len(plans), 8, 7) and np.isfinite(planned).all()
    assert np.isin(planned[:, :, -1], [-1., 0., 1.]).all()
    assert all(sha(x.tobytes()) == p['action_sha256'] for x, p in zip(planned, plans))
    commands = np.asarray(row['commands'], dtype='<f4')
    assert commands.shape == (end-start, 7) and commands.tobytes() == planned.reshape(-1, 7)[:end-start].tobytes()


def validate_dispatch(rows):
    for j in range(max(len(x['plans']) for x in rows)):
        plans = [x['plans'][j] for x in rows if j < len(x['plans'])]
        active = [p['slot'] for p in plans]
        assert active and active == sorted(set(active))
        union = [sorted(set().union(*(p['steps_slots'][step] for p in plans))) for step in range(2)]
        calls = 36 + sum(3 <= slot <= 8 for step in union for slot in step)
        assert 39 <= calls == sum(map(len, union)) <= 48
        for p in plans:
            assert p['active'] == active and p['batch_slots'] == union and p['physical_calls'] == calls
            assert p['ms'] == plans[0]['ms']


def compare(row, ref, offset=0):
    """Compare complete suffix with the previous run at every planning boundary."""
    assert all(row[k] == ref[k] for k in ('root_key', 'slot', 'steps', 'success', 'terminal', 'end_state'))
    assert offset % 8 == 0 and row['start'] == ref['start'] + offset
    assert np.asarray(row['commands'], '<f4').tobytes() == np.asarray(ref['commands'][offset:], '<f4').tobytes()
    for a, b in zip(row['plans'], ref['plans'][offset//8:], strict=True):
        assert all(a[k] == b[k] for k in SAME), (row['root_key'], a['step'], 'suffix divergence')


def verify_selection(roots, quality):
    grouped = defaultdict(list)
    for i, r in enumerate(roots):
        key = r['root_key']
        grouped[r['suite'], r['task_id']].append((int(canonical([21044, key]), 16), i//4, r['slot'], key))
    assert len(grouped) == 40
    selected = defaultdict(dict)
    for candidates in grouped.values():
        assert len(candidates) == 64
        chosen = [c for c in candidates if c[0] % 100 == 0] or [min(candidates)]
        for _, w, s, key in chosen:
            j = int(canonical([21045, key]), 16) % 3
            selected[w, j][s] = key
    expected = {(w, j, s, key) for (w, j), ids in selected.items() for s, key in ids.items()}
    actual = {(x['wave'], x['j'], x['slot'], x['root_key']) for x in quality['suffix']}
    assert actual == expected and len(actual) == len(quality['suffix'])
    smoke = {x['wave']: x for x in quality['smoke']}
    assert len(smoke) == len(quality['smoke']) == 4 and {x['suite'] for x in smoke.values()} == set(SUITES)
    assert all(roots[4*w]['suite'] == x['suite'] and x['grip'] for w, x in smoke.items())
    return selected, smoke


def prepare():
    old = signed('checks/old.json')
    verify(ROOT.parent, old['source'])
    verify(ROOT, old['files'])
    orig = signed(PREV / 'checks/labels.json')
    assert canonical(orig['raw']) == old['raw_manifest_sha256']
    with np.load('results/old.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    with open('results/old.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(d['branch_key'])) == old['anchors'] == 7680
    assert np.array_equal(d['R_42'], np.where(d['g'] > 0, d['R_B'], d['R_A']))
    assert sha(d['g'].tobytes()) == old['numerical']['gate_sha256']
    roots = [json.loads(x) for x in (PREV/'plans/roots.jsonl').read_bytes().splitlines()]
    assert len(roots) == len(set(d['root_key'])) == old['roots'] == 2560
    aids = {(int(r['wave']), int(r['slot']), int(r['j'])): i for i, r in enumerate(rows)}
    assert len(aids) == len(rows)
    for i, r in enumerate(roots):
        wave, slot = divmod(i, 4)
        assert r['slot'] == slot and r['split'] in SPLITS and r['suite'] in SUITES
        for j in range(3):
            k = aids[wave, slot, j]
            assert all(d[name][k] == r[name] for name in ('root_key', 'slot', 'suite', 'root_index', 'split', 'limit'))
            assert d['task'][k] == r['task_id'] and d['wave'][k] == wave and d['j'][k] == j
            assert rows[k]['root_key'] == r['root_key'] and rows[k]['branch_key'] == d['branch_key'][k]
    protocol = read('plans/protocol.json')
    assert canonical(protocol['spec']) == protocol['signature'] and protocol['spec']['plans'] == LOGICAL
    selected, smoke = verify_selection(roots, read('plans/quality.json'))
    return old, orig, d, rows, roots, aids, selected, smoke


class Verifier:
    def __init__(self, historical_only=False):
        self.old, self.orig, self.d, self.rows, self.roots, self.aids, self.selected, self.smoke = prepare()
        self.raw = {}
        self.index = []
        self.quality = []
        self.certs = {}
        self.seen = set()
        self.historical_only = historical_only
        if not historical_only:
            plan = read('plans/collection.json')
            self.signature = plan['signature']
            assert HEX.fullmatch(self.signature)
            if 'spec' in plan:
                assert canonical(plan['spec']) == self.signature
                verify(ROOT, plan['spec'])

    def load(self, w, j, kind, area, slots):
        new = area != 'history'
        base = 'collection' if area in ('history', 'branch') else 'collection/'+area
        name = f'{base}/mother/{w:04d}.json' if kind == 'mother' else f'{base}/branch/{w:04d}_{j}_{kind}.json'
        path = (ROOT if new else PREV) / name
        b = path.read_bytes()
        x = json.loads(b)
        assert (x['wave'], x['j'], x['kind']) == (w, j, kind), name
        assert x['sha256'] == canonical(x['rows']), name
        assert [v['slot'] for v in x['rows']] == sorted(slots), name
        finite(x['elapsed_s'])
        if new:
            assert x['signature'] == self.signature, ('incompatible branch signature', path)
            g = x['gpu']
            cert = f'checks/collection_gpu{g}.json'
            if cert not in self.certs:
                meta = read(cert)
                assert meta['status'] == 'PASS' and meta['signature'] == self.signature
                assert meta['anchor_sha256'] == digest('checks/collection_anchor.json')
                self.certs[cert] = digest(cert), meta['uuid']
            assert (x['cert'], x['device']) == self.certs[cert]
            assert name not in self.raw
            self.raw[name] = sha(b)
        else:
            assert x['signature'] == self.orig['collection_signature'] and sha(b) == self.orig['raw'][name]
        return name, x

    def history(self, w):
        roots = self.roots[w*4:w*4+4]
        _, archive = self.load(w, -1, 'mother', 'history', range(4))
        moms = archive['rows']
        for s, m in enumerate(moms):
            validate_row(m, roots[s], {'step': 0}, 0, 'mother')
        validate_dispatch(moms)
        proposals = []
        for j in range(3):
            _, ref = self.load(w, j, 'u', 'history', range(4))
            proposals.append(ref['rows'])
            for s, r in enumerate(ref['rows']):
                i = self.aids[w, s, j]
                d, a, mom = self.d, self.rows[i], moms[s]
                first = mom['plans'][int(d['step'][i])//8]
                u = int(d['u'][i])
                assert first['proposal'] == u and np.array_equal(d['h'][i], first['h'])
                assert d['T'][i] == len(mom['plans'])
                assert all(d[k][i] == first[k] for k in ('score', 'gap', 'slot', 'state', 'step', 'remaining',
                                                       'input_sha256', 'noise_sha256'))
                assert a['action_A'] == first['action_sha256']
                assert a['action_B'] == r['plans'][0]['action_sha256']
                assert a['h_sha256'] == sha(d['h'][i].tobytes())
                validate_row(r, roots[s], first, u, 'u')
                assert all(first[k] == r['plans'][0][k] for k in BEFORE)
                assert d['R_A'][i] == int(mom['success']) and d['R_B'][i] == int(r['success'])
                assert d['R_B'][i] == d['R_A'][i] + int(a['y_old'])
            validate_dispatch(ref['rows'])
        return moms, proposals

    def inspect(self, w, j, kind, area, slots, mothers, proposals):
        name, x = self.load(w, j, kind, area, slots)
        for r in x['rows']:
            s = r['slot']
            i = self.aids[w, s, j]
            root, mom, label = self.roots[w*4+s], mothers[s], self.rows[i]
            u, step = int(self.d['u'][i]), int(self.d['step'][i])
            anchor = mom['plans'][step//8]
            route = {'fast': u+20, 'slow': u+40, 'null': 0, 'u': u}[kind]
            validate_row(r, root, anchor, route, kind)
            first = r['plans'][0]
            assert all(first[k] == anchor[k] for k in BEFORE), ('pre-intervention drift', name, s)
            key = canonical([r['root_key'], step, route, 'P42', self.signature])
            rec = dict(split=root['split'], suite=root['suite'], task=root['task_id'], wave=w,
                       slot=s, j=j, root_key=r['root_key'], step=step, remaining=anchor['remaining'],
                       area=area, kind=kind, branch_key=key, reference_key=label['branch_key'],
                       u=u, first_id=route, first_calls=COST[kind], first_action=first['action_sha256'],
                       first_raw=first['raw_plan_sha256'], first_normalized=first['normalized_sha256'],
                       state=first['state'], input_sha256=first['input_sha256'], noise=first['noise_sha256'],
                       source=name, raw_sha256=self.raw[name], signature=x['signature'], gpu=x['gpu'],
                       device=x['device'], wave_elapsed_s=x['elapsed_s'], pid=x['pid'],
                       suffix_steps=r['steps']-step, requests=len(r['plans']), success=int(r['success']),
                       **{k: r[k] for k in ('terminal', 'end_state', 'steps', 'episode_s', 'planning_s', 'reset_s')})
            if area in ('suffix', 'smoke'):
                if kind == 'null':
                    compare(r, mom, step)
                else:
                    assert kind == 'u' and area == 'smoke'
                    compare(r, proposals[j][s])
                self.quality.append(rec)
                continue
            assert area == 'branch' and (i, kind) not in self.seen
            self.seen.add((i, kind))
            code = {'fast': 'F', 'slow': 'S'}[kind]
            label.update({'branch_'+code: name, 'key_'+code: key, 'action_'+code: first['action_sha256'],
                          'end_'+code: r['steps'], 'terminal_'+code: r['terminal'], 'R_'+code: int(r['success'])})
            self.index.append(rec)
        validate_dispatch(x['rows'])

    def wave(self, w, smoke_only=False):
        mothers, proposals = self.history(w)
        if self.historical_only:
            return
        if w in self.smoke:
            for s, j, t in self.smoke[w]['grip']:
                cmds = mothers[s]['commands']
                assert 1 <= t < len(cmds) and cmds[t][-1] != cmds[t-1][-1]
                assert abs(t-int(self.d['step'][self.aids[w, s, j]])) <= 4
        for j in range(3):
            if w in self.smoke:
                for kind in ('null', 'u'):
                    self.inspect(w, j, kind, 'smoke', range(4), mothers, proposals)
            if smoke_only:
                continue
            if (w, j) in self.selected:
                self.inspect(w, j, 'null', 'suffix', self.selected[w, j], mothers, proposals)
            for kind in ('fast', 'slow'):
                self.inspect(w, j, kind, 'branch', range(4), mothers, proposals)

    def complete(self, readonly):
        d = self.d
        n = len(self.rows)
        assert len(self.seen) == len(self.index) == 2*n == 15360
        assert len({x['branch_key'] for x in self.index}) == len(self.index)
        assert len({(x['root_key'], x['step'], x['kind']) for x in self.index}) == len(self.index)
        assert len(self.quality) == 96 + sum(len(v) for v in self.selected.values())
        assert len({x['branch_key'] for x in self.quality}) == len(self.quality)
        assert {str(f) for f in Path('collection').glob('**/branch/[0-9]*.json')} == set(self.raw)
        smoke = read('checks/empty_intervention.json')
        assert smoke['signature'] == self.signature and smoke['status'] == 'PASS'
        assert smoke['nulls'] == smoke['proposals'] == 48 and smoke['errors'] == 0
        for name in ('F', 'S'):
            d['R_'+name] = np.array([r['R_'+name] for r in self.rows], np.int64)
            d['key_'+name] = np.array([r['key_'+name] for r in self.rows])
            d['y_'+name] = d['R_'+name] - d['R_A']
            d['d_'+name] = d['R_'+name] - d['R_42']
            assert np.isin(d['R_'+name], [0, 1]).all()
            for i, r in enumerate(self.rows):
                r['y_'+name] = int(d['y_'+name][i])
                r['d_'+name] = int(d['d_'+name][i])
        assert len(set(d['key_F']) | set(d['key_S']) | set(d['branch_key'])) == 3*n
        summary, tab = statistics(d, self.rows)
        assert sum(x['branches'] for x in summary.values()) == len(self.index)
        for split, stats in summary.items():
            prior = self.old[split]
            assert stats['anchors'] == prior['anchors'] and stats['roots'] == prior['roots']
            assert stats['B_A']['nonzero_roots'] == prior['nonzero_roots']
            assert stats['B_A']['positive'] == prior['rescues'] and stats['B_A']['negative'] == prior['new_failures']
            print(split, stats, flush=True)
        quality = dict(smoke_null=48, smoke_B=48, reviewed_suffix=len(self.quality)-96, suffix_tasks=40,
                       mismatches=0, checks='start, state, input, noise, path, actions, commands, terminal state')
        paths = ['checks/old.json', 'checks/empty_intervention.json', 'checks/collection_anchor.json',
                 'plans/protocol.json', 'plans/quality.json', 'plans/collection.json',
                 'src/old21.py', 'src/labels21.py', *self.certs]
        files = {p: put_csv(p, rows, readonly) for p, rows in (
            ('results/branch_index.csv', self.index), ('results/quality_index.csv', self.quality),
            ('results/label_stats.csv', tab))}
        proof = dict(anchors=n, roots=len(set(d['root_key'])), branches=len(self.index),
                     raw=self.raw, collection_signature=self.signature, old=self.old['signature'],
                     source={p: digest(p) for p in paths}, quality=quality,
                     incremental_suffix_steps=sum(r['suffix_steps'] for r in self.index),
                     incremental_requests=sum(r['requests'] for r in self.index),
                     definitions=dict(
                         R_42='B if g>0 else A. One intervention only, subsequent P42.',
                         y_F='R_F - R_A', y_S='R_S - R_A', d_F='R_F - R_42', d_S='R_S - R_42',
                         roots='A root counts once per event if any of its anchors qualifies. Directional sets may overlap.',
                         joint='Pattern keys in A B F S order.',
                         actual_new='At least one Fast or Slow intervention changes the outcome from the specified reference.'),
                     **summary)
        put_data('labels', d, self.rows, proof, readonly, files)


def describe(d, rows, mask):
    keys = d['root_key'][mask]
    n = len(keys)
    assert len(set(keys)) * 3 == n
    a, b, f, s, r = [d['R_'+k][mask] for k in ('A', 'B', 'F', 'S', '42')]
    def roots(m):
        return len(set(keys[m]))
    def count(m):
        return dict(anchors=int(m.sum()), roots=roots(m))
    def directions(x):
        assert np.isin(x, [-1, 0, 1]).all()
        return dict(nonzero=int((x != 0).sum()), positive=int((x > 0).sum()),
                    negative=int((x < 0).sum()), ties=int((x == 0).sum()),
                    nonzero_roots=roots(x != 0), positive_roots=roots(x > 0), negative_roots=roots(x < 0),
                    bidirectional_roots=roots(x > 0) + roots(x < 0) - roots(x != 0))
    unanimous = a+b+f+s
    out = dict(roots=len(set(keys)), anchors=n, branches=2*n,
               B_A=directions(b-a), F_A=directions(f-a), S_A=directions(s-a),
               F_42=directions(f-r), S_42=directions(s-r),
               any_new_vs_A=count((f != a) | (s != a)), any_new_vs_42=count((f != r) | (s != r)),
               disagreement=count((unanimous > 0) & (unanimous < 4)),
               all_fail=count(unanimous == 0), all_success=count(unanimous == 4),
               new_only=count((a == b) & ((f != a) | (s != a))),
               joint={format(i, '04b'): count((a*8+b*4+f*2+s) == i) for i in range(16)})
    assert out['disagreement']['anchors']+out['all_fail']['anchors']+out['all_success']['anchors'] == n
    assert sum(z['anchors'] for z in out['joint'].values()) == n
    assert out['new_only']['anchors']+out['B_A']['nonzero'] == out['disagreement']['anchors']
    subset = [rows[k] for k in np.flatnonzero(mask)]
    for mode in ('F', 'S'):
        out['same_action_'+mode+'_A'] = count(np.array([x['action_'+mode] == x['action_A'] for x in subset]))
        out['same_action_'+mode+'_42'] = count(np.array([
            x['action_'+mode] == x['action_B' if float(x['g']) > 0 else 'action_A'] for x in subset]))
        out['timeout_'+mode] = count(np.array([x['terminal_'+mode] == 'timeout' for x in subset]))
    return out


def statistics(d, rows):
    def flatten(data, prefix=''):
        for k, v in data.items():
            key = prefix + k
            if isinstance(v, dict):
                yield from flatten(v, key+'_')
            else:
                yield key, v
    result = {}
    table = []
    for split, quota in SPLITS.items():
        w = d['split'] == split
        assert int(w.sum()) == quota*120
        result[split] = describe(d, rows, w)
        for suite in SUITES:
            for task in range(10):
                m = w & (d['suite'] == suite) & (d['task'] == task)
                assert int(m.sum()) == 3*quota
                table.append(dict(split=split, suite=suite, task=task, **dict(flatten(describe(d, rows, m)))))
    return result, table


def main(args):
    assert __debug__ and Path.cwd() == ROOT
    assert args in ([], ['--readonly'], ['--smoke'], ['--history']) or (
        len(args) == 2 and args[0] == '--wave' and int(args[1]) in range(640))
    v = Verifier(historical_only=args == ['--history'])
    if args == ['--smoke']:
        for w in sorted(v.smoke):
            v.wave(w, True)
        assert len(v.quality) == 96
        print('PASS 48 A + 48 B smoke suffixes including all four suites and gripper transitions')
        return
    if args and args[0] == '--wave':
        v.wave(int(args[1]))
        assert len(v.index) == 24
        print('PASS original slots and 24 interventions in wave', args[1])
        return
    for w in range(640):
        v.wave(w)
        if (w+1) % 20 == 0:
            print('Verified', w+1, '/ 640 waves,', len(v.index), 'incremental branches,',
                  len(v.quality), 'control replays', flush=True)
    if args == ['--history']:
        print('PASS R17 independent A/B reconstruction')
        return
    v.complete(readonly=args == ['--readonly'])


if __name__ == '__main__':
    main(sys.argv[1:])
