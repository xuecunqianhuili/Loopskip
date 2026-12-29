"""CPU-only control-step audit of the predefined R21 quality samples.

This process never infers actions or renders images. For each sampled pair,
it replays both recorded command streams from separate native resets. At each
control it compares Sim.state(), which covers the native integration state,
controller, RNG streams, mutable fixtures, gripper and clocks. At archived
planning boundaries it also verifies the stored state, image pair equality,
proprioception and full input hash. Image hashes come from the GPU replays.

--smoke processes the first 48 A and 48 B checks. No arguments reuses these
receipts and adds the 45 predefined P42 suffix checks. --readonly verifies all
raw archives and per-control receipts without creating simulations or files.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
if os.nice(0) < 15:
    os.nice(15-os.nice(0))

import numpy as np
from labels21 import Verifier, HEX
from old21 import ROOT, PREV, enc, canonical, put, read, sha, signed, digest

CACHE = Path('checkpoints/control_audit')
SMOKE = Path('checks/control_smoke.json')
REPORT = Path('checks/control_audit.json')


def cpu_budget():
    load = os.getloadavg()[0] / max(1, len(os.sched_getaffinity(0)))
    if load > 1:
        time.sleep(min(1.5, load-1))


def full(mom, row):
    k = row['start']
    commands = np.asarray(mom['commands'][:k] + row['commands'], dtype='<f4')
    plans = mom['plans'][:k//8] + row['plans']
    assert commands.shape == (row['steps'], 7) and len(plans) == (row['steps']+7)//8
    return commands, plans, row['success'], row['end_state']


def replay(sim, root, stream):
    commands, plans, success, terminal = stream
    cpu_budget()
    obs = sim.reset(root)
    states = []
    for step, cmd in enumerate(commands):
        assert sim.steps == obs['physical_step'] == step
        states.append(sim.state())
        if step % 8 == 0:
            p = plans[step//8]
            assert p['step'] == step and p['state'] == states[-1], (root['root_key'], step)
            proprio = sha(np.asarray(obs['states'], dtype='<f4').tobytes())
            assert proprio == p['proprio_sha256']
            assert p['input_sha256'] == canonical([p['rgb_sha256'], proprio, obs['task_description'],
                                                   step, obs['contact_delta']])
        obs, done = sim.step(cmd)
        assert bool(done) == bool(success and step+1 == len(commands)), (root['root_key'], step)
    states.append(sim.state())
    assert states[-1] == terminal and (success or sim.steps == root['limit'])
    return states


def seal(path, data, readonly):
    obj = dict(data, status='PASS')
    obj['signature'] = canonical(obj)
    put(path, enc(obj)+b'\n', readonly)
    assert signed(path) == obj
    return digest(path)


class Audit:
    def __init__(self, readonly):
        self.readonly = readonly
        self.v = Verifier()
        self.sim = None
        self.files = {}
        self.counts = dict(controls=0, suffix_controls=0, plans=0, nulls=0, proposals=0, suffixes=0)
        self.source = {f: digest(f) for f in ('src/control_audit21.py', 'src/old21.py', 'src/labels21.py',
            '../R17/src/env17.py', '../R17/src/rootutil17.py', '../R10F/src/adapter/eval_libero.py',
            'checks/old.json', 'plans/quality.json', 'plans/collection.json', 'checks/empty_intervention.json')}
        self.signature = canonical(self.source)
        assert read('checks/empty_intervention.json')['signature'] == self.v.signature

    def check(self, root, mom, reference, current, rec):
        old = full(mom, reference)
        new = full(mom, current)
        commands, plans, success, end_state = new
        assert old[0].tobytes() == commands.tobytes() and old[2:] == new[2:]
        for l, r in zip(old[1], plans, strict=True):
            assert all(l[k] == r[k] for k in ('state', 'input_sha256', 'proprio_sha256', 'rgb_sha256',
                                             'cameras', 'action_sha256', 'noise_sha256'))
        w, j, s = rec['wave'], rec['j'], rec['slot']
        kind, area = rec['kind'], rec['area']
        key = f'{area}_{w:04d}_{j}_{kind}_{s}'
        file = CACHE/(key+'.json')
        mother_path = f'collection/mother/{w:04d}.json'
        ref_path = mother_path if kind == 'null' else f'collection/branch/{w:04d}_{j}_u.json'
        data = dict(audit=self.signature, suite=root['suite'], task=root['task_id'], root_key=root['root_key'],
                    wave=w, slot=s, j=j, area=area, kind=kind, start=current['start'], commands=len(commands),
                    command_sha256=sha(commands.tobytes()), plans=len(plans), success=success, terminal=end_state,
                    mother=mother_path, ref=ref_path, old_mother_sha256=self.v.orig['raw'][mother_path],
                    old_reference_sha256=self.v.orig['raw'][ref_path], new=rec['source'],
                    new_sha256=rec['raw_sha256'], inputs=canonical([p['input_sha256'] for p in plans]))
        if file.is_file():
            receipt = signed(file)
            states = receipt['states']
            assert receipt['old_trace'] == receipt['new_trace'] == canonical(states)
            old_hash, new_hash = receipt['old_trace'], receipt['new_trace']
        else:
            assert not self.readonly, file
            if self.sim is None:
                from env17 import Sim
                self.sim = Sim(render=False)
            states = replay(self.sim, root, old)
            check = replay(self.sim, root, new)
            old_hash, new_hash = canonical(states), canonical(check)
            assert states == check and old_hash == new_hash, ('per-control mismatch', key)
        assert len(states) == len(commands)+1 and all(HEX.fullmatch(x) for x in states)
        assert states[-1] == end_state and all(states[p['step']] == p['state'] for p in plans)
        data.update(states=states, old_trace=old_hash, new_trace=new_hash)
        self.files[str(file)] = seal(file, data, self.readonly)
        self.counts['controls'] += len(commands)
        self.counts['suffix_controls'] += len(commands)-current['start']
        self.counts['plans'] += len(plans)
        self.counts['suffixes' if area == 'suffix' else 'nulls' if kind == 'null' else 'proposals'] += 1
        print('Verified', key, 'controls', len(commands), 'pairs', len(self.files), flush=True)

    def wave(self, w, cases):
        moms, proposals = self.v.history(w)
        for j, kind, area, slots in cases:
            n = len(self.v.quality)
            self.v.inspect(w, j, kind, area, slots, moms, proposals)
            records = self.v.quality[n:]
            rows = read(records[0]['source'])['rows']
            for rec, fresh in zip(records, rows, strict=True):
                s = rec['slot']
                assert fresh['slot'] == s and rec['raw_sha256'] == digest(rec['source'])
                root, mom = self.v.roots[w*4+s], moms[s]
                self.check(root, mom, mom if kind == 'null' else proposals[j][s], fresh, rec)

    def report(self, path):
        seal(path, dict(audit=self.signature, source=self.source, pairs=len(self.files), files=self.files,
                        mismatches=0, **self.counts,
                        method='R17 Sim(render=False), independent native resets, original recorded commands',
                        frequency='integration, RNG, controller, gripper and clocks at each control step plus terminal',
                        inputs='stored GPU image digests at each planning boundary, CPU proprioception and contact data'),
             self.readonly)
        print(path, 'PASS', self.counts, flush=True)

    def run(self, smoke_only):
        if not self.readonly:
            CACHE.mkdir(exist_ok=True)
        try:
            for w in sorted(self.v.smoke):
                self.wave(w, [(j, kind, 'smoke', range(4)) for j in range(3) for kind in ('null', 'u')])
            assert self.counts['nulls'] == self.counts['proposals'] == 48 and len(self.files) == 96
            self.report(SMOKE)
            if smoke_only:
                return
            for (w, j), slots in sorted(self.v.selected.items()):
                self.wave(w, [(j, 'null', 'suffix', slots)])
            assert self.counts['suffixes'] == sum(map(len, self.v.selected.values())) == 45
            assert set(self.files) == {str(p) for p in CACHE.glob('*.json')}
            self.report(REPORT)
        finally:
            if self.sim is not None:
                self.sim.close()


if __name__ == '__main__':
    assert __debug__ and Path.cwd() == ROOT
    assert len(set(sys.argv[1:])) == len(sys.argv[1:]) and set(sys.argv[1:]) <= {'--smoke', '--readonly'}
    Audit('--readonly' in sys.argv).run('--smoke' in sys.argv)
