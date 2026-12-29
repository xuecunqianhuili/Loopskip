"""Checks for the private R22 model server. No formal trajectories are loaded."""
from collections import Counter
import itertools

import torch

from base19 import check, sha, read, sig
from model22 import PATHS, R20, ROUTER, controls, old, paths, slots, select, pins

NAMES = ['velocity_0', 'update_0', 'velocity_1', 'update_1']


def physical(slot):
    if slot < 3:
        return slot
    return slot - 18 if slot >= 27 else 3 + (slot - 3) % 6


def enumerate_paths():
    """Generate oracle tables using set operations on the R20 masks."""
    check([()] + list(itertools.combinations(range(1, 7), 3)) == PATHS, 'order')
    check([physical(i) for i in range(30)] == paths.PHYS, 'physical schedule')
    rows = []
    for route in range(61):
        u = (route - 1) % 20 + 1 if route else 0
        delta = 0 if route <= 20 else (-1 if route <= 40 else 1)
        full = paths.SLOTS['P42']
        split = old.slots(u)
        op = set.intersection if delta == -1 else set.union
        ref = [sorted(op(set(a), set(b))) for a, b in zip(full, split)] if delta else split
        check(ref == slots(route) == paths.SLOTS[route], 'slot table')
        depths = list(map(len, ref))
        check(depths == ([12, 27] if delta < 0 else [15, 30] if delta > 0 else
                         [15, 27] if u else [12, 30]), 'step depths')
        reads = [[[s, physical(s)] for s in x] for x in ref]
        counts = Counter(physical(s) for x in ref for s in x)
        expected = [2] * 3 + [5 + delta * (j in PATHS[u]) for j in range(1, 7)] + [2] * 3
        check([counts[j] for j in range(12)] == expected, 'physical counts')
        rows.append(dict(route=route, triple=list(PATHS[u]), reads=reads, counts=expected,
                         depths=depths, budget=sum(depths)))
    check(len({sig(r['reads']) for r in rows}) == 61 and
          Counter(r['budget'] for r in rows) == {39: 20, 42: 21, 45: 20}, 'non-unique plans')
    return rows


def independent(net, cache, cond, noise, reads):
    """Eager reference using a physical table, independent of Traversal and its schedule."""
    mot = net.student
    expert = mot.mixtures['action']
    times, deltas = net.parent.infer_action_scheduler.build_inference_schedule(
        2, noise.device, noise.dtype, shift_override=1.)
    check(deltas.tolist() == [-.5, -.5], 'native Euler schedule')
    z = noise
    result = []
    for i, row in enumerate(reads):
        te = expert.time_embedding(paths.elastic.sinusoidal_embedding_1d(expert.freq_dim, times[i:i+1]))
        mod = expert.time_projection(te).reshape(1, 6, expert.hidden_dim)
        mod = mod + net.step_condition(times.new_full((1,), .5))
        x = expert.action_encoder(z)
        freqs = expert.get_freqs(32)
        for s, p in row:
            x = paths.elastic._block(mot, p, s, x, freqs, mod, cond[1],
                                     cache[0], cache[1], cache[2], cond[2])
        vel = expert.post(x)
        z = z + vel * deltas[i]
        result.extend([vel, z])
    return result


def action_summary(base, scene, result):
    chunk, cmd = old.cmd(base, result[-1])
    proof = dict(steps=[paths.describe(v) for v in result], output=paths.describe(result[-1]),
                 command=paths.command(cmd), chunk=paths.describe(chunk))
    if scene is not None:
        proof['controls'] = paths.describe(controls('gr1', cmd, scene))
    return proof


def per_path(base, sample, cache, cond, noise, scene, i, reads, result, spec):
    net = base.model
    check(reads == spec['reads'], 'incorrect actual slot or physical trace')
    current = action_summary(base, scene, result)
    if i <= 20:
        ref = old.act(net, i, cache, cond, noise)
        reference = 'R20'
    else:
        ref = independent(net, cache, cond, noise, spec['reads'])
        reference = 'static physical reference'
    check(current == action_summary(base, scene, ref), ('reference mismatch', i))
    proof = dict(current, reads=reads, counts=spec['counts'], budget=spec['budget'], reference=reference)
    if i in (0, 1):
        case = ('P42', 'BS2-42')[i]
        audit = paths.Audit(net, case)
        audit.run(lambda: paths.solve(net, case, sample, noise, mode='explicit'))
        ref = [audit.t[k] for k in NAMES]
        check(current == action_summary(base, scene, ref), 'R19A native/explicit action mismatch')
        check(audit.reads == reads and audit.t['deltas'].tolist() == [-.5, -.5], 'R19A native reads')
        proof['R19A'] = dict(zip(NAMES, current['steps']))
    return proof


def historical(proof):
    """Compare against previous independent R20 engineering process at its exact first frame."""
    old_file = R20 / 'checks/engineering_ref.json'
    reload_file = R20 / 'checks/reload_ref.json'
    check(sha(old_file) == '778efb19199b3c23e9ee3b178ac97ab00b51a66ffee8bbea5a994f4ee7873939'
          and sha(reload_file) == '4619d3bdf35b38b1f27b5558c3fd17a259c59918a79de48a665d7d6afc86f4ab',
          'engineering evidence changed')
    core = read(old_file)
    if proof['scene'] != core['scene']:
        return None
    prev = read(reload_file)
    for key in ('features', 'image', 'state', 'noise'):
        check(proof[key] == prev[key] == core[key], 'R20 engineering input ' + key)
    check(proof['router'] == prev['router'], 'R20 features, scores, hidden state or Gate mismatch')
    check(set(core['paths']) == set(prev['paths']) == {str(i) for i in range(21)}, 'R20 paths')
    for i, path in prev['paths'].items():
        check(path == core['paths'][i] and path == {k: proof['paths'][i][k] for k in path},
              'R20 engineering reference ' + i)
    chosen = proof['paths'][str(prev['router']['route'][0])]
    check(prev['steps'] == chosen['steps'] and prev['controls'] == chosen['controls']
          and prev['deployed'] == {k: chosen[k] for k in prev['deployed']}, 'R20 forced 42')
    return dict(engineering=sha(old_file), reload=sha(reload_file))


def check_dispatch(engine, obs, text, scene, proof):
    u, g = proof['router']['u'][0], proof['router']['gate'][0]
    r42 = u if g > 0 else 0
    tests = [(0, 0), (1, 1), (-2, u), (-1, r42), ('F', u + 20), ('S', u + 40), (-1, r42)]
    dynamic = None
    if engine.budget is not None:
        h = torch.tensor(proof['router']['h'], dtype=torch.float32)
        gate = torch.tensor([g], dtype=torch.float32)
        f, r, s, choice = engine.budget.score(h, gate)
        dynamic = dict(q39=f.item(), q42=r.item(), q45=s.item(), adaptive=choice.item(), eta=engine.budget.eta)
        cases = {39: u + 20, 42: r42, 45: u + 40}
        tests += [('Adaptive', cases[choice.item()])] + [(('Shuffle', b), i) for b, i in cases.items()]
    out = []
    for request, target in tests:
        before = [graph.count for graph in engine.graphs.values()]
        cmd, m = engine.predict(request, obs, text)
        diffs = [graph.count - n for graph, n in zip(engine.graphs.values(), before)]
        check(diffs == [int(i == target) for i in range(61)], 'unselected action execution')
        p = proof['paths'][str(target)]
        check(m['route'] == target and m['calls'] == m['budget'] == p['budget'], 'wrong path replay')
        eager = int(engine.compact and target != 0)
        check(m['prefills'] == m['visual_replays'] == m['action_executions'] == m['t5_calls'] == 1,
              'multiple executions')
        check(m['eager_calls'] == eager and m['graph_replays'] == 1-eager
              and m['execution'] == ('eager' if eager else 'cuda_graph'), 'wrong execution mode')
        check(m['r42'] == r42 and all(m[k] == v[0] for k, v in proof['router'].items() if k != 'route'),
              'router replay mismatch')
        check(m['features'] == proof['features'] and m['image'] == proof['image'] and
              m['state'] == proof['state'] and m['noise'] == proof['noise']['sha256'], 'input replay')
        check(m['action'] == paths.command(cmd) == p['command'] and m['chunk'] == p['chunk'], 'actions')
        if scene is not None:
            check(paths.describe(controls('gr1', cmd, scene)) == p['controls'], 'controller replay')
        if request == 'Adaptive' or isinstance(request, tuple):
            check(all(m[k] == v for k, v in dynamic.items()), 'heads changed')
        with torch.cuda.stream(engine.stream):
            check([paths.describe(v) for v in engine.graphs[target].out] == p['steps'], 'Euler updates')
        out.append(dict(request=list(request) if isinstance(request, tuple) else request,
                        route=target, calls=p['budget'], prefills=m['prefills'], replay=m['graph_replays'],
                        execution=m['execution'], action_executions=m['action_executions'],
                        eager_calls=m['eager_calls'], visual_replays=m['visual_replays']))
    return dict(tests=out, heads=dynamic)


def certify(engine, obs, text, scene):
    table = enumerate_paths()
    pair, _ = engine.encode(text)
    with torch.cuda.stream(engine.stream):
        image, state = engine.load(obs, text, pair)
        check(engine.x.shape == (1, 7197) and engine.visual.count == 1, 'visual ABI')
        proof = dict(pins=engine.pins, compact=engine.compact, scene=sig(scene),
                     image=paths.describe(image), state=paths.describe(state),
                     noise=paths.describe(engine.z), features=paths.describe(engine.x), paths={})
        check(proof['noise']['sha256'] == engine.noise, 'noise')
        router = engine.router.details(engine.x.cpu())
        proof['router'] = {k: v.tolist() for k, v in router.items()}
        # Separate R20 eager prefill for equality tests. No regular request enters this function.
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            cache, cond, features = old.prefill(engine.net, engine.s)
        ref = old.load_router(ROUTER).details(features.cpu())
        check(proof['features'] == paths.describe(features) and
              proof['router'] == {k: v.tolist() for k, v in ref.items()}, 'R20 eager router')
        kv = [[paths.describe(v)['sha256'] for v in layer] for layer in engine.cache[:2]]
        check(kv == [[paths.describe(v)['sha256'] for v in layer] for layer in cache[:2]], 'video K/V')
        proof['visual'] = dict(physical=paths.PHYS, keys=kv[0], values=kv[1], prefills=1)
        for i in range(61):
            result = engine.capture(i)
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                proof['paths'][str(i)] = per_path(engine.base, engine.s, cache, cond, engine.z, scene, i,
                                                 engine.reads[i], result, table[i])
        # Re-run each tested plan once using its ordinary runtime operator, in reverse
        # order. Only the isolated engineering frame enters this all-plan check.
        for i in reversed(range(61)):
            runner = engine.graphs[i]
            check(runner.count == 1, 'startup execution counter')
            replay = action_summary(engine.base, scene, runner.run())
            refpath = proof['paths'][str(i)]
            check(replay == {k: refpath[k] for k in replay}, 'online action ABI')
            check(runner.kind == ('eager' if i and engine.compact else 'cuda_graph')
                  and runner.count == 2, 'online engine counter')
            refpath['execution'] = runner.kind
        proof['online_checks'] = dict(Counter(g.kind for g in engine.graphs.values()))
        engine.stream.synchronize()
    proof['R20_engineering'] = historical(proof)
    engine.admitted = True
    proof['dispatch'] = check_dispatch(engine, obs, text, scene, proof)
    proof['status'] = 'PASS'
    print('R22 engine PASS', len(engine.graphs), sig(proof),
          'peak MiB', torch.cuda.max_memory_reserved() // 2**20, flush=True)
    return proof


def cpu():
    from common22 import put
    specs = enumerate_paths()
    proposals = torch.zeros(20, 20, dtype=torch.float32)
    for i in range(20):
        proposals[i, i:] = 1
    ids, _, _ = old.router20.propose(proposals)
    check(ids.tolist() == list(range(1, 21)), 'first-on-ties rule')
    for u in ids.tolist():
        for g in (-1., -0., 0., 1.):
            for b in (39, 42, 45):
                want = {39: u + 20, 42: u if g > 0 else 0, 45: u + 40}
                check(select('Adaptive', u, g, b) == want[b], 'adaptive')
                for draw in want:
                    check(select(('Shuffle', draw), u, g, b) == want[draw], 'shuffle')
                check(select('F', u, g) == want[39] and select('S', u, g) == want[45]
                      and select(-1, u, g) == want[42] and select(-2, u, g) == u, 'forced modes')
    for value in (float('nan'), float('inf'), float('-inf')):
        try:
            select('F', 1, value)
        except ValueError:
            continue
        raise AssertionError('accepted invalid Gate')
    router = old.load_router(ROUTER)
    original = read(R20 / 'checks/reload_ref.json')
    h = torch.tensor(original['router']['h'], dtype=torch.float32)
    check(router.gate[2](h)[:, 0].tolist() == original['router']['gate'], 'sealed Gate')
    check(paths.describe(old.fixed_noise()) == original['noise'], 'B1 noise')
    doc = dict(status='PASS', scope='CPU table and router checks only', gpu_admission=False, pins=pins(),
               plans=specs, noise=original['noise'], masks_sha256=sig(specs))
    put('checks/model_plans.json', doc, True)
    print('PASS', len(specs), doc['masks_sha256'])


if __name__ == '__main__':
    cpu()
