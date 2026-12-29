"""Engineering admission for R24. All cross-path runs here use one non-scored input."""
from pathlib import Path
import torch
from base19 import check, read, sha, sig
from worker import native as controls
import service24 as svc
from service24 import old, harness, WEIGHTS
from paths24 import ALL, PHYSICAL, SPECS, SLOTS, ORACLE, slots

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('velocity_0','update_0','velocity_1','update_1')
R22 = ROOT.parent/'R22/checks/model-collect.json'
R20 = ROOT.parent/'R20/checks/engineering_ref.json'
R22_SHA = 'c39a33c947ff67020147107d0291476d5f8791e4f9b2d3f98f9b315d32118e0d'
R20_SHA = '778efb19199b3c23e9ee3b178ac97ab00b51a66ffee8bbea5a994f4ee7873939'
REF_CODES = {'P': '0', 'B': '1', 'S': '41', 'F': '21'}


def verify_headers():
    check(sha(R20) == R20_SHA and sha(R22) == R22_SHA, 'engineering reference changed')
    r20, r22 = read(R20), read(R22)
    protocol = read(ROOT/'plans/protocol.json')
    check(protocol['slots'] == SLOTS and protocol['weight'] == WEIGHTS and
          all(protocol[k] is False for k in ('selector','gate','budget_head')), 'R24 frozen configuration')
    h = harness.provenance()
    check(h == protocol['harness'] and h['signature'] == r22['pins']['harness'] and
          h['commit'] == 'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8', 'harness version')
    check(sha(old.__file__) == r22['pins']['paths19'], 'R19A traversal')
    check(r22['status'] == 'PASS' and r22['R20_engineering']['engineering'] == R20_SHA,
          'R22 historical engineering')
    for name, code in REF_CODES.items():
        check(SPECS[name]['reads'] == r22['paths'][code]['reads'], ('R22 mask', name, code))
    return r20, r22, dict(harness=h, weight=WEIGHTS, protocol=sha(ROOT/'plans/protocol.json'),
                          R20_engineering=R20_SHA, R22_engineering=R22_SHA,
                          code={k:sha(ROOT/'src'/f'{k}24.py') for k in ('paths','service','engine')},
                          paths19=sha(old.__file__), elastic=sha(old.elastic.__file__))


def explicit(net, cache, condition, noise, route):
    """Literal traversal independent of virtual_schedule, Traversal, and graph capture."""
    expert = net.student.mixtures['action']
    z = noise
    steps = []
    for time, row in zip((1000., 500.), ORACLE[route]):
        t = noise.new_full((1,), time)
        te = expert.time_embedding(old.elastic.sinusoidal_embedding_1d(expert.freq_dim,t))
        mod = expert.time_projection(te).reshape(1,6,expert.hidden_dim) + net.step_condition(t.new_full((1,),.5))
        x = expert.action_encoder(z)
        freqs = expert.get_freqs(32)
        for slot, physical in row:
            x = old.elastic._block(net.student, physical, slot, x, freqs, mod,
                                   condition[1], cache[0], cache[1], cache[2], condition[2])
        vel = expert.post(x)
        z = z + vel * noise.new_full((1,), -.5)[0]
        steps.extend([vel,z])
    return steps


def summary(engine, scene, result):
    chunk, command = svc.package(engine.base, result[-1])
    tensors = [old.describe(v) for v in result]
    return dict(steps=tensors, output=tensors[-1], command=old.command(command),
                controls=old.describe(controls('gr1',command,scene)), chunk=old.describe(chunk))


def match(got, wanted, origin):
    for field, value in wanted.items():
        if field == 'steps':
            for i, k in enumerate(NAMES):
                check(got[field][i] == value[i], (origin, k, got[field][i], value[i]))
        else:
            check(got[field] == value, (origin, field, got[field],value))


def visual(cache):
    keys, values = [[old.describe(t)['sha256'] for t in layer] for layer in cache[:2]]
    return dict(physical=PHYSICAL, keys=keys, values=values, prefills=1)


def certify(engine, route, scene, cache, condition, r20, r22, pins):
    result, times, deltas = engine.capture(route)
    reads = engine.reads[route]
    check(reads == SPECS[route]['reads'], (route,'graph K/V'))
    schedule = dict(times=times.tolist(), deltas=deltas.tolist())
    check(schedule == dict(times=[1000.,500.], deltas=[-.5,-.5]), (route,'Euler schedule',schedule))
    actual = summary(engine, scene, result)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        expected = explicit(engine.net, cache, condition, engine.z, route)
        match(actual, summary(engine, scene, expected), (route,'independent explicit'))
        if route in ('P','B'):
            case = {'P':'P42','B':'BS2-42'}[route]
            ref = old.Audit(engine.net, case)
            ref.run(lambda: old.solve(engine.net, case, engine.s, engine.z, mode='explicit'))
            check(ref.reads == reads, (route, 'R19A traversal'))
            match(actual, summary(engine,scene,[ref.t[k] for k in NAMES]), (route,'R19A'))
            match(dict(actual,reads=reads,R19A=dict(zip(NAMES,actual['steps']))),
                  r20['paths'][REF_CODES[route]], (route,'R20 engineering'))
    ref_code = REF_CODES.get(route)
    if ref_code is not None:
        archived = r22['paths'][ref_code]
        match(archived, actual, (route, 'R22 engineering', ref_code))
    identity = sig(dict(pins=pins, route=route, reads=reads, schedule=schedule, outputs=actual))
    engine.graph_ids[route] = engine.graphs[route].identity = identity
    return dict(SPECS[route], **actual, schedule=schedule, graph_id=identity,
                tensors=dict(zip(NAMES,actual['steps'])), R22_reference=ref_code,
                reference='literal (original visual K/V slot, physical index)', execution='cuda_graph',
                visual_kv_checked=True, step2_input='update_0', budget=SPECS[route]['calls'])


def replay(engine, obs, text, scene, proof):
    # Exercise an actual context reset and route changes through the pinned singleton predictor.
    tests = []
    seen = set()
    for i, route in enumerate(('S','F','D','P','B','S')):
        episode = 'engineering' if i < 5 else 'reset'
        cmd, meta = engine.predict(route, obs, text, episode_id=episode)
        check(meta['harness_step'] == (i if i < 5 else 0), 'reset')
        p = proof['paths'][route]
        check(meta['route'] == route and meta['graph_id'] == p['graph_id'], 'route switch')
        check(meta['image'] == proof['image'] and meta['state'] == proof['state']
              and meta['noise'] == proof['noise']['sha256'], 'request inputs')
        check(meta['action'] == old.command(cmd) == p['command'] and meta['chunk'] == p['chunk']
              and old.describe(controls('gr1',cmd,scene)) == p['controls'], 'control after switch')
        with torch.cuda.stream(engine.stream):
            match(summary(engine,scene,engine.graphs[route].out[0]),
                  {k:p[k] for k in ('steps','output','command','controls','chunk')}, (route,'replay'))
        token = meta['remote_text']
        key = (token['instance'],token['request_id'])
        check(key not in seen and token['output_sha256'] == proof['text_sha256'], 'stale T5')
        seen.add(key)
        tests.append({k:meta[k] for k in ('episode_id','harness_step','route','graph_id','graph_replays',
                                        't5_calls','prefills','replay_index','calls')})
    return tests


class Engine(svc.Service):
    @torch.inference_mode()
    def prepare(self, obs, text, scene):
        check(not self.admitted and not self.graphs, 'fresh service required')
        r20, r22, pins = verify_headers()
        pair, token = self.encode(text)
        with torch.cuda.stream(self.stream):
            image, state = self.load(obs, text, pair)
            proof = dict(scene=sig(scene), image=old.describe(image), state=old.describe(state),
                         noise=old.describe(self.z), text_sha256=token['output_sha256'],
                         visual=visual(self.cache), pins=pins, paths={}, R20_engineering=R20_SHA,
                         selector=False, gate=False, budget_head=False)
            for k in ('scene','image','state','noise'):
                check(proof[k] == r22[k] == r20[k], ('engineering input', k,proof[k],r22[k]))
            check(self.visual.count == 1 and proof['noise']['sha256'] == self.noise, 'input count')
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                cache, condition = svc.prefill(self.net,self.s)
            check(visual(cache) == proof['visual'] == r22['visual'], 'visual K/V divergence')
            for route in ALL:
                proof['paths'][route] = certify(self,route,scene,cache,condition,r20,r22,pins)
            check(len(set(self.graph_ids.values())) == len(ALL), 'graph alias')
            self.stream.synchronize()
        self.admitted = True
        try:
            proof['dispatch'] = replay(self,obs,text,scene,proof)
        except BaseException:
            self.admitted = False
            raise
        proof['status'] = 'PASS'
        print('R24 B1 GPU PASS', sig(proof), 'peak MiB', torch.cuda.max_memory_reserved()//2**20, flush=True)
        return proof


if __name__ == '__main__':
    _, reference, pins = verify_headers()
    check(old.describe(svc.fixed_noise()) == reference['noise'],'CPU noise')
    print('CPU tables, engineering digests, harness and noise verified. GPU admission requires Engine.prepare.',
          sig(pins))
