"""GR1 B1 executor. The R20 implementation owns the visual prefill, Gate and native solver.
The only change in the action graph is the pair of original-slot lists.
"""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
import threading
import time
import weakref

import torch

from base19 import check, read, sha, sig
from budget22 import Budget, BUDGETS, PARENT, E_SHA
import model20 as old
from model20 import PATHS, paths, controls

ROOT = Path(__file__).resolve().parents[1]
R20 = ROOT.parent / 'R20'
ROUTER = R20 / 'weights/router.pt'
FULL = frozenset(range(1, 7))
HEAD = [0, 1, 2]


def slots(i):
    """ IDs 0..20 are Standard with the R20 gate already applied. """
    check(type(i) is int and 0 <= i <= 60, 'unknown variant')
    if i <= 20:
        return old.slots(i)
    fast = i <= 40
    u = PATHS[i - (20 if fast else 40)]
    a = () if fast else u
    b = sorted(FULL.difference(u)) if fast else sorted(FULL)
    return [HEAD + [x + 2 for x in a] + list(range(21, 30)),
            HEAD + [x + 2 for x in b] + list(range(9, 30))]


# paths19.Traversal consumes this per-process table. The old entries remain unchanged.
for _i in range(61):
    check(paths.SLOTS.setdefault(_i, slots(_i)) == slots(_i), 'original-slot conflict')
    check(paths.SCHEDULE.setdefault(_i, (1, 4)) == (1, 4), 'solver conflict')
check(len({sig(slots(i)) for i in range(61)}) == 61, 'duplicate plan')


def pins():
    deployment = R20 / 'plans/deployment.json'
    check(sha(deployment) == 'e80fcd0323a1b8331a893c421203865a4f54483572eb2d6e32a8bf2ea7fad80c',
          'R20 deployment')
    d = read(deployment)
    check(sha(ROUTER) == d['router_sha256'] == PARENT and not d['test'], 'R20 final Gate')
    check(old.E == d['protocol']['weight'] and old.E['checkpoint_sha256'] == E_SHA, 'GR1 E')
    check([list(k) for k in PATHS] == d['protocol']['paths'] and d['threshold'] == 0., 'proposal order')
    check(sha(old.__file__) == '50b6dd82285dd7b04cc7c2b0881d072809ba77114fc6664298236ac8033c7514',
          'model20 source')
    for path, digest in d['protocol']['sources'].items():
        check(sha(path) == digest, path)
    return dict(E=E_SHA, router=PARENT, deployment=sha(deployment), model20=sha(old.__file__),
                paths19=sha(paths.__file__), service19=sha(old.native.__file__),
                harness=old.native.harness.provenance()['signature'])


def select(request, u, g, adaptive=None):
    check(1 <= u <= 20 and math.isfinite(g), 'invalid frozen router decision')
    if type(request) is int:
        if request in (0, 1):
            return request
        if request == -2:
            return u
        check(request == -1, 'unsupported fixed request')
        budget = 42
    elif request in ('F', 'S'):
        budget = 39 if request == 'F' else 45
    else:
        check(adaptive in BUDGETS, 'dynamic route requires sealed heads')
        if request == 'Adaptive':
            budget = adaptive
        else:
            check(isinstance(request, tuple) and len(request) == 2 and request[0] == 'Shuffle',
                  'bad dynamic request')
            budget = request[1]
            check(budget in BUDGETS, 'invalid Shuffle draw')
    return {39: u + 20, 42: u if g > 0 else 0, 45: u + 40}[budget]


@contextmanager
def observe(handler):
    prev = sys.getprofile()
    try:
        sys.setprofile(handler)
        yield
    finally:
        sys.setprofile(prev)


def traced_prefill(net, sample):
    """Inspect actual layer and video-cache identity at capture, using the R19A observer."""
    trace = paths.Audit(net, 'P42')
    trace.events = {paths.code(paths.LoopMoT._build_expert_attention_io): trace.visual,
                    paths.code(paths.LoopMoT.prefill_video_cache_tensor): trace.prefill}
    try:
        with observe(trace.observe):
            cache, cond, x = old.prefill(net, sample)
        check(trace.prefills == 1 and len(trace.vis) == 30, 'visual prefill count')
        check(all(cache[0][i] is k and cache[1][i] is v for i, (k, v) in enumerate(trace.vis)),
              'visual K/V binding')
        return cache, cond, x
    finally:
        trace.events.clear()


def traced_action(net, route, cache, cond, noise, reads):
    """Trace only graph construction (or the independent CPU diagnosis), never a live request."""
    block = paths.code(paths.elastic._block)
    velocity = paths.code(paths.Traversal.velocity)
    step = 0
    reads[:] = [[], []]

    def inspect(frame, event, result):
        nonlocal step
        if event != 'return' or result is None:
            return
        if frame.f_code is block:
            f = frame.f_locals
            s, p = f['slot'], f['index']
            check(step < 2 and p == paths.PHYS[s] and f['block'] is net.student_action.blocks[p],
                  'wrong physical block')
            check(f['keys'][s] is cache[0][s] and f['values'][s] is cache[1][s]
                  and f['mask'] is cache[2], 'wrong visual cache')
            check(f['k'] is cond[2][p][0] and f['v'] is cond[2][p][1], 'wrong text cache')
            reads[step].append([s, p])
        elif frame.f_code is velocity:
            f = frame.f_locals
            check(step < 2 and f['loops'] == (1, 4)[step] and f['d'] == .5, 'solver')
            step += 1

    with observe(inspect):
        result = old.act(net, route, cache, cond, noise)
    expected = [[[s, paths.PHYS[s]] for s in row] for row in slots(route)]
    check(step == 2 and reads == expected, 'actual action traversal')
    return result


class Graph(old.Graph):
    count = 0
    kind = 'cuda_graph'

    def run(self):
        out = super().run()
        self.count += 1
        return out


class _ObservedKV:
    """Record indices actually consumed by elastic._block without changing a tensor."""
    def __init__(self, source):
        self.source = source
        self.reads = []

    def __getitem__(self, i):
        self.reads.append(i)
        return self.source[i]


class Eager:
    """Use only the request-local prefill. Fresh views check actual video and text lookups."""
    kind = 'eager'
    count = 0

    def __init__(self, engine, route, reads):
        self.engine = weakref.proxy(engine)
        self.route = route
        self.reads = reads
        self.virtual = sum(slots(route), [])
        self.physical = [paths.PHYS[i] for i in self.virtual]

    def run(self):
        e = self.engine
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=e.z.is_cuda):
            if self.count == 0:
                check(not e.admitted, 'unverified eager traversal')
                result = traced_action(e.net, self.route, e.cache, e.cond, e.z, self.reads)
            else:
                keys, values = (_ObservedKV(q) for q in e.cache[:2])
                text = _ObservedKV(e.cond[2])
                cache = keys, values, e.cache[2]
                cond = e.cond[0], e.cond[1], text
                result = old.act(e.net, self.route, cache, cond, e.z)
                check(keys.reads == values.reads == self.virtual and text.reads == self.physical,
                      'online original-slot or physical K/V mismatch')
        self.out = result
        self.count += 1
        return result


class Engine(old.Engine):
    """A separate R22 encoder transport is required unless a private T5 is resident."""
    def __init__(self, weight=None, local=False, encode_fn=None, compact=True):
        self.pins = pins()
        check(type(compact) is bool, 'execution mode')
        self.compact = compact
        check(bool(local) != bool(encode_fn), 'supply exactly one private R22 T5 source')
        self.encode_fn = encode_fn
        self.encode_lock = threading.Lock()
        self.budget = None if weight is None else Budget(weight)
        self.reads = {}
        self.admitted = False
        super().__init__(ROUTER, local=local)
        check(all(p.dtype == (torch.bfloat16 if name.startswith('parent.vae.') else torch.float32)
                  for name, p in self.net.named_parameters()), 'E and VAE storage precision')

    def encode(self, text):
        if self.local:
            with self.encode_lock:
                return super().encode(text)
        return self.encode_fn(old.DEFAULT_PROMPT.format(task=text))

    def load(self, obs, text, pair):
        sample, z, image, state = old.make_input(self.base, obs, text, pair)
        if not hasattr(self, 's'):
            check(not self.admitted, 'unexpected online capture')
            self.s, self.z = sample, z
            self.visual = Graph(lambda: traced_prefill(self.net, self.s))
        else:
            for k, tensor in sample.items():
                self.s[k].copy_(tensor)
            self.z.copy_(z)
        self.cache, self.cond, self.x = self.visual.run()
        return image, state

    @torch.inference_mode()
    def prepare(self, obs, text, scene=None, allpaths=True):
        """Engineering observations only. Exercise all static references before serving."""
        from checkmodel22 import certify
        check(allpaths and not self.admitted and not self.graphs, 'fresh all-path capture required')
        try:
            return certify(self, obs, text, scene)
        except BaseException:
            self.admitted = False
            raise

    def capture(self, route):
        check(not self.admitted and route not in self.graphs, 'capture after admission')
        reads = self.reads[route] = []
        if self.compact and route != 0:
            graph = Eager(self, route, reads)
        else:
            graph = Graph(lambda: traced_action(self.net, route, self.cache, self.cond, self.z, reads))
        self.graphs[route] = graph
        return graph.run()

    @torch.inference_mode()
    def dispatch(self, request, obs, text, *, timed=False):
        pair, token = self.pending.pair
        del self.pending.pair
        with torch.cuda.stream(self.stream):
            before = self.visual.count
            image, state = self.load(obs, text, pair)
            x = self.x.cpu()
            d = self.router.details(x)
            u, g = int(d['u'].item()), float(d['gate'].item())
            r42 = int(d['route'].item())
            check(r42 == (u if g > 0 else 0), 'Gate drift')
            adaptive = None
            scores = {}
            if self.budget is not None and (request == 'Adaptive' or isinstance(request, tuple)):
                q39, q42, q45, choice = self.budget.score(d['h'], d['gate'])
                adaptive = int(choice.item())
                if not timed:
                    scores = dict(q39=q39.item(), q42=q42.item(), q45=q45.item(), eta=self.budget.eta)
            route = select(request, u, g, adaptive)
            graph = self.graphs[route]
            calls = graph.count
            result = graph.run()
            check(self.visual.count == before + 1 and graph.count == calls + 1, 'execution count')
            chunk, command = old.cmd(self.base, result[-1])
            if timed:
                return command, {}
            reads = self.reads[route]
            original = [[slot for slot, _ in row] for row in reads]
            physical = [[p for _, p in row] for row in reads]
            depths = list(map(len, reads))
            budget = sum(depths)
            check(original == slots(route) and budget in BUDGETS, 'stale capture')
            noise = paths.describe(self.z)['sha256']
            check(noise == self.noise, 'noise reset')
            info = {k: v[0].tolist() for k, v in d.items() if k != 'route'}
            info.update(route=route, U=list(PATHS[u]), g=g, r42=r42, adaptive=adaptive, **scores,
                        slots=original, physical=physical, depths=depths, budget=budget,
                        calls=budget, physical_calls=budget, prefills=self.visual.count - before,
                        action_executions=graph.count - calls, execution=graph.kind,
                        graph_replays=int(graph.kind == 'cuda_graph'), eager_calls=int(graph.kind == 'eager'),
                        visual_replays=self.visual.count - before, features=paths.describe(x), noise=noise,
                        action=paths.command(command), chunk=paths.describe(chunk),
                        image=paths.describe(image), state=paths.describe(state),
                        t5_calls=1, remote_text=token)
            if request in (-2, 'F', 'S'):
                info['x'] = x[0].tolist()
            return command, info

    def predict(self, route, obs, text, timed=False):
        check(self.admitted, 'R22 graphs not prepared')
        start = time.perf_counter()
        self.pending.pair = self.encode(text)
        ready = time.perf_counter()
        try:
            cmd, info = self.server.predict(route, obs, text, timed=timed,
                                            session_id=str(threading.get_ident()), episode_id='R22')
        finally:
            if hasattr(self.pending, 'pair'):
                del self.pending.pair
        if not timed:
            info.update(seconds=time.perf_counter() - start, prepare_text_s=ready - start)
        return cmd, info
