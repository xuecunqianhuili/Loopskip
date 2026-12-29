"""R24 B1 backend with two CUDA graphs per prediction. No learned path selection."""
import hashlib
import os
from pathlib import Path
import sys
import threading
import time
import torch

from base19 import check, model, sig, sha
import policy13 as p
import paths19 as old
from service19 import harness, DEFAULT_PROMPT
from paths24 import ALL, SPECS, slots, PHYSICAL

torch.set_num_threads(1)
DOMAIN = 'robocasa_gr1'
WEIGHTS = model(DOMAIN)
EXPECTED = Path('/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E')
check(WEIGHTS['checkpoint'] == str(EXPECTED/'policy.pt') and
      WEIGHTS['stats'] == str(EXPECTED/'dataset_stats.json') and
      (WEIGHTS['checkpoint_sha256'], WEIGHTS['stats_sha256']) == p.SPECS['gr1'][3:], 'R24 checkpoint path or digest')
check(PHYSICAL == old.PHYS, 'physical mapping')
for _route in ALL:
    # R19A uses (1,4) as step IDs for explicit traversal. Neither ID selects Ka.
    check(old.SLOTS.setdefault(_route, slots(_route)) == slots(_route), 'conflicting slot table')
    check(old.SCHEDULE.setdefault(_route, (1, 4)) == (1, 4), 'conflicting schedule')
check(old.SLOTS['P'] == old.SLOTS['P42'] and old.SLOTS['B'] == old.SLOTS['BS2-42'], 'R19A masks')


def fixed_noise():
    return torch.randn((1,32,29), generator=torch.Generator(device='cpu').manual_seed(42),
                       dtype=torch.float32)


def prefill(net, sample):
    context, mask, keys, values, att = net.prefill(sample)
    check(len(keys) == len(values) == 30 and context.shape == (1,129,4096), 'visual depth or context')
    return (keys, values, att), net.conditioning(net.student_action, context, mask)


def visual_capture(net, sample):
    audit = old.Audit(net, 'P42')
    audit.events = {old.code(old.LoopMoT._build_expert_attention_io): audit.visual,
                    old.code(old.LoopMoT.prefill_video_cache_tensor): audit.prefill}
    previous = sys.getprofile()
    try:
        sys.setprofile(audit.observe)
        cache, condition = prefill(net, sample)
        check(audit.prefills == 1 and len(audit.vis) == 30 and
              all(cache[0][i] is k and cache[1][i] is v for i,(k,v) in enumerate(audit.vis)),
              'visual K/V identity')
        return cache, condition
    finally:
        sys.setprofile(previous)
        audit.events.clear()


def action_capture(net, route, cache, condition, noise, actual):
    # The profile is installed at CUDA graph construction only.
    block, velocity = old.code(old.elastic._block), old.code(old.Traversal.velocity)
    reads, inputs = [[], []], []
    step = 0
    def observe(frame, event, value):
        nonlocal step
        if event != 'return' or value is None:
            return
        if frame.f_code is block:
            f = frame.f_locals
            s, pidx = f['slot'], f['index']
            check(step < 2 and pidx == PHYSICAL[s] and f['block'] is net.student_action.blocks[pidx],
                  (route, step, s, 'physical id'))
            check(f['keys'][s] is cache[0][s] and f['values'][s] is cache[1][s] and f['mask'] is cache[2],
                  (route, step, s, 'visual key/value binding'))
            check(f['k'] is condition[2][pidx][0] and f['v'] is condition[2][pidx][1],
                  (route, step, s, 'text key/value binding'))
            reads[step].append([s, pidx])
        elif frame.f_code is velocity:
            f = frame.f_locals
            check(f['loops'] == (1,4)[step] and f['d'] == .5, (route, step, 'Euler'))
            inputs.append(f['z'])
            step += 1

    times, deltas = net.parent.infer_action_scheduler.build_inference_schedule(
        2, noise.device, noise.dtype, shift_override=1.)
    runner = old.Traversal(net, route)
    z = noise
    result = []
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        for i, k in enumerate(old.SCHEDULE[route]):
            v = runner.velocity(z, (times[i]/1000).expand(1), condition, cache,
                                loops=k, d=.5, native_timestep=times[i].expand(1))
            z = z + v * deltas[i]
            result.extend([v, z])
    finally:
        sys.setprofile(previous)
    check(step == 2 and inputs[0] is noise and inputs[1] is result[1], (route,'solver input'))
    check(reads == SPECS[route]['reads'], (route,'actual reads',reads))
    actual[:] = reads
    return tuple(result), times, deltas


class Graph:
    def __init__(self, fn):
        self.count = 0
        self.graph = torch.cuda.CUDAGraph()
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(2):
                fn()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.out = fn()

    def run(self):
        self.graph.replay()
        self.count += 1
        return self.out


def package(base, out):
    chunk = base.normalizer['action'].backward(out.float().cpu())[0].numpy()
    return chunk, p.package('gr1', chunk)


class Service:
    def __init__(self, encode_fn):
        check(callable(encode_fn), 'supply the R24 T5 client')
        check(torch.cuda.device_count() == 1 and
              'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == os.environ['CUDA_VISIBLE_DEVICES'],
              'one UUID per B1 service')
        self.encode_fn = encode_fn
        self.ep = p.StaticPolicy('gr1', Path(WEIGHTS['checkpoint']), Path(WEIGHTS['stats']))
        self.base = self.ep.base
        self.net = self.base.model
        old.verify_net(self.net, DOMAIN)
        check(all(w.is_cuda and w.dtype == (torch.bfloat16 if name.startswith('parent.vae.') else torch.float32)
                  for name,w in self.net.named_parameters()), 'E or VAE precision / placement')
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.noise = old.describe(fixed_noise())['sha256']
        self.graphs = {}
        self.reads = {}
        self.graph_ids = {}
        self.pending = threading.local()
        self.server = harness.NativeB1(self.dispatch)
        self.admitted = False
        self.harness_sig = harness.provenance()['signature']
        self.pid = os.getpid()
        self.birth = Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]

    def encode(self, text):
        prompt = DEFAULT_PROMPT.format(task=text)
        pair, token = self.encode_fn(prompt)
        check(token['prompt_sha256'] == hashlib.sha256(prompt.encode()).hexdigest(), 'T5 wrong prompt')
        return pair, token

    def load(self, obs, text, pair):
        image, state = p.prepare('gr1', obs, text, self.ep.device)
        proprio = self.base.normalizer['state'].forward(torch.as_tensor(state))
        z = fixed_noise().cuda()
        ctx, mask = pair
        check(ctx.shape == (128,4096) and ctx.dtype == torch.bfloat16 and
              mask.shape == (128,) and mask.dtype == torch.bool and mask.any(), 'T5 layout')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            latents = self.net.parent.encode_image(image.unsqueeze(0).to('cuda', torch.float32))
        sample = dict(first_frame_latents=latents, proprio=proprio.reshape(1,1,29).cuda(),
                      context=ctx[None].to('cuda', torch.float32), context_mask=mask[None].to('cuda',torch.bool))
        if not hasattr(self, 's'):
            check(not self.admitted, 'online graph construction')
            self.s, self.z = sample, z
            self.visual = Graph(lambda: visual_capture(self.net, self.s))
        else:
            for k, tensor in sample.items():
                check(tensor.shape == self.s[k].shape and tensor.dtype == self.s[k].dtype, ('ABI',k))
                self.s[k].copy_(tensor)
            self.z.copy_(z)
        self.cache, self.cond = self.visual.run()
        return image, state

    def capture(self, route):
        check(not self.admitted and route in ALL and route not in self.graphs, ('invalid capture',route))
        reads = self.reads[route] = []
        graph = Graph(lambda: action_capture(self.net, route, self.cache, self.cond, self.z, reads))
        self.graphs[route] = graph
        return graph.run()

    @torch.inference_mode()
    def dispatch(self, route, obs, text, *, timed=False):
        started = time.perf_counter()
        check(not timed and self.admitted, 'closed loop only')
        pair, token, ready = self.pending.packet
        del self.pending.packet
        with torch.cuda.stream(self.stream):
            pre = self.visual.count
            before = {r: graph.count for r, graph in self.graphs.items()}
            image, state = self.load(obs, text, pair)
            graph = self.graphs[route]
            (v0, z1, v1, z2), _, _ = graph.run()
            check(self.visual.count == pre+1 and
                  all(g.count == before[r] + int(route == r) for r,g in self.graphs.items()),
                  'extra or missing graph execution')
            chunk, command = package(self.base, z2)
            spec = SPECS[route]
            check(self.reads[route] == spec['reads'] and graph.identity == self.graph_ids[route],
                  'graph binding')
            check(old.describe(self.z)['sha256'] == self.noise, 'initial noise mismatch')
            meta = dict(route=route, slots=spec['slots'], physical=spec['physical'], depths=spec['depths'],
                        core_calls=spec['core_calls'], calls=spec['calls'], budget=spec['calls'],
                        prefills=1, visual_replays=1, t5_calls=1, graph_replays=1, action_executions=1,
                        graph_id=graph.identity, execution='cuda_graph', noise=self.noise,
                        B=1, remote_text=token, image=old.describe(image), state=old.describe(state),
                        chunk=old.describe(chunk), action=old.command(command), pid=self.pid, birth=self.birth,
                        request_id=f'{self.pid}-{self.birth}-{self.visual.count}',
                        replay_index=graph.count, harness=self.harness_sig, queue_s=started-ready)
        meta['service_s'] = time.perf_counter()-started
        return command, meta

    def predict(self, route, obs, text, *, episode_id=None):
        check(self.admitted and route in ALL, 'unverified R24 prediction')
        start = time.perf_counter()
        pair, token = self.encode(text)
        ready = time.perf_counter()
        self.pending.packet = pair, token, ready
        ident = str(threading.get_ident())
        episode = str(episode_id if episode_id is not None else 'R24-'+route)
        session = getattr(self.pending, 'session', None)
        if session is None or self.pending.episode != episode:
            session = self.pending.session = self.server.session(ident, episode)
            self.pending.episode = episode
        n = session.step
        try:
            cmd, meta = session.predict(route, obs, text)
            check(session.step == n+1 and not hasattr(self.pending, 'packet'), 'singleton harness prediction')
        finally:
            if hasattr(self.pending, 'packet'):
                del self.pending.packet
        meta.update(session_id=ident, episode_id=episode, harness_step=n,
                    seconds=time.perf_counter()-start, prepare_text_s=ready-start)
        return cmd, meta
