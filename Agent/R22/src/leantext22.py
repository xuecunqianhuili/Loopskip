"""Optional GR1 B1 text placement. The caller holds the listed UUID locks.

The frozen BF16 vocabulary stays on the host. Each request gathers all its
own rows, then runs the original Wan blocks on one device or two successive
devices. Only single-device operations are captured in each CUDA graph.
"""
import contextlib
import copy
import hashlib
import os
from pathlib import Path
import secrets

from common22 import (D, DEV, E, FRESH, OLD, WAN, check, fingerprint, ident,
                      phase_check, put, read, sha, sig, signed)
import render22
import text22

t = text22.t
MIB = 1 << 20


def _ranges(n):
    check(n in (1, 2), 'one or two devices required')
    if n==1:return [(0,24)]
    first=int(os.environ.get('R22_T5_FIRST','12'))
    check(12<=first<=18,'T5 contiguous split')
    return [(0,first),(first,24)]


def _references(gt, template):
    # The independent instruction digest is sufficient. No scenes or results.
    path = FRESH / 'checks/robocasa_gr1/static_instruction_equivalence.json'
    ref = signed(path)
    check(sig(ref) == gt.STATIC and template == gt.TEMPLATE and ref['weight'] == E
          and ref['entry'] == sha(FRESH / 'src/request19.py')
          and ref['direct_encodes'] == 80, 'R19A static T5 reference')
    refs = {}
    for task, row in zip(ref['texts'], ref['proof'], strict=True):
        prompt = template.format(task=task)
        check(sig(prompt) == row['prompt'] and row['independent'] == row['repeat'],
              'independent T5 reference')
        refs[prompt] = row['independent']
    check(len(refs) == len(ref['proof']) == 40, 'static prompt coverage')
    return refs


def _binding(policy, gt, native_text, wan_encoder):
    plan = read('plans/protocol.json')
    files = [str(Path(m.__file__).resolve()) for m in (policy, gt, t, native_text, wan_encoder)]
    source = fingerprint(files)
    check(all(plan['source'][f] == h for f, h in source.items()) and
          policy.WAN == WAN and t.SOURCE == sha(t.__file__) and gt.ENTRY == sha(gt.__file__),
          'T5 source signature')
    assets = {f: h for f, h in plan['assets'].items()
              if Path(f).is_relative_to(WAN) and Path(f).name != 'Wan2.1_VAE.pth'}
    check(str(WAN / 'models_t5_umt5-xxl-enc-bf16.pth') in assets and
          fingerprint(assets) == assets, 'Wan BF16 assets')
    return dict(source=source, assets=assets, adapter=sha(__file__),
                client=sha(text22.__file__), r20=sha(OLD / 'checks/t5-2.json'),
                static=gt.STATIC, collection=ident())


def _place(net, devices):
    import torch
    check(not net.training and not net.shared_pos and net.pos_embedding is None
          and len(net.blocks) == 24 and net.token_embedding.weight.shape == (256384, 4096),
          'unexpected Wan encoder layout')
    check(all(p.device.type == 'cpu' and p.dtype == torch.bfloat16 and not p.requires_grad
              for p in net.parameters()), 'expected original host BF16 parameters')
    for dev, (lo, hi) in zip(devices, _ranges(len(devices)), strict=True):
        with torch.cuda.device(dev):
            for i in range(lo, hi):
                net.blocks[i].to(device=dev)
            if hi == 24:
                net.norm.to(device=dev)
    sizes = {}
    for p in net.parameters():
        check(p.dtype == torch.bfloat16 and not p.requires_grad, 'T5 parameter drift')
        sizes[p.device] = sizes.get(p.device, 0) + p.numel() * p.element_size()
    check(sizes[torch.device('cpu')] == 2003 * MIB, 'host vocabulary size')
    expected = 368 * MIB + 20480
    check([sizes[d] for d in devices] ==
          [expected*(hi-lo)+8192*(hi==24) for lo,hi in _ranges(len(devices))], 'device layer sizes')
    return {str(k): v for k, v in sizes.items()}


class _Segment:
    def __init__(self, net, device, lo, hi):
        import torch
        self.device, self.lo, self.hi = device, lo, hi
        self.net = net
        self.replays = 0
        with torch.no_grad(), torch.cuda.device(device):
            self.x = torch.zeros((1, 128, 4096), dtype=torch.bfloat16, device=device)
            self.mask = torch.ones((1, 128), dtype=torch.bool, device=device)
            current = torch.cuda.current_stream(device)
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(current)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._body()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.output = self._body()
            current.wait_stream(self.stream)
            check(self.output.shape == self.x.shape and self.output.dtype == self.x.dtype
                  and self.output.device == device, 'T5 segment output')

    def _body(self):
        x = self.net.dropout(self.x) if self.lo == 0 else self.x
        for i in range(self.lo, self.hi):
            x = self.net.blocks[i](x, self.mask, pos_bias=None)
        if self.hi == 24:
            x = self.net.dropout(self.net.norm(x))
        return x

    def run(self, x, mask):
        import torch
        check(x.shape == self.x.shape and x.dtype == self.x.dtype and x.is_contiguous()
              and mask.shape == self.mask.shape and mask.dtype == self.mask.dtype,
              'T5 graph input')
        with torch.cuda.device(self.device):
            self.x.copy_(x)
            self.mask.copy_(mask)
            self.graph.replay()
            self.replays += 1
            if self.hi < 24:
                # Finish the producer before the one inter-device activation copy.
                torch.cuda.current_stream(self.device).synchronize()
            return self.output

    def clear(self):
        import torch
        with torch.no_grad(), torch.cuda.device(self.device):
            self.x.zero_()
            self.mask.zero_()
            self.output.zero_()


class _Forward:
    def __init__(self, net, devices):
        self.net = net
        self.stages = [_Segment(net, dev, lo, hi)
                       for dev, (lo, hi) in zip(devices, _ranges(len(devices)), strict=True)]
        self.calls = 0

    def __call__(self, ids, mask):
        import torch
        check(ids.shape == mask.shape == (1, 128) and ids.dtype == torch.long
              and mask.dtype == torch.bool and ids.device.type == mask.device.type == 'cpu'
              and not torch.is_grad_enabled(), 'fresh CPU tokens required')
        x = self.net.token_embedding(ids)
        for stage in self.stages:
            x = stage.run(x, mask)
        self.calls += 1
        return x


class _Service:
    cache_dir = None

    def __init__(self, native, devices):
        check(native.cache_dir is None and not native.memo, 'dirty T5 encoder')
        self.native = copy.copy(native)
        self.native.memo = self.memo = {}
        self.native.encoder = self.forward = _Forward(native.encoder, devices)

    def __call__(self, prompt):
        check(not self.memo and self.native.cache_dir is None, 'unexpected T5 reuse')
        target = self.forward.calls + 1
        try:
            pair = self.native(prompt)
            check(self.memo[prompt] is pair and self.forward.calls == target
                  and all(s.replays == target for s in self.forward.stages),
                  'expected one B1 vocabulary lookup and one replay per segment')
            return pair
        finally:
            # PromptEncoder has already copied and masked the current output on CPU.
            for stage in self.forward.stages:
                stage.clear()


def _eager(native, prompt):
    # Run WanTextEncoder.forward itself for the independent placement check.
    # The pre-hooks transfer inputs only, including the CPU mask at each block.
    def place(block, args):
        x, mask = args
        device = block.norm1.weight.device
        return x.to(device), mask.to(device)

    with contextlib.ExitStack() as stack:
        for block in native.encoder.blocks:
            handle = block.register_forward_pre_hook(place)
            stack.callback(handle.remove)
        return t._encode(native, prompt)[0]


def _certify(native, service, gt, template, refs):
    prompts = [template.format(task=x) for x in
               ('unlocked_waist move the cup', 'unlocked_waist close the drawer')]
    proof = []
    for prompt in prompts * 2:
        direct = _eager(native, prompt)
        actual = t._encode(service, prompt)[0]
        check(actual == direct, 'native eager and segmented T5 differ')
        proof.append(hashlib.sha256(actual).hexdigest())
    check(proof == read(OLD / 'checks/t5-2.json')['proof'], 'T5 differs from R20')
    rows = []
    for prompt, expected in refs.items():
        payload = t._encode(service, prompt)[0]
        parts = gt._parts(payload)
        check(parts == expected, 'R19A instruction bytes differ')
        rows.append(dict(prompt=sig(prompt), parts=parts, output=hashlib.sha256(payload).hexdigest()))
    check(len(rows) == 40 and service.forward.calls == 44 and not service.memo
          and not native.memo, 'incomplete T5 verification')
    return proof, rows


def main(indices):
    import torch
    import policy13 as policy
    import graphtext19 as gt
    from loopedwam.data import text as native_text
    from loopedwam.models import wan_video_text_encoder as wan_encoder

    phase_check()
    check(isinstance(indices, list) and len(indices) in (1, 2)
          and all(type(i) is int and 0 <= i < len(DEV) for i in indices)
          and len(set(indices)) == len(indices), 'invalid T5 devices')
    primary = indices[0]
    token = os.environ['R22_TOKEN']
    uuids = [DEV[i]['uuid'] for i in indices]
    check(token.startswith(f'text-{primary}-') and Path(token).name == token
          and os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(uuids), 'T5 launch scope')
    approved = read('plans/protocol.json')['devices']
    check(all(DEV[i] in approved and render22.passed(DEV[i]) for i in indices),
          'each T5 device must pass the GR1 renderer gate')
    check(torch.cuda.device_count() == len(indices) and
          ['GPU-' + str(torch.cuda.get_device_properties(j).uuid)
           for j in range(len(indices))] == uuids, 'T5 device order')
    template = native_text.DEFAULT_PROMPT
    refs = _references(gt, template)
    binding = _binding(policy, gt, native_text, wan_encoder)
    devices = [torch.device('cuda', j) for j in range(len(indices))]
    for dev in devices:
        torch.cuda.reset_peak_memory_stats(dev)
    host = torch.device('cpu')
    native = native_text.PromptEncoder(WAN, host, None)
    policy.load_streaming_t5(native, host, resident=False)
    sizes = _place(native.encoder, devices)
    service = _Service(native, devices)
    proof, rows = _certify(native, service, gt, template, refs)
    for dev in devices:
        torch.cuda.synchronize(dev)
    peaks = [torch.cuda.max_memory_reserved(d) // MIB for d in devices]
    instance = secrets.token_hex(16)
    placement = 'cpu_embedding_'+'_'.join(str(hi-lo) for lo,hi in _ranges(len(devices)))
    gate = dict(status='PASS', token=token, instance=instance, indices=indices, uuids=uuids,
                placement=placement, layers=_ranges(len(devices)), parameter_bytes=sizes,
                binding=binding, peaks=peaks, replay_counts=[s.replays for s in service.forward.stages],
                B=1, memo=False, proof=proof, static=rows)
    receipt = Path('checks/leantext') / (token + '.json')
    put(receipt, dict(data=gate, sha256=sig(gate)), True)
    check(sig(signed(receipt)) == sig(gate), 'T5 gate readback')
    meta = dict(uuid=uuids[0], idx=primary, r22=ident(), proof=proof, peak=peaks[0],
                resident=True, token=token, placement=placement, indices=indices, uuids=uuids,
                peaks=peaks, code=binding['adapter'], binding=sig(binding), gate=sha(receipt),
                static=gt.STATIC, static_count=len(rows), segments=len(devices))
    put('checks/text/' + token + '.json', meta, True)
    t.CONTROL = D / 'state/text' / str(primary)
    t.CONTROL.mkdir(mode=0o700, parents=True, exist_ok=True)
    t.write = put
    t._serve(service, meta, instance)
