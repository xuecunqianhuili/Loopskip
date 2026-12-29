"""R22 T5-only placement on GPU 2, optionally paired with a GR1-admitted GPU.

Called by ops22.lean while holding all UUID and text-service locks. This
module has no renderer, simulator, policy admission or scheduling entry point.
"""
import os
from pathlib import Path
import secrets


def _scope(indices, inventory, approved, render_passed, token, visible):
    if (type(indices) is not list or len(indices) not in (1, 2)
            or any(type(i) is not int or not 0 <= i < len(inventory) for i in indices)
            or 2 not in indices or len(set(indices)) != len(indices)):
        raise ValueError('expected a T5 placement containing GPU 2 exactly once')
    uuids = [inventory[i]['uuid'] for i in indices]
    if (len(set(uuids)) != len(uuids) or visible != ','.join(uuids)
            or not token.startswith(f'text-{indices[0]}-') or Path(token).name != token):
        raise ValueError('T5 placement and launch identity differ')
    for i in indices:
        dev = inventory[i]
        if dev['id'] != i:
            raise ValueError('GPU ordinal drift')
        if i == 2:
            if dev in approved:
                raise ValueError('use normal leantext placement for approved devices')
        elif dev not in approved or not render_passed(dev):
            raise ValueError('T5 companion lacks its GR1 renderer receipt')
    return uuids


def main(indices):
    import leantext22 as lean

    lean.phase_check()
    token = os.environ['R22_TOKEN']
    uuids = _scope(indices, lean.DEV, lean.read('plans/protocol.json')['devices'],
                   lean.render22.passed, token, os.environ['CUDA_VISIBLE_DEVICES'])
    primary = indices[0]
    import torch
    import policy13 as policy
    import graphtext19 as gt
    from loopedwam.data import text as native_text
    from loopedwam.models import wan_video_text_encoder as wan_encoder

    devices = [torch.device('cuda', j) for j in range(len(indices))]
    lean.check(torch.cuda.device_count() == len(devices)
               and ['GPU-' + str(torch.cuda.get_device_properties(d).uuid) for d in devices] == uuids,
               'T5 physical UUID order')
    layers = lean._ranges(len(devices))
    template = native_text.DEFAULT_PROMPT
    refs = lean._references(gt, template)
    binding = lean._binding(policy, gt, native_text, wan_encoder)
    binding.update(leantext=binding['adapter'], adapter=lean.sha(__file__),
                   scope='T5_B1_compute_only', render_claim=False)
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    host = torch.device('cpu')
    native = native_text.PromptEncoder(lean.WAN, host, None)
    policy.load_streaming_t5(native, host, resident=False)
    sizes = lean._place(native.encoder, devices)
    service = lean._Service(native, devices)
    proof, rows = lean._certify(native, service, gt, template, refs)
    for device in devices:
        torch.cuda.synchronize(device)
    peaks = [torch.cuda.max_memory_reserved(d) // lean.MIB for d in devices]
    counts = [s.replays for s in service.forward.stages]
    lean.check(counts == [44] * len(devices) and len(proof) == 4 and len(rows) == 40
               and layers == [(s.lo, s.hi) for s in service.forward.stages],
               'T5 compute admission coverage')
    instance = secrets.token_hex(16)
    placement = 'cpu_embedding_' + '_'.join(str(hi - lo) for lo, hi in layers)
    role = dict(scope=binding['scope'], render_claim=False, compute_only_indices=[2])
    gate = dict(status='PASS', token=token, instance=instance, indices=indices, uuids=uuids,
                placement=placement, layers=layers, parameter_bytes=sizes, binding=binding,
                peaks=peaks, replay_counts=counts, B=1, memo=False, proof=proof, static=rows, **role)
    receipt = Path('checks/leantext') / (token + '.json')
    lean.put(receipt, dict(data=gate, sha256=lean.sig(gate)), True)
    lean.check(lean.sig(lean.signed(receipt)) == lean.sig(gate), 'T5 compute gate readback')
    meta = dict(uuid=uuids[0], idx=primary, r22=lean.ident(), proof=proof, peak=peaks[0],
                resident=True, token=token, placement=placement, indices=indices, uuids=uuids,
                peaks=peaks, code=binding['adapter'], binding=lean.sig(binding), gate=lean.sha(receipt),
                static=gt.STATIC, static_count=len(rows), segments=len(devices), **role)
    lean.put('checks/text/' + token + '.json', meta, True)
    server = lean.t
    server.CONTROL = lean.D / 'state/text' / str(primary)
    server.CONTROL.mkdir(mode=0o700, parents=True, exist_ok=True)
    server.write = lean.put
    server._serve(service, meta, instance)
