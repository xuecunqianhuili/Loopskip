"""Standalone checkpoint-scope benchmark. Zero parameter updates, no calibration, no group selection."""
import gc
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType

from common import OUT, UP, LOG, BASE_SHA, SEED, digest, read, save
from devices import env_for, occupancy, require, now

SCRIPT = Path(__file__).resolve()
GPU = 2
LIMIT_MIB = 29 * 1024


def admitted():
    return (read(LOG / 'stage.json').get('stage') == 'WAITING_TRAIN_TOPOLOGY'
            and occupancy(GPU).get('available_mib', 0) > LIMIT_MIB)


def _block_attn(mot, index, slot, x, freqs, tmod, context_mask, keys, values, mask, text_kv):
    """One action block: self-attention over [video cache slot, actions], cross-attention with cached text K/V."""
    block = mot.mixtures['action'].blocks[index]
    io = mot._build_expert_attention_io(mot.mixtures['action'], block, x, freqs, tmod)
    def mixed_attn(q, k, v, vk, vv):
        return mot._mixed_attention(q, torch.cat((vk, k), 1), torch.cat((vv, v), 1), mask)
    mixed = checkpoint(mixed_attn, io[0], io[1], io[2], keys[slot], values[slot],
                       use_reentrant=False, preserve_rng_state=False)
    x = block.gate(io[3], io[4], block.self_attn.o(mixed))
    ca = block.cross_attn
    q = ca.norm_q(ca.q(block.norm3(x)))
    k, v = text_kv[index]
    x = x + ca.o(flash_attention(q, k, v, ca.num_heads, ctx_mask=context_mask.unsqueeze(1)))
    return block.gate(x, io[7], block.ffn(modulate(block.norm2(x), io[5], io[6])))


def _action_tokens(self, x, freqs, mod, cond, stop, scale=None):
    keys, values, att, mask, text = cond
    layers = tuple(adapters(self.action).values()) if scale is not None else ()
    assert stop in (27, 30)
    active = self.training and torch.is_grad_enabled() and self.action.use_gradient_checkpointing
    # Only attention recomputes. ScaleVJP stays on the original LoRA nodes, outside checkpoint replay.
    for layer in layers:
        layer.aux_scale = scale
    try:
        for slot in range(stop):
            fn = _block_attn if active and slot >= 3 else _block
            x = fn(self.mot, self.schedule[slot], slot, x, freqs, mod, mask, keys, values, att, text)
    finally:
        for layer in layers:
            layer.aux_scale = None
    return x


def run():
    from policy09 import Experiment
    from sampling09 import Sampler
    from gates09 import hashstate, amp

    if not admitted():
        return 75
    assert int(os.environ['R08_GPU']) == GPU
    require(GPU)
    dev = torch.device('cuda', 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    net = Experiment().to(dev).train()
    assert net.policy.action.use_gradient_checkpointing
    sampler = Sampler(dev)
    ref = net.policy._action_tokens
    alt = MethodType(_action_tokens, net.policy)
    before = hashstate([net.lora, net.head.state_dict()])
    path = OUT / 'review' / f'attn_checkpoint_{os.getpid()}.json'
    report = dict(status='RUNNING', started=now(), script=digest(SCRIPT), policy=digest(OUT/'src/policy09.py'),
                  elastic=digest(UP/'src/loopedwam/models/elastic.py'), base=BASE_SHA, data='real B16 lane 0',
                  use_gradient_checkpointing=True, amp='BF16', fp32_grad=True, device=occupancy(GPU), seed=SEED,
                  production_optimizer_steps=0, test_vjp_scale=.375, scope='forward and backward, no optimizer or DDP',
                  initial=before, arms={})
    print(now(), path, flush=True)
    for arm in ('C','F'):
        report['arms'][arm] = {}
        rows = report['arms'][arm]
        # Reverse order between arms. Both variants run the same preselected five batches.
        for tag in (('segments','attention') if arm == 'C' else ('attention','segments')):
            if not admitted():
                report.update(status='STOPPED', reason='resources or stage changed', ended=now())
                save(path, report)
                return 75
            net.policy._action_tokens = ref if tag == 'segments' else alt
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            records = []
            for step in (1, 2, 3, 4, 5):
                if not admitted():
                    report.update(status='STOPPED', reason='resources or stage changed', ended=now())
                    save(path, report)
                    return 75
                for a in adapters(net.policy.action).values():
                    a.count = 0
                trace = {}
                torch.cuda.synchronize()
                start = time.perf_counter()
                n,nf = sampler.counts(step)
                b = sampler.batch(step, 0)
                with amp(dev):
                    main, aux, parts = net(b, arm, .375, trace)
                (main*(8/n) + aux*(8/nf)).backward()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in net.parameters() if p.requires_grad)
                assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
                checks = dict(main=hashstate(main), future=hashstate(aux), h4=hashstate(trace['h4']),
                              pred=hashstate(trace['pred']), sc=hashstate(trace['sc']), fm=hashstate(trace['fm']),
                              grad_lora=hashstate([x.grad for x in net.lora.values()]),
                              grad_head=hashstate([x.grad for x in net.head.parameters()]))
                calls = sorted(set(m.count for m in adapters(net.policy.action).values()))
                assert calls == ([16] if tag == 'attention' else [20 if arm == 'C' else 24]), calls
                records.append(dict(step=step, warmup=(step==1), elapsed=elapsed, main=main.item(), future=aux.item(),
                                    hashes=checks, calls=calls))
                net.zero_grad(set_to_none=True)
                del b, trace, main, aux, parts
            secs = [rec['elapsed'] for rec in records[1:]]
            row = dict(median_s=statistics.median(secs), mean_s=statistics.mean(secs),
                       max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                       max_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
            print(now(), arm, tag, row, flush=True)
            rows[tag] = dict(**row, records=records)
            save(path, report)
        matches = [a['hashes']==b['hashes'] for a,b in zip(rows['segments']['records'],rows['attention']['records'],strict=True)]
        assert all(matches), matches
        rows['bitwise_equal'] = True
        rows['median_speedup'] = rows['segments']['median_s']/rows['attention']['median_s']
        print(now(), arm, 'identical', matches, 'speedup', rows['median_speedup'], flush=True)
    assert hashstate([net.lora, net.head.state_dict()]) == before
    assert digest(OUT/'src/policy09.py') == report['policy']
    report.update(status='PASS', ended=now(), unchanged=True)
    save(path, report)
    return 0


if __name__ == '__main__':
    if not admitted():
        print(now(), 'insufficient headroom or no longer waiting')
        sys.exit(75)
    if len(sys.argv) == 1:
        env = env_for([GPU])
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        proc = subprocess.run([sys.executable, str(SCRIPT), 'worker'], env=env, start_new_session=True)
        sys.exit(proc.returncode)
    import torch
    from torch.utils.checkpoint import checkpoint
    from loopedwam.models.elastic import flash_attention, modulate, _block
    from policy09 import adapters
    sys.exit(run())
