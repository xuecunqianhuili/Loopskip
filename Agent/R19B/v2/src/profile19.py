"""Optional GR1 process-local timers. Never issue a collective or a CUDA wait.

Only install after the signed restore/replay gate has returned. Timings are nested:
forward includes prefill/main/aux, accumulate includes forward/backward/reductions,
and update includes both AdamW steps and EMA. CUDA events measure elapsed stream
time (including possible stalls), not summed kernel busy time. Use job+step to
join the training ledger, which alone decides whether an update is committed.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def selected(step, origin):
    local = step - origin
    return 1 <= local <= 12 or 100 <= local <= 111 or (local > 0 and 1 <= step % 500 <= 6)


class _View:
    """Override one local module reference without changing the global PyTorch API."""
    def __init__(self, original, **overrides):
        self._original = original
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._original, name)


def metadata(tr, r, opt):
    job = os.environ['R19_JOB']
    if not job or Path(job).name != job:
        raise ValueError('invalid job name')
    files = [__file__, tr.__file__, tr.e.__file__, tr.e.policy.__file__, tr.f.__file__,
             Path(tr.__file__).with_name('state19.py'), Path(tr.__file__).with_name('topology19.py')]
    files.append(Path(__file__).with_name('flex19.py'))
    sources = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    keys = ('CUDA_VISIBLE_DEVICES', 'LOCAL_RANK', 'R13B_LIMIT', 'R19B_DEVICE_POLICY',
            'CUBLAS_WORKSPACE_CONFIG', 'NCCL_IB_DISABLE', 'NCCL_SOCKET_IFNAME', 'OMP_NUM_THREADS')
    env = {key: os.getenv(key) for key in keys}
    env.update(torch=str(tr.torch.__version__), cuda=tr.torch.version.cuda, python=sys.version.split()[0])
    return dict(schema=1, domain=tr.BENCH, rank=r.rank, world=r.world, micro=r.micro,
                gbs=tr.GB, shard=[r.slice.start, r.slice.stop], recompute=r.recompute,
                job=job, pid=os.getpid(), origin_step=opt.step, source_sha256=sources,
                contract_sha256=tr.sha(tr.C/'contract.json'), environment=env)


class Timers:
    def __init__(self, tr, r, opt, info, emit):
        self.tr, self.r, self.opt = tr, r, opt
        self.info, self.emit = info, emit
        self.origin = opt.step
        self.row = None
        self.enabled = True
        self.muted = False
        self.hooks = []

    def disable(self, exc):
        if self.enabled:
            print('GR1 timing disabled:', repr(exc), file=sys.stderr, flush=True)
        self.enabled = False
        self.row = None

    def bind(self, target, name, replacement):
        # Restore inherited methods as inherited methods on exit.
        self.hooks.append((target, name, name in vars(target), getattr(target, name)))
        setattr(target, name, replacement)

    def close(self):
        for target, name, local, original in reversed(self.hooks):
            if local:
                setattr(target, name, original)
            else:
                delattr(target, name)
        self.hooks.clear()

    def timed(self, fn, label, cuda=True):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            row = self.row
            if row is None or self.muted:
                return fn(*args, **kwargs)
            try:
                key = label(*args, **kwargs) if callable(label) else label
                if cuda:
                    start = self.event(enable_timing=True)
                    end = self.event(enable_timing=True)
                    start.record()
                begin = time.monotonic()
            except Exception as exc:
                self.disable(exc)
                return fn(*args, **kwargs)
            result = fn(*args, **kwargs)
            try:
                elapsed = (time.monotonic()-begin)*1000
                if cuda:
                    end.record()
                    self.events.append((key, start, end))
                for field, amount in [('host_ms', elapsed), ('calls', 1)]:
                    row[field][key] = row[field].get(key, 0) + amount
            except Exception as exc:
                self.disable(exc)
            return result
        return wrapped

    def muted_call(self, fn, *args, **kwargs):
        prior, self.muted = self.muted, True
        try:
            return fn(*args, **kwargs)
        finally:
            self.muted = prior

    def begin(self, k):
        if self.enabled and not self.row and k == self.opt.step and selected(k+1, self.origin):
            self.started = time.monotonic()
            self.events = []
            self.row = dict(step=k+1, local_step=k+1-self.origin, batch=k, host_ms={}, calls={},
                            cuda_ms={}, pending_events=[], checkpoint=False, probe=False)

    def finish(self):
        row, self.row = self.row, None
        try:
            row['step_wall_ms'] = (time.monotonic()-self.started)*1000
            row['steady_sample'] = not (row['checkpoint'] or row['probe'] or row['local_step']==1)
            row['time'] = self.tr.stamp()
            for key, start, end in self.events:
                if end.query():
                    row['cuda_ms'][key] = row['cuda_ms'].get(key, 0.) + start.elapsed_time(end)
                else:
                    row['pending_events'].append(key)
            self.emit(dict(self.info, **row))
        except Exception as exc:
            self.disable(exc)
        finally:
            self.events = []

    def install(self):
        tr, r, opt = self.tr, self.r, self.opt
        e = tr.e
        self.event = tr.torch.cuda.Event
        ready, batch, accumulate, checkpoint = tr.ready, r.batch, r.accumulate, tr.checkpoint
        batch_timer = self.timed(batch, 'batch')
        acc_timer = self.timed(accumulate, 'accumulate')
        barrier_timer = self.timed(e.barrier, lambda: 'end_barrier' if opt.step == self.row['step']
                                   else 'batch_barrier', cuda=False)
        flag_timer = self.timed(e.broadcast_flag, 'stop_sync', cuda=False)

        def ready_at(k):
            self.begin(k)
            return ready(k)

        def get_batch(k):
            if k == tr.PROBE:
                if self.row:
                    self.row['probe'] = True
                return self.muted_call(batch, k)
            if self.row:
                self.row['raw_wait_ms'] = (time.monotonic()-self.started)*1000
            return batch_timer(k)

        def accumulate_batch(*args, **kwargs):
            if kwargs.get('probe') or (len(args)>2 and args[2]):
                return self.muted_call(accumulate, *args, **kwargs)
            return acc_timer(*args, **kwargs)

        def save(*args, **kwargs):
            if self.row:
                self.row['checkpoint'] = True
            return self.muted_call(checkpoint, *args, **kwargs)

        def stop_flag():
            result = flag_timer()
            if self.row:
                self.row['train_wall_ms'] = (time.monotonic()-self.started)*1000
            return result

        def barrier():
            result = barrier_timer()
            if self.row and not self.muted and opt.step == self.row['step']:
                self.finish()
            return result

        def reduction(tensor):
            if tensor.numel() == 1:
                return 'global_sum_stop' if opt.step == self.row['step'] else 'global_sum_pause'
            return {9: 'global_sum_stats', r.nl: 'global_sum_main'}.get(tensor.numel(), 'global_sum_aux')

        self.bind(tr, 'ready', ready_at)
        self.bind(tr, 'checkpoint', save)
        self.bind(r, 'batch', get_batch)
        self.bind(r, 'accumulate', accumulate_batch)
        self.bind(e, 'broadcast_flag', stop_flag)
        self.bind(e, 'barrier', barrier)
        self.bind(e, 'gather', self.timed(e.gather, 'gather_sync', cuda=False))
        self.bind(e, 'global_sum', self.timed(e.global_sum, reduction))
        self.bind(e, 'stackgrad', self.timed(e.stackgrad,
                  lambda loss, params: 'backward_main' if params is r.lora else 'backward_aux'))
        for target, attr, label in (
            (e, 'vision', 'vae_on_demand'), (e, 'materialize', 'materialize'),
            (r.net, 'forward', 'forward'), (e.policy, 'prefill', 'prefill'),
            (r.net, '_main', 'main'), (r.net, '_aux', 'aux'),
            (r.net, '_velocity', lambda *a, **kw: 'velocity' if tr.torch.is_grad_enabled() else 'sc_teacher'),
            (opt, 'update', 'update'), (opt.opt[0], 'step', 'adamw_lora'), (opt.opt[1], 'step', 'adamw_head')):
            self.bind(target, attr, self.timed(getattr(target, attr), label))
        sync = self.timed(tr.torch.cuda.synchronize, 'batch_sync', cuda=False)
        self.bind(tr, 'torch', _View(tr.torch, cuda=_View(tr.torch.cuda, synchronize=sync)))
        self.bind(e, 'torch', _View(e.torch, _foreach_lerp_=self.timed(e.torch._foreach_lerp_, 'ema')))


def main():
    if os.environ.get('BENCH') != 'robocasa_gr1' or 'ahead' in sys.argv or not __debug__:
        raise RuntimeError('profile19 requires GR1 training with assertions enabled')
    import train19 as tr
    from flex19 import install
    install(tr)
    gate = tr.gate
    timers = None

    def instrument(r, opt, x):
        nonlocal timers
        result = gate(r, opt, x)
        try:
            info = metadata(tr, r, opt)
            path = tr.D/'logs'/f"profile-{info['job']}-rank{r.rank}.jsonl"

            def emit(row):
                with path.open('a') as stream:
                    print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)

            timers = Timers(tr, r, opt, info, emit)
            timers.install()
        except Exception as exc:
            if timers:
                timers.close()
            print('GR1 timing setup skipped:', repr(exc), file=sys.stderr, flush=True)
        return result

    tr.gate = instrument
    try:
        return tr.main()
    finally:
        tr.gate = gate
        if timers:
            timers.close()


if __name__ == '__main__':
    main()
