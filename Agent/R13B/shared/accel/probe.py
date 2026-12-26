"""One unscored E query and exactly one native action prefix. Run via probe.sh."""
import contextlib
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Connection
from pathlib import Path

from common13 import (BENCH, D, DIM, DOMAINS, E, OUT, TWIN, canonical, cuda_query,
                      locked, maybe, read, require, sha, stamp, write)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'eval'))
ROOT = Path(os.environ['PROBE_ROOT']).resolve()
require(BENCH in DOMAINS and ROOT.parent == D / 'checks/accel_probe' and ROOT.name.isdecimal(), 'probe location')
CAP = 8500
STOP = False


class YieldGPU(Exception):
    pass


def halt(*_):
    global STOP
    STOP = True


def admission(index, group=None, uuid=None):
    if index == 2 or index not in range(8):
        raise YieldGPU('excluded device')
    if STOP or any((OUT / b / 'run/training_wait').exists() for b in DOMAINS):
        raise YieldGPU('training priority or stop')
    for b in DOMAINS:
        job = maybe(OUT / b / 'run/job.json', {})
        if (job.get('kind') in ('train', 'gates', 'g4') and 'end' not in job
                and Path('/proc', str(job.get('pid'))).exists()
                and any(g['id'] == index for g in job['device'])):
            raise YieldGPU('training reservation')
    row = next((x for x in cuda_query() if x['id'] == index), None)
    if row is None or (uuid is not None and uuid != row['uuid']) or row['r14c']:
        raise YieldGPU('device unavailable or R14C')
    ours = 0
    for pid, mib, owner in row['jobs']:
        try:
            own = group is not None and os.getpgid(pid) == group
        except ProcessLookupError:
            continue
        if own:
            if mib.isdigit():
                ours += int(mib)
        elif owner in ('R13B', 'R14C'):
            raise YieldGPU('other R13B or R14C process')
    point = dict(time=stamp(), id=index, uuid=row['uuid'], free_mib=row['free_mib'],
                 util=row['util'], own_group_mib=ours)
    with (ROOT / 'gpu.jsonl').open('a') as f:
        print(canonical(point), file=f)
    if row['free_mib'] < (22000 if group is None else 6500):
        raise YieldGPU('insufficient free VRAM')
    if STOP or any((OUT / b / 'run/training_wait').exists() for b in DOMAINS):
        raise YieldGPU('training priority or stop')
    return row['uuid']


def terminate_group(proc):
    # Only the session created for this particular probe is signalled.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        return


def one_gpu(index):
    from run import render_map
    from protocol import SAMPLES, simulator_env
    uuid = admission(index)
    dev = render_map().get(index)
    if not dev or dev['uuid'] != uuid:
        raise YieldGPU('renderer mapping unavailable')
    with tempfile.TemporaryDirectory(dir=D / 'tmp', prefix='accel-probe-') as temp:
        job = dict(sid='probe-' + ROOT.name, kind='step0', device=dev, cell=SAMPLES[0], rep=None)
        # simulator_env only prepares a private working tree. Redirect all audit
        # destinations before constructing a model or starting the bridge.
        env = simulator_env(temp, job)
        env['R13_FULL_SCENES'] = str(ROOT / 'unused-scenes')
        if not TWIN:
            env['R13_RENDER_AUDIT'] = str(ROOT / 'render')
        env['R13B_LIMIT'] = str(CAP)
        for k in tuple(env):
            if any(s in k.upper() for s in ('PASSWORD', 'SECRET', '_TOKEN', 'API_KEY', 'PROXY', 'CREDENTIAL')):
                env.pop(k)
        write(ROOT / 'job.json', dict(**job, bench=BENCH, candidate='E', scored=False, cap_mib=CAP))
        admission(index, uuid=uuid)
        with (ROOT / 'service.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(HERE / 'probe.py'), '--single',
                                      str(os.getpid()), str(lease.fileno())],
                                     env=env, cwd=temp, pass_fds=(lease.fileno(),),
                                     start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            try:
                while child.poll() is None:
                    admission(index, child.pid, uuid)
                    if time.monotonic() - started > 600:
                        raise YieldGPU('one-prefix timeout')
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                require(child.returncode == 0, f'child code {child.returncode}, see service.log')
                evidence = read(ROOT / 'native.json')
                require(evidence['byte_equal'] and evidence['queries'] == 1, 'missing native proof')
            finally:
                if child.poll() is None:
                    terminate_group(child)


def controller(index):
    global lease
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    status = dict(start=stamp(), bench=BENCH, gpu=index, scored=False, candidate='E')
    try:
        if index == 2 or index not in range(8):
            raise YieldGPU('excluded device')
        with locked(OUT / 'shared/run' / f'gpu{index}.lock', False) as lease:
            one_gpu(index)
        status.update(status='PASS', steps=read(ROOT / 'native.json')['executed'])
        return 0
    except (YieldGPU, BlockingIOError) as exc:
        status.update(status='YIELD', reason=str(exc))
        return 75
    except Exception as exc:
        status.update(status='ERROR', reason=type(exc).__name__, log='service.log')
        raise
    finally:
        status['end'] = stamp()
        write(ROOT / 'status.json', status)
        print(canonical(status))


def bridge(sock, task, cond, bench):
    script = ('set -eu; source "$OUT/src/' + bench + '_env.sh"; exec "$OUT/env/' + bench +
              '/bin/python" -u -c "$1" "$OUT/src/bridge.py" "${@:2}"')
    prelude = """import sys,runpy
import torch
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(8500 * 2**20 / torch.cuda.get_device_properties(0).total_memory,0)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    return subprocess.Popen(['bash', '-c', script, 'sim', prelude, str(sock.fileno()), bench,
                             task, cond, '1', '0', 'step0'], pass_fds=(sock.fileno(),))


def single(parent, lock_fd):
    import ctypes
    require(ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
            and os.getppid() == parent and parent > 1, 'detached probe')
    job = read(ROOT / 'job.json')
    dev = job['device']
    require(os.path.samestat(os.fstat(lock_fd), (OUT / 'shared/run' / f"gpu{dev['id']}.lock").stat()),
            'missing GPU lease')
    import numpy as np
    import torch
    require(torch.cuda.device_count() == 1 and dev['id'] != 2, 'wrong GPU count or index')
    props = torch.cuda.get_device_properties(0)
    require('GPU-' + str(props.uuid) == dev['uuid'] == os.environ['CUDA_VISIBLE_DEVICES'], 'GPU UUID')
    torch.cuda.set_per_process_memory_fraction(CAP * (1 << 20) / props.total_memory, 0)
    from protocol import L, B, SAMPLES, receipt
    from service import Endpoint, worker
    from fastpath import probe
    task, cond = L.cells(B)[SAMPLES[0]]
    require(job['cell'] == SAMPLES[0] and job['kind'] == 'step0', 'probe trial')
    require(not (Path(os.environ['OUT']) / 'checks/twin_initial').exists(), 'cached observation forbidden')
    left, right = socket.socketpair()
    with left, right:
        sim = bridge(right, task, cond, B)
        right.close()
        link = Connection(left.detach())
        try:
            tag, i, sent, obs, text, meta = link.recv()
            require(tag == 'plan' and i == 0 and not sent and text and meta['initial_id']
                    and meta['scene_seed'] is not None, 'initial observation')
            observed = worker.describe(B, obs)
            model = receipt('E')
            endpoint = Endpoint(model)
            cmd, report = probe(endpoint, obs, text)
            require(isinstance(report, dict) and worker.describe(B, obs) == observed, 'probe output or input mutation')
            expected = worker.native(B, cmd, meta)
            require(expected.shape == (E, DIM) and np.isfinite(expected).all()
                    and expected.dtype == (np.float32 if TWIN else np.float64), 'invalid command')
            write(ROOT / 'probe.json', report)
            link.send(cmd)
            tag, ordinal, executed, *rest = link.recv()
            require(ordinal == i and tag in ('plan', 'commit') and 0 < len(executed) <= E, 'unexpected prefix')
            if tag == 'plan':
                require(len(executed) == E and rest[1] == text and rest[2]['scene_seed'] == meta['scene_seed']
                        and rest[2]['initial_id'] == meta['initial_id'], 'early replan or changed scene')
            else:
                require(rest[1] == len(executed) and rest[2], 'invalid termination')
            controls = []
            for j, (trial, raw) in enumerate(executed):
                actual = np.asarray(raw)
                require(trial == i and actual.shape == expected[j].shape and actual.dtype == expected.dtype
                        and actual.tobytes() == expected[j].tobytes(), f'native command mismatch at step {j}')
                controls.append(hashlib.sha256(actual.tobytes()).hexdigest())
            write(ROOT / 'native.json', dict(byte_equal=True, queries=1, executed=len(executed), next_event=tag,
                bench=BENCH, task=task, condition=cond, trial=i, initial_id=meta['initial_id'],
                scene_seed=meta['scene_seed'], initial_obs=observed,
                instruction_sha256=hashlib.sha256(text.encode()).hexdigest(), uuid=dev['uuid'],
                dispatch_shape=list(expected.shape), dtype=expected.dtype.str, commands_sha256=controls,
                prefix_sha256=hashlib.sha256(expected[:len(executed)].tobytes()).hexdigest(),
                model=model, measured_peak_mib=torch.cuda.max_memory_reserved(0) >> 20, scored=False,
                probe_sha256=sha(ROOT / 'probe.json')))
            link.send('ack' if tag == 'commit' else None)
            require(link.recv() == ('done',) and sim.wait(timeout=60) == 0, 'unclean simulator exit')
        finally:
            link.close()
            if sim.poll() is None:
                sim.terminate()
                try:
                    sim.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    sim.kill()
                    sim.wait()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--single']:
        single(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit(controller(int(sys.argv[1])))
