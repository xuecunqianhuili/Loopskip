"""Lease a single Dev200 expert group. Only protocol.py publishes a completed split."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

from freeze19 import GENERATOR
from runtime19 import isolated, p
from selection19 import scan


# The existing generator, including the original serial driver, is unchanged.
GENERATOR_DIGEST = 'a7251cc867e0f61e45d5e5b49536f82fa02fc9d38295cf82dcb43efa0def0e7a'


def verify_generator():
    implementation = {f: p.sha(p.HERE / f) for f in GENERATOR}
    p.check(p.digest(implementation) == GENERATOR_DIGEST, 'Dev200 generator mismatch')


@contextmanager
def group_locks(cell):
    p.check(type(cell) is int and 1 <= cell < 100, 'invalid expert cell')
    # A legacy expert or the final publisher holds this same inode exclusively.
    with (p.HERE / 'expert.lock').open('a') as shared:
        fcntl.flock(shared, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with (p.HERE / f'expert-{cell:03d}.lock').open('a') as group:
            fcntl.flock(group, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield shared.fileno(), group.fileno()


def device_for(gpu, cell):
    key = os.environ.get('R19A_LEASE')
    p.check(key and Path(key).name == key, 'missing outer lease')
    record = p.raw(p.HERE.parent / 'control' / 'running' / (key + '.json'))
    job = record['job']
    device = next(d for d in p.raw(p.A / 'checks/devices.json') if d['id'] == gpu)
    p.check(record['pid'] == os.getppid() and record.get('worker_pid', os.getpid()) == os.getpid()
            and (job['domain'], job['stage'], job['gpu'], job['cell']) == ('robotwin', 'expert', gpu, cell)
            and record['device']['uuid'] == device['uuid'] == os.environ.get('CUDA_VISIBLE_DEVICES'),
            'expert group or GPU lease mismatch')
    return device


def verified_count(cell):
    # scan() checks the trusted pair byte-for-byte. A worker must never recreate it.
    for i in (0, 1):
        p.check((p.OUT / 'screen' / (p.key(0, i) + '.json')).is_file(), 'missing trusted pair')
    try:
        _, _, counts = scan()
    except ValueError as exc:
        # A concurrent directory iteration may first see an already-linked suffix.
        # Recheck the complete evidence once. A persistent gap remains fatal.
        if str(exc) != 'missing earlier ordinal':
            raise
        _, _, counts = scan()
    return counts[cell]


def screen(device, cell, fds):
    # Keep the canonical simulator interpreter, environment and child unchanged.
    # The child's temporary runtime and log are private to this single invocation.
    with tempfile.TemporaryDirectory(dir=p.HERE / 'tmp', prefix=f'cell-{cell:03d}-') as root:
        env = isolated(root, device)
        log = p.HERE / 'logs' / f'expert-{cell:03d}-{time.time_ns()}.log'
        env.update(R19A_EXPERT_LOG=str(log), R19A_EXPERT_CHILD=str(p.HERE / 'screen_pose19.py'))
        cmd = ['bash', '-c', 'set -eu; source "$OUT/src/twin_env.sh"; '
               'exec "$OUT/env/twin/bin/python" -Bu "$R19A_EXPERT_CHILD" "$1"',
               'R19A-v2-screen', str(cell)]
        with log.open('xb') as out:
            with subprocess.Popen(cmd, env=env, cwd=root, stdout=out, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, pass_fds=fds) as child:
                print('START', child.pid, device['uuid'], cell, log, flush=True)
                code = child.wait()
        if code:
            tail = log.read_text(errors='replace')[-3000:]
            print(tail, flush=True)
            if any(word in tail.lower() for word in (
                    'drift', 'changed', 'duplicate', 'wrong accepted', 'candidate order',
                    'unexpected simulator', 'isolation', 'permissionerror', 'mismatch', 'invalid signature')):
                raise ValueError(f'expert integrity mismatch {log}')
            raise BlockingIOError(f'expert infrastructure rc={code} log={log}')


def run(gpu, cell):
    with group_locks(cell) as fds:
        verify_generator()
        device = device_for(gpu, cell)
        n = verified_count(cell)
        if n == 2:
            print('VERIFIED', cell, 'already complete', flush=True)
            return
        p.check(not (p.OUT / 'READY.json').exists(), 'changed signed Dev200 release')
        p.check((cell, n) > (32, 0), 'missing earlier signed legacy ordinal')
        p.runtime_check()
        screen(device, cell, fds)
        verify_generator()
        p.check(verified_count(cell) == 2, 'incomplete expert group')
        print('VERIFIED', cell, '2 of 2', flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True, type=int, choices=range(8))
    parser.add_argument('--cell', required=True, type=int, choices=range(1, 100))
    args = parser.parse_args()
    try:
        run(args.gpu, args.cell)
    except BlockingIOError as exc:
        print(str(exc), flush=True)
        return 75
    except Exception:
        traceback.print_exc()
        return 65
    return 0


if __name__ == '__main__':
    sys.exit(main())
