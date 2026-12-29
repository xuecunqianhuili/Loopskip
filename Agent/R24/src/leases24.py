"""Host-local GPU reservations. Callers own the R24 control lock during writes.

Take a fresh NVML sample *inside* locked(), then read foreign() and publish.
Only the metadata transaction belongs inside locked(). Launch after it exits.
"""
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2] / '.gpu_dispatch' / socket.gethostname()
_TAG = 'R24/leases24/v1'
_local = threading.local()
_seen = {}
_HZ = os.sysconf('SC_CLK_TCK')
_BOOT = next(int(s.split()[1]) for s in Path('/proc/stat').read_text().splitlines()
             if s.startswith('btime '))


def _uuid(u):
    if not isinstance(u, str) or not re.fullmatch(r'GPU-[A-Za-z0-9-]+', u):
        raise ValueError('physical GPU UUID required')
    return u


@contextlib.contextmanager
def locked(uuids):
    """All-or-none acquisition. On a miss, release partial locks before yielding."""
    ids = sorted({_uuid(x) for x in ([uuids] if isinstance(uuids, str) else uuids)})
    if not ids or getattr(_local, 'held', ()):
        raise ValueError('supply all GPU UUIDs together')
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o770)
    if ROOT.is_symlink() or ROOT.parent.is_symlink():
        raise ValueError('unexpected dispatch directory symlink')
    with contextlib.ExitStack() as stack:
        for u in ids:
            fd = os.open(ROOT / (u+'.lock'), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o660)
            stack.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('invalid GPU lock')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stack.close()
                yield False
                return
        _local.held = (os.getpid(), set(ids))
        try:
            yield True
        finally:
            _local.held = None


def _require(u):
    held = getattr(_local, 'held', None)
    if not held or held[0] != os.getpid() or _uuid(u) not in held[1]:
        raise RuntimeError('R24 write without this GPU UUID lock')


def _birth(pid):
    """Empty means verified dead. None means identity could not be queried."""
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[-1].split()
        return '' if fields[0] in ('Z', 'X', 'x') else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return ''
    except (OSError, IndexError):
        return None


def _live(row, role):
    pid = row.get(role+'_pid')
    if type(pid) is not int or pid < 1:
        return False
    born = _birth(pid)
    if born is None:
        return True
    expected = row.get(role+'_birth')
    return bool(born and (expected is None or str(expected) == born)
                and _BOOT + int(born)/_HZ <= row['updated_at'] + 2)


def _path(u, key):
    if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}', key):
        raise ValueError('invalid lease id')
    return ROOT / (u+'.R24-'+key+'.json')


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 65536:
            raise ValueError('invalid lease metadata')
        row = json.load(f)
        if not isinstance(row, dict):
            raise ValueError('invalid lease object')
        return row


def _ours(u, path, row):
    return (row.get('issuer') == _TAG and row.get('uuid') == u
            and path.name == u+'.R24-'+str(row.get('lease_id'))+'.json')


def foreign(uuid, amounts, fluctuations=None):
    """Sum external outstanding commitments on this UUID using fresh PID usage.

    Published pending_mib already excludes usage at publication. A missing
    observed_mib starts a baseline at first sight of that record version.
    Several leases for one process can consume the same growth only once.
    """
    u = _uuid(uuid)
    seen = _seen.setdefault(u, {})
    names = set()
    by_worker = {}
    total = 0
    for path in ROOT.glob(u+'.*.json'):
        row = _read(path)
        if row is None or _ours(u, path, row):
            continue
        pending = row.get('pending_mib')
        ts = row.get('updated_at')
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (pending, ts)):
            raise ValueError('invalid GPU reservation')
        pid = row.get('worker_pid')
        if pid is None:
            if _live(row, 'owner'):
                total += pending
            continue
        # Check the worker even if its controller exited during a handover.
        if not _live(row, 'worker'):
            continue
        now = amounts.get(pid, 0)
        version = (row.get('owner_pid'), pid, ts, pending)
        names.add(path.name)
        if seen.get(path.name, (None,))[0] != version:
            seen[path.name] = (version, now)
        base = row.get('observed_mib')
        if type(base) not in (int, float) or not math.isfinite(base) or base < 0:
            base = seen[path.name][1]
        value, high = by_worker.get(pid, (0, 0))
        by_worker[pid] = value + pending, max(high, base)
    for name in set(seen) - names:
        del seen[name]
    jitter=dict(fluctuations or {})
    for pid, (pending, base) in by_worker.items():
        total += max(jitter.pop(pid,0),pending - max(0, amounts.get(pid, 0) - base))
    total+=sum(jitter.values())
    return math.ceil(total)


def write(uuid, lease_id, worker_pid, pending_mib, **extra):
    """Replace only this R24 record. Return the published metadata."""
    _require(uuid)
    path = _path(uuid, lease_id)
    old = _read(path)
    if old is not None and not _ours(uuid, path, old):
        raise FileExistsError('foreign reservation at requested R24 lease id')
    if worker_pid is not None and (type(worker_pid) is not int or worker_pid < 1):
        raise ValueError('invalid worker PID')
    if type(pending_mib) not in (int, float) or not math.isfinite(pending_mib) or pending_mib < 0:
        raise ValueError('invalid pending memory')
    owner = os.getpid()
    row = dict(extra, issuer=_TAG, uuid=uuid, lease_id=lease_id,
               owner_pid=owner, owner_birth=_birth(owner), worker_pid=worker_pid,
               pending_mib=math.ceil(pending_mib), updated_at=time.time())
    if worker_pid is not None and row.get('worker_birth') is None:
        row['worker_birth'] = _birth(worker_pid)
    data = (json.dumps(row, allow_nan=False, sort_keys=True)+'\n').encode()
    if len(data) > 65536:
        raise ValueError('oversized GPU reservation')
    fd, tmp = tempfile.mkstemp(dir=ROOT, prefix='.R24-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return row


def release(uuid, lease_id):
    _require(uuid)
    path = _path(uuid, lease_id)
    row = _read(path)
    if row is not None and _ours(uuid, path, row):
        path.unlink(missing_ok=True)


def sync(uuid, items):
    """Adopt still-owned workers under the control lock before retiring old ids."""
    _require(uuid)
    keep = {_path(uuid, key) for key in items}
    for key, fields in items.items():
        write(uuid, key, **fields)
    for path in ROOT.glob(uuid+'.R24-*.json'):
        if path not in keep:
            row = _read(path)
            if row is not None and _ours(uuid, path, row):
                path.unlink(missing_ok=True)
