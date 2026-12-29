"""Short shared admission transaction. A owns A.json and only reads B.json."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import tempfile
import threading
import time

from base19 import V1, canon, check, now, read
import sharing19 as peer


LOCKS = V1 / 'control/gpu_locks'
GUARD = 3000
_state = threading.local()


def _held():
    pid, fd = getattr(_state, 'owner', (None, None))
    check(pid == os.getpid(), 'publish requires admission.lock')
    st = os.fstat(fd)
    check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and
          os.path.samestat(st, (LOCKS/'admission.lock').lstat()), 'changed admission.lock')


@contextmanager
def transaction():
    """Nonblocking, process-local lifetime. Never pass this fd to the GPU process."""
    if hasattr(_state, 'owner'):
        raise BlockingIOError('nested admission transaction')
    fd = os.open(LOCKS/'admission.lock', os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _state.owner = (os.getpid(), fd)
        try:
            _held()
            yield
        finally:
            del _state.owner
    finally:
        os.close(fd)


def _mib(n):
    check(type(n) is int and n >= 0, 'invalid memory reservation')
    return n


def _charged(live, devices):
    """Count each NVML PID once on the device of its supervising process."""
    if devices is None:
        return {r['pid']: _mib(r.get('used_mib', 0)) for r in live}
    supervised = {}
    for rec in live:
        for pid in (rec['pid'], rec.get('worker_pid')):
            if pid:
                check(pid not in supervised, 'duplicate A job process')
                supervised[pid] = rec
    used = {}
    for dev in devices:
        for proc in dev.get('jobs', ()):
            if proc['owner'] != 'R19A':
                continue
            pid = proc['pid']
            for _ in range(32):
                if pid in supervised:
                    rec = supervised[pid]
                    check(rec['device']['uuid'] == dev['uuid'], 'A device mismatch')
                    key = rec['pid'], proc['pid']
                    value, unit = proc['memory'].split()
                    check(unit == 'MiB', 'unrecognised NVML memory unit')
                    used[key] = max(used.get(key, 0), _mib(int(value)))
                    break
                if not pid or pid <= 1:
                    break
                try:
                    pid = proc['ppid'] if pid == proc['pid'] else peer._proc(pid)[0]
                except (OSError, ValueError):
                    break  # An exited process gets no credit against a reservation.
    return {r['pid']: sum(m for (sup, _), m in used.items() if sup == r['pid']) for r in live}


def _document(live, devices):
    from pairlease19 import live_budget
    live = sorted(live, key=lambda rec: (rec['device']['uuid'], rec['pid']))
    devices = list(devices) if devices is not None else None
    charged = _charged(live, devices)
    jobs, gpus = [], {}
    check(len(charged) == len(live), 'duplicate A supervisor')
    for dev in devices or ():
        uid = dev['uuid']
        check(uid not in gpus, 'duplicate A inventory UUID')
        gpus[uid] = dict(id=dev['id'], uuid=uid, free_mib=dev.get('free_mib'),
                         budget_mib=0, used_mib=0, extra_mib=0, exclusive=False, supervisors=[])
    for rec in live:
        spec, dev, sup = rec['job'], rec['device'], rec['pid']
        stage = spec['stage']
        check(spec['domain'] == 'robocasa_gr1' and stage in ('gate','score','placement','timing','pilot','text','textbench'),
              'unexpected A admission')
        uid, index = dev['uuid'], dev['id']
        used = charged[sup]
        peak = max(used, _mib(rec.get('peak_mib', 0)), _mib(live_budget(rec, dev)))
        exclusive = stage == 'timing'
        row = dict(id=index, uuid=uid, domain=spec['domain'], kind=stage,
                   job=f"A-{sup}-{rec['birth']}", supervisor=sup, birth=rec['birth'],
                   pid=rec.get('worker_pid'), exclusive=exclusive,
                   budget_mib=peak, used_mib=used, extra_mib=peak-used,
                   devices=[dict(id=index,uuid=uid)])
        jobs.append(row)
        check(devices is None or uid in gpus, 'missing A inventory UUID')
        gpu = gpus.setdefault(uid, dict(id=index, uuid=uid, budget_mib=0, used_mib=0,
                                        extra_mib=0, exclusive=exclusive, supervisors=[]))
        check(gpu['id'] == index and (not gpu['supervisors'] or not (exclusive or gpu['exclusive'])),
              'A timing or device conflict')
        gpu['exclusive'] = exclusive
        gpu['supervisors'].append(sup)
        for field in ('budget_mib','used_mib','extra_mib'):
            gpu[field] += row[field]
    for gpu in gpus.values():
        gpu['uncommitted_mib'] = gpu['extra_mib']
    stamp, unix = now(), time.time()
    return dict(version=1, owner='A', domain='robocasa_gr1', policy=peer.POLICY, publisher=os.getpid(),
                time=stamp, heartbeat=stamp, unix=unix, expires=unix+180,
                share_ready=True, peer_share_ready=peer_ready(), reserve_mib=GUARD,
                gpu_uuids=[u for u,g in gpus.items() if g['supervisors']],
                jobs=jobs, active=[r for r in jobs if r['pid']], launching=[r for r in jobs if not r['pid']],
                gpus=gpus, uncommitted_mib={u:g['extra_mib'] for u,g in gpus.items()})


def publish(live, devices=None):
    """Publish all A reservations, including a new supervisor before worker startup."""
    _held()
    doc = _document(live, devices)
    target = LOCKS/'A.json'
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=LOCKS, prefix='.A-', delete=False) as f:
            tmp = Path(f.name)
            f.write((canon(doc)+'\n').encode())
            f.flush()
            os.fsync(f.fileno())
        _held()
        check(not target.is_symlink(), 'invalid A.json')
        os.replace(tmp, target)
        directory = os.open(LOCKS, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return doc


def _peer_document():
    path = LOCKS/'B.json'
    check(not path.is_symlink(), 'invalid B.json')
    try:
        doc = read(path)
    except FileNotFoundError:
        return None
    check(isinstance(doc, dict) and doc.get('owner') == 'B' and doc.get('policy') == peer.POLICY
          and doc.get('domain') == 'robocasa_gr1', 'unexpected B admission policy')
    if doc.get('share_ready') is not True or doc['expires'] <= time.time() or not peer._fresh(doc['heartbeat']):
        return None
    return doc


def peer_ready():
    """A stale or absent heartbeat is never evidence of joint admission."""
    try:
        return _peer_document() is not None
    except peer.ERRORS:
        return False


def pending_extra(dev):
    """Only count B reservations which sharing19 does not yet see on this UUID."""
    try:
        return _pending_extra(dev)
    except peer.ERRORS as exc:
        raise ValueError(str(exc) or 'invalid B reservation') from exc


def _pending_extra(dev):
    doc = _peer_document()
    if doc is None:
        return 0
    rows = doc['active'] + doc['launching']
    check(isinstance(rows, list), 'unsupported B reservation layout')
    active, launching, floors = peer._records(dev)
    known = {r['supervisor'] for r in active + launching}
    pending, published = {}, {}
    for item in doc.get('jobs', ()):
        if item['uuid'] == dev['uuid']:
            check(item['id'] == dev['id'] and not item['exclusive'], 'B device reservation mismatch')
            amount = _mib(item['extra_mib'])
            check(_mib(item['budget_mib']) == _mib(item['used_mib'])+amount, 'B budget mismatch')
            sup = item['supervisor']
            published[sup] = max(amount, published.get(sup, 0))
    for row in rows:
        if not peer._on_device(row, dev):
            continue
        sup = row['supervisor']
        check(type(sup) is int and sup > 1 and row['domain'] == 'robocasa_gr1', 'invalid B supervisor')
        if sup in known or not (peer.PROC / str(sup)).is_dir():
            continue
        # B publishes pending supervisors before writing STATUS. A launch can
        # appear in both snapshots or have exited since the last publication.
        args = peer._supervisor(row)
        record = dict(row, args=args, peak_mib=row.get('peak_mib') or 0,
                      limit_mib=row.get('limit_mib') or 0)
        pending[sup] = max(peer._budget(record, floors), published.get(sup,0), pending.get(sup,0))
    return sum(pending.values())
