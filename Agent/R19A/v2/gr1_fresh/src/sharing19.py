"""Read-only A-side admission alongside R19B memory_shared_v1 workers."""
from pathlib import Path
import json,ast
from functools import lru_cache
import datetime as dt
import os
import re
import time

from base19 import AGENT, V1, maybe, read, sha
from pressure19 import cooled, required

B = AGENT / 'R19B/v2'
LOCKS = V1 / 'control/gpu_locks'
PROC = Path('/proc')
R14 = AGENT / 'R14C/STATUS.json'
DOMAINS = ('robotwin', 'robocasa_gr1')
POLICY = 'memory_shared_v1'
FLOORS = dict(train=10100, ahead_gr1=5200, ahead_twin=6144, text=5700, text_resident=14500)
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError)


def _need(condition, why):
    if not condition:
        raise ValueError(why)


def _fresh(stamp):
    value = dt.datetime.fromisoformat(stamp)
    return value.tzinfo is not None and 0 <= time.time() - value.timestamp() < 180


def _identity(path):
    st = path.stat()
    return os.major(st.st_dev), os.minor(st.st_dev), st.st_ino


def _holders(path, lines):
    """Check the exact filesystem device and inode, including simultaneous readers."""
    key = _identity(path)
    found = []
    for line in lines:
        row = line.split()
        if len(row) < 8 or row[1] == '->':
            continue
        major, minor, ino = row[5].split(':')
        if (int(major, 16), int(minor, 16), int(ino)) == key:
            _need(row[1:3] == ['FLOCK', 'ADVISORY'] and row[6:8] == ['0', 'EOF'], 'unexpected lock')
            found.append((int(row[4]), row[3]))
    return sorted(found)


def _proc(pid):
    _need(type(pid) is int and pid > 1, 'invalid process')
    fields = (PROC / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    _need(fields[0] not in ('Z', 'X', 'x'), 'dead process')
    return int(fields[1]), fields[19]


def _on_device(record, dev):
    for g in record['devices']:
        if g['id'] == dev['id'] or g['uuid'] == dev['uuid']:
            _need((g['id'], g['uuid']) == (dev['id'], dev['uuid']), 'B physical identity changed')
            return True
    return False


def _budget(rec, floors):
    role = rec['kind']
    _need(rec['domain'] in DOMAINS and role in ('ahead','text','train','fill'), 'unsupported B device role')
    if role in ('ahead','fill'):
        role='ahead'
        role += '_gr1' if rec['domain'] == 'robocasa_gr1' else '_twin'
    if role == 'text' and '--resident' in rec.get('args', ()):
        role = 'text_resident'
    floor = max(FLOORS[role], floors.get(role, 0))
    if rec['kind']=='fill':floor+=2048
    peak = rec.get('peak_mib', 0)
    _need(type(peak) is int and peak >= 0 and type(floor) is int, 'invalid B reservation')
    # Match resource19.capacity, including the transient period before the first heartbeat.
    return max(floor - 2100, peak, int(rec.get('limit_mib',0)))


def _supervisor(rec):
    sup = rec['supervisor']
    _proc(sup)
    parent = PROC / str(sup)
    _need((parent/'cwd').resolve(strict=True) == B, 'wrong B working directory')
    cmd = (parent/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    index = next((i for i, v in enumerate(cmd) if v in ('src/job19.py', str(B/'src/job19.py'))), None)
    _need(index is not None and cmd[index+1:index+3] == [rec['domain'],rec['kind']]
          and json.loads(cmd[index+3]) == rec['devices'], 'wrong B supervisor or devices')
    return cmd[index+4:]


def _verify(rec, lines, release):
    sup, pid = rec['supervisor'], rec['pid']
    _need(rec['device_policy'] == POLICY, 'legacy B supervisor')
    _need(rec['since'] >= dt.datetime.fromisoformat(release['time']).timestamp(), 'retiring B worker')
    heartbeat = rec.get('heartbeat', rec['start'])
    _need(_fresh(heartbeat), 'stale B job')
    _need(_supervisor(rec) == rec['args'] and _proc(pid)[0] == sup, 'wrong B launcher')
    task = B/'control'/(rec['domain']+'-'+rec['kind']+'.lock')
    _need(task == Path(rec['task_lease']) and _holders(task,lines) == [(sup,'WRITE')], 'B task lease')
    # Validate the launched program, not only the new code on disk.
    wanted = {b'R19_JOB':rec['job'], b'R19B_DEVICE_POLICY':POLICY,
              b'CUDA_VISIBLE_DEVICES':','.join(g['uuid'] for g in rec['devices'])}
    fields = (PROC/str(pid)/'environ').read_bytes().split(b'\0')
    actual = {k:v.decode() for x in fields for k,_,v in [x.partition(b'=')] if k in wanted}
    _need(actual == wanted, 'B process policy, job or device mismatch')


@lru_cache(None)
def _semantics(job,resources):
    # Check the live release condition, independent of unrelated changes to B job types.
    tree=ast.parse(resources)
    code=ast.parse(job)
    proc=next((x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='pressure'),None)
    _need(proc is not None,'B pressure check absent')
    actual=ast.dump(ast.Module(body=proc.body,type_ignores=[]))
    expected=ast.dump(ast.parse("free=g['free_mib']\nreturn free<640 or (free<1750 and count>=3)"))
    _need(actual==expected,'unreviewed B pressure criteria')
    nodes=list(ast.walk(code))
    _need(all('R19A' not in str(x.value) for x in nodes if isinstance(x,ast.Constant)), 'identity-based B release')
    _need(any(isinstance(x,ast.If) and ast.unparse(x.test)=='pressure(g, rec, low[i])' for x in nodes),'B pressure branch')
    _need(any(isinstance(x,ast.Assign) and ast.unparse(x).startswith('POLICY = ') and getattr(x.value,'value',None)==POLICY for x in tree.body),'B protocol version')
    return True

def _deployment():
    release=read(B/'control/sharing_start.json')
    _need(release['policy']==POLICY,'B sharing not enabled')
    if any(sha(B/'src'/name)!=release['source'][name] for name in ('job19.py','resource19.py')):
        try:_semantics((B/'src/job19.py').read_text(),(B/'src/resource19.py').read_text())
        except SyntaxError as exc:raise ValueError('B update in progress') from exc
    return release


def _records(dev):
    recs = []
    for path in (B/'control').glob('*.active'):
        rec = read(path)
        if _on_device(rec, dev):
            _need(path.stem == rec['domain']+'-'+rec['kind'], 'B task file mismatch')
            recs.append(rec)
    status = maybe(B/'STATUS.json')
    recent = status and _fresh(status['heartbeat'])
    allocation = status.get('allocation',{}) if recent else {}
    known = {r['supervisor'] for r in recs}
    plans = [j for j in allocation.get('launching',[]) if _on_device(j,dev)
             and j['supervisor'] not in known and (PROC/str(j['supervisor'])).is_dir()]
    if plans:
        _need(allocation.get('device_policy') == POLICY, 'old B plan')
    return recs, plans, status.get('minimum_mib',{}) if recent else {}


def _headroom(dev):
    recs, plans, floors = _records(dev)
    workers = [p for p in dev['jobs'] if p['owner'] == 'R19B']
    if not recs and not plans and not workers:
        return 0
    release = _deployment()
    lines = (PROC/'locks').read_text().splitlines()
    budgets = {}
    used = {}
    supervisors = set()
    for rec in recs:
        pid, sup = rec['pid'], rec['supervisor']
        _need(pid not in budgets and sup not in supervisors, 'duplicate B ownership')
        _verify(rec, lines, release)
        budgets[pid] = _budget(rec, floors)
        used[pid] = 0
        supervisors.add(sup)
    seen = set()
    for p in workers:
        pid = p['pid']
        _need(pid not in seen and p['kind'] in ('C','C+G'), 'duplicate or non-compute B context')
        seen.add(pid)
        # B counts the launcher and its direct DDP ranks, per device and per job.
        root = pid if pid in budgets else _proc(pid)[0]
        _need(root in budgets and (pid == root or p['ppid'] == root), 'unmatched B GPU process')
        match = re.fullmatch(r'(\d+) MiB', p['memory'])
        _need(match, 'unknown B device memory')
        used[root] += int(match[1])
    _need(sum(used.values()) <= dev['used_mib'], 'inconsistent B memory sample')
    extra = sum(max(0, peak - used[pid]) for pid,peak in budgets.items())
    # STATUS may announce a launcher just before it writes its .active receipt.
    for plan in plans:
        _need(plan['supervisor'] not in supervisors, 'duplicate B launch')
        supervisors.add(plan['supervisor'])
        extra += _budget(dict(plan,args=_supervisor(plan)),floors)
    return extra


def peer_headroom(dev):
    """Sum uncharged B peak MiB only. Existing A processes and locks are accounted separately."""
    try:
        return _headroom(dev)
    except ERRORS as exc:
        raise ValueError(str(exc) or type(exc).__name__) from exc


def _own_lock(dev,holding):
    lock = LOCKS/(dev['uuid']+'.lock')
    _need(not lock.is_symlink(), 'symlink UUID lock')
    expected = [(os.getpid(),'READ')] if holding else []
    for row in dev['locks']:
        pid,name = row.split(maxsplit=1)
        _need(Path(name.strip()) == lock and (int(pid),'READ') in expected, 'conflicting device lease')
    owners = _holders(lock,(PROC/'locks').read_text().splitlines()) if lock.exists() else []
    _need(owners == expected, 'missing or conflicting A-only shared lease')


def sharing_reason(dev,job,holding=False):
    """For A's first job on a B card. A-on-A admission separately calls peer_headroom."""
    try:
        d,stage = job['domain'],job['stage']
        _need(d in DOMAINS and stage in ('score','gate','pilot','text','placement','textbench'), 'scope or exclusive timing')
        if d == 'robocasa_gr1':
            _need(dev['id'] != 2 and stage in ('score','gate','placement','pilot','text','textbench'), 'GR1 exclusion')
        else:
            _need(stage != 'placement', 'GR1 placement only')
        _need(re.fullmatch(r'GPU-[a-fA-F0-9-]+',dev['uuid']) and dev['mode']=='Default', 'invalid GPU')
        _need(dev['reserved'] in (None,False,'R19B'), 'foreign reservation')
        _need(all(p['owner'] in ('external','R19B') for p in dev['jobs']), 'other protected job')
        reserve = maybe(R14)
        if reserve.get('deadline') and not reserve.get('accepted'):
            if dt.datetime.fromisoformat(reserve['deadline']).timestamp() > time.time():
                _need(str(dev['id']) not in reserve.get('owners', {}), 'R14 reservation')
        _need(cooled(dev), 'device cooling down')
        a_mib = required(job,dev)
        _need(dev['free_mib'] >= a_mib, 'insufficient free memory')
        _own_lock(dev,holding)
        need = a_mib + peer_headroom(dev)
        _need(dev['free_mib'] >= need, f'need {need} MiB including B headroom')
        return 'OK'
    except ERRORS as exc:
        return str(exc) or type(exc).__name__


def shared_candidate(dev,job,holding=False):
    """Call before LOCK_SH|LOCK_NB, then with holding=True on a new device sample."""
    return sharing_reason(dev,job,holding) == 'OK'
