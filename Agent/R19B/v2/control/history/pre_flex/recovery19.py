"""Reconcile R19B v2 metadata under the caller's exclusive formal.lock.

No training, decoding, forward passes or historical writes. A payload never
certifies itself. A missing seal requires an independent prior digest pair.
An EMA can always be regenerated from its own verified online checkpoint.
"""
import json
import os
import re
import shutil
import time

import state19 as s
from storage13 import loadpt


def _record(path):
    try:
        value = s.read(path)
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError, UnicodeError):
        return {}


def _indices(n):
    """Look only at known paths, never at a file name supplied by a damaged index."""
    rows = [_record(s.CK / name) for name in ('latest.json', 'previous.json')]
    rows.append(_record(s.C / f'readback_{n:06}.json'))
    if n in s.MILESTONES:
        rows.append(_record(s.CK / f'epoch_{s.MILESTONES.index(n)+1}.json'))
    for path in (s.C / f'update_{n:06}.json', s.R / 'progress.json'):
        rows.append(_record(path).get('checkpoint'))
    return [p for p in rows if isinstance(p, dict) and p.get('step') == n
            and p.get('file') == f'update_{n:06}.pt']


def _online(n):
    path = s.CK / f'update_{n:06}.pt'
    anchors = [_record(path.with_suffix('.ok')), *_indices(n)]
    digest = s.sha(path)
    matches = [a for a in anchors if a.get('sha256') == digest and isinstance(a.get('state'), str)]
    s.require(matches, f'{path.name} lacks matching prior SHA-256')
    snap = loadpt(path)
    state = s.hashstate(snap)
    s.require(any(a['state'] == state for a in matches), f'{path.name} state hash mismatch')
    s.validate(snap, n)
    from flex19 import validate_layout
    validate_layout(snap)
    return dict(step=n, file=path.name, sha256=digest, state=state), snap


def _ledger(steps):
    """Check checkpoint boundaries before changing pointers. repair() checks every row."""
    if not steps:
        return
    pending = set(steps)
    with (s.D / 'logs/updates.jsonl').open('rb') as fh:
        for n, line in enumerate(fh, s.SWITCH + 1):
            if n not in pending:
                continue
            row = json.loads(line)
            s.require(line.endswith(b'\n') and row['step'] == row['global_step'] == n
                      and row['positions'] == n * s.GB and row['n'] == s.GB
                      and row['world'] == steps[n][1]['world'] and row['lr'] == s.rates(n)
                      and row['batch_plan'] == s.CFG['sha256']['windows.npy'],
                      f'checkpoint is inconsistent with training ledger at {n}')
            pending.remove(n)
            if not pending:
                return
    raise RuntimeError(f'committed checkpoint ledger rows missing: {sorted(pending)}')


def reconcile():
    """Return the last trusted effective step. Called after verify_source/check_switch."""
    s.require(__debug__ and s.read(s.C / 'contract.json') == s.contract(), 'unexpected training contract')
    backup = s.CK / 'recovery' / f'reconcile-{time.time_ns()}'
    actions = []

    def preserve(path, move=False):
        if not path.exists():
            return
        dest = backup / path.relative_to(s.D)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if move:
            os.replace(path, dest)
        else:
            shutil.copy2(path, dest)
        actions.append(dict(path=str(path.relative_to(s.D)), isolated=move))

    def restore_json(path, data):
        # Numeric equality alone accepts a corrupted floating-point step as
        # an integer, which the training reader correctly rejects.
        if json.dumps(_record(path), sort_keys=True) != json.dumps(data, sort_keys=True):
            preserve(path)
            s.write(path, data)
            actions.append(dict(restored=str(path.relative_to(s.D))))

    files = {}
    for path in s.CK.iterdir():
        match = re.fullmatch(r'(update|ema)_(\d{6})\.(pt|ok)', path.name)
        if match:
            n = int(match.group(2))
            s.require(s.SWITCH < n <= s.END and path.is_file() and not path.is_symlink(),
                      f'unexpected checkpoint entry {path}')
            files.setdefault(n, []).append(path)

    trusted, failures = {}, {}
    for n in sorted(files):
        if not (s.CK / f'update_{n:06}.pt').is_file():
            failures[n] = 'online checkpoint missing'
            continue
        try:
            trusted[n] = _online(n)
        except (ValueError, KeyError, AssertionError, TypeError, RuntimeError, EOFError) as exc:
            failures[n] = repr(exc)
    last = max(trusted, default=s.SWITCH)
    # An interrupted save may have written only the ledger. An archived
    # milestone or a later committed state must never be silently rolled back.
    required = {n for j, n in enumerate(s.MILESTONES, 1)
                if n <= last or (s.CK / f'epoch_{j}.json').exists()
                or (s.C / f'readback_{n:06}.json').exists() or _indices(n)}
    if s.END in required:
        final_regular = (s.END // 500) * 500
        required.update(n for n in (final_regular - 500, final_regular) if n > s.SWITCH)
    missing = sorted(required - trusted.keys())
    if missing:
        raise RuntimeError(f'required online snapshots unavailable {missing}, retained files: {failures}')
    if not trusted and (any(s.C.glob('readback_*.json')) or any(
            (s.CK / name).exists() for name in ('latest.json', 'previous.json'))):
        raise RuntimeError(f'no verifiable continuation checkpoint, retained files: {failures}')
    _ledger(trusted)

    for n, (ptr, snap) in trusted.items():
        path = s.CK / ptr['file']
        seal = dict(sha256=ptr['sha256'], state=ptr['state'], nbytes=path.stat().st_size)
        restore_json(path.with_suffix('.ok'), seal)
        s.load_pointer(ptr)
        ema = s.CK / f'ema_{n:06}.pt'
        payload = dict(step=n, ema=snap['ema'], signature=s.sig(snap['contract']), sha256=ptr['sha256'])
        expected = s.hashstate(payload)
        valid = False
        if ema.is_file():
            digest = s.sha(ema)
            known = [_record(ema.with_suffix('.ok')).get('sha256')]
            known.extend(p.get('ema_sha256') for p in _indices(n) if p.get('sha256') == ptr['sha256'])
            if digest in known:
                try:
                    valid = s.hashstate(loadpt(ema)) == expected
                except (ValueError, RuntimeError, EOFError):
                    pass
        if valid:
            restore_json(ema.with_suffix('.ok'), dict(sha256=digest, state=expected, nbytes=ema.stat().st_size))
        else:
            preserve(ema, True)
            preserve(ema.with_suffix('.ok'), True)
            digest = s.publish(ema, payload)['sha256']
            actions.append(dict(regenerated_ema=n))
        s.require(s.hashstate(s.checked(ema, True)) == expected, f'failed EMA readback at {n}')
        full = dict(ptr, ema=ema.name, ema_sha256=digest)
        if n in s.MILESTONES:
            restore_json(s.CK / f'epoch_{s.MILESTONES.index(n)+1}.json', full)
        receipt = s.C / f'readback_{n:06}.json'
        timestamp = _record(receipt).get('time')
        restore_json(receipt, dict(full, verified=True, permanent=n in s.MILESTONES,
                                   time=timestamp if isinstance(timestamp, str) else s.stamp(),
                                   world=snap['world']))

    # Quarantine orphan seals too. The signed writer refuses to overwrite a
    # .ok that still points at a missing payload, including on exact replay.
    for n in failures:
        for path in files[n]:
            preserve(path, True)
    for i, name in enumerate(('latest.json', 'previous.json')):
        path = s.CK / name
        if i < len(trusted):
            restore_json(path, trusted[sorted(trusted, reverse=True)[i]][0])
        elif path.exists():
            preserve(path, True)
    if actions:
        s.write(backup / 'reconciliation.json', dict(time=s.stamp(), step=last, actions=actions,
                                                     rejected=failures))
    recovered = s.repair()
    s.require(recovered == last, f'checkpoint changed during recovery: expected {last}, read {recovered}')
    return recovered
