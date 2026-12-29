"""On-demand GR1 RGB cache for gaps in the immutable R13B episode files.

Use make_reader(writable=True) once, before launching decode threads, and give
reader.read_many to the existing packet builder. The original read_many handles
all indices and ordering. Only its ds.read fallback can reach the new store.
"""
from collections import Counter
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
from threading import Lock

import numpy as np

DOMAIN = 'robocasa_gr1'
ROOT = Path(__file__).resolve().parents[1] / DOMAIN
FRAME = 256*256*3
RESERVE = 512*2**30
FORMAT = 'gr1-rgb24-gap-v1'
ADAPTER_SHA = sha256(Path(__file__).read_bytes()).hexdigest()


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _hash(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _array(data):
    return np.frombuffer(data, dtype=np.uint8).reshape(256, 256, 3).copy()


class _Dataset:
    """Do not mutate shared dataset instances or the historical modules."""
    def __init__(self, source, reader):
        self.source, self.reader = source, reader

    def __getattr__(self, key):
        return getattr(self.source, key)

    def read(self, e, t):
        return self.reader.miss(self.source, int(e), int(t))


class Reader:
    def __init__(self, cache, decode, base, identity, writable=False, reserve=RESERVE):
        self.cache, self.decode = cache, decode
        self.original = cache.read_many
        self.legacy, _, self.offsets, self.wanted, self.slots = cache.layout()
        self.identity = identity
        self.signature = _hash(identity)
        self.prefix = bytes.fromhex(self.signature)
        self.base = base
        self.folder = base / 'rgb_missing' / self.signature
        self.writable, self.reserve = writable, reserve
        self._counts, self._lock = Counter(), Lock()

    def count(self, name, amount=1):
        with self._lock:
            self._counts[name] += amount

    def stats(self):
        with self._lock:
            return dict(self._counts)

    def read_many(self, ds, items):
        _require(ds.revision == self.identity['revision'], 'GR1 dataset revision mismatch')
        items = list(items)
        self.count('requests', len(items))
        return self.original(_Dataset(ds, self), items)

    def _space(self):
        return shutil.disk_usage(self.base).free >= self.reserve + 2*FRAME + 16384

    @contextmanager
    def _file(self, ep):
        """One sparse inode per accessed episode. Separate open descriptions serialize threads too."""
        path = self.folder / f'{ep//1000:02}' / f'{ep:05}.rgb'
        fd = None
        write = False
        try:
            try:
                if not path.parent.resolve().is_relative_to(self.base.resolve()):
                    raise OSError('cache path escaped GR1 root')
                write = self.writable and self._space()
                if write:
                    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                elif self.writable:
                    self.count('low_space')
                flags = os.O_CREAT | os.O_RDWR if write else os.O_RDONLY
                fd = os.open(path, flags | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            except FileNotFoundError:
                write = False
            except OSError:
                if fd is not None:
                    os.close(fd)
                    fd = None
                self.count('open_errors')
                write = False
            yield fd, write
        finally:
            if fd is not None:
                os.close(fd)

    def _digest(self, ep, t, data):
        h = sha256(self.prefix + struct.pack('<II', ep, t))
        h.update(data)
        return h.digest()

    def _get(self, fd, ep, t, length):
        if fd is None:
            return None
        try:
            tag = os.pread(fd, 32, length*FRAME + t*32)
            if not tag or tag == bytes(32):
                return None
            data = os.pread(fd, FRAME, t*FRAME)
            if len(data) == FRAME and tag == self._digest(ep, t, data):
                return _array(data)
            self.count('damaged_frames')
        except OSError:
            self.count('read_errors')
        return None

    def _put(self, fd, ep, t, length, image):
        # The tag is a commit record. Torn or reordered writes are safe misses
        # because readers recheck the identity-bound digest on every access.
        data = memoryview(image).cast('B')
        tag = self._digest(ep, t, data)
        try:
            if (os.pwrite(fd, data, t*FRAME) != FRAME or
                    os.pwrite(fd, tag, length*FRAME + t*32) != 32):
                raise OSError('short RGB cache write')
            self.count('written')
        except OSError:
            self.count('write_errors')

    def _legacy_frames(self, path, start, end, ids):
        # Mixed pairs are the only case not served directly by domain_cache.
        hits = [i for i in ids if self.slots[start+i] >= 0]
        if not hits:
            return {}
        n = int(self.wanted[start:end].sum())
        result = {}
        with path.open('rb', buffering=0) as stream:
            fd = stream.fileno()
            _require(os.fstat(fd).st_size == n*(FRAME+32), f'legacy cache size {path}')
            for i in hits:
                slot = int(self.slots[start+i])
                data = os.pread(fd, FRAME, slot*FRAME)
                tag = os.pread(fd, 32, n*FRAME + slot*32)
                _require(len(data) == FRAME and sha256(data).digest() == tag,
                         f'legacy RGB integrity failure {path}, frame {i}')
                result[i] = _array(data)
        self.count('mixed_legacy_frames', len(hits))
        return result

    def miss(self, ds, ep, t):
        self.count('fallback_requests')
        start, end = map(int, self.offsets[ep:ep+2])
        length = end-start
        _require(length == ds.lengths[ep] and 0 <= t < length, 'GR1 sample boundary mismatch')
        legacy = self.cache.episode_file(self.legacy, ep)
        parquet, video = ds.paths(ep)
        if not (self.cache.VECTORS.is_file() and legacy.is_file() and parquet.is_file() and video.is_file()):
            # Preserve the dataset's own wait/verification policy for absent sources.
            self.count('native_fallback')
            return ds.read(ep, t)
        ids = [t, t+12] if t+12 < length else [t]
        images = self._legacy_frames(legacy, start, end, ids)
        with self._file(ep) as (fd, writable):
            missing = []
            for i in ids:
                if i in images:
                    continue
                _require(self.slots[start+i] < 0, 'refusing to duplicate a legacy frame')
                found = self._get(fd, ep, i, length)
                if found is None:
                    missing.append(i)
                else:
                    self.count('hits')
                    images[i] = found
            if missing:
                # Original presentation-time seek, color conversion and validation.
                decoded = self.decode(video, missing)
                _require(set(decoded) == set(missing), 'wrong decoded GR1 frame identifiers')
                self.count('seeks')
                self.count('decoded', len(missing))
                for i in missing:
                    image = decoded[i]
                    _require(image.shape == (256,256,3) and image.dtype == np.uint8 and image.flags.c_contiguous,
                             'unexpected GR1 RGB representation')
                    if writable:
                        self._put(fd, ep, i, length, image)
                    images[i] = image
        vec = self.cache.vector_table()[start:end]
        return dict(image=images[t], future=images.get(t+12), state=vec[t,0].copy(),
                    action=np.ascontiguousarray(vec[np.minimum(t+np.arange(32),length-1),1]),
                    prompt_id=int(ds.text[ep,0]))


def make_reader(*, writable=False):
    """Build before binding domain_cache.read_many in the GR1-only decoder process."""
    import domain_cache as cache
    import domain_data as data
    _require(__debug__ and os.environ.get('BENCH') == DOMAIN and not os.getenv('CUDA_VISIBLE_DEVICES'),
             'only the GR1 CPU decoder may use this adapter')
    _require(cache.BASE.resolve() == ROOT.parents[2]/'R13B'/DOMAIN and data.BASE == cache.BASE,
             'wrong source directory')
    _require(cache.read_many.__module__ == 'domain_cache', 'install the RGB reader only once')
    _require((ROOT/'cache').resolve() == ROOT/'cache', 'GR1 cache must remain inside this domain')
    checks = cache.BASE / 'checks'
    receipt = json.loads((checks/'framecache.json').read_bytes())
    corpus = json.loads((checks/'corpus_sha.json').read_bytes())
    switch = json.loads((ROOT/'checks/switch.json').read_bytes())
    pinned = switch['contract']['contract']
    folder, old, offsets, wanted, _ = cache.layout()
    _require(receipt['passed'] and receipt['revision'] == corpus['revision'] == data.REV == switch['revision']
             and folder.name == receipt['signature'] and pinned['data_sha'] == old['index_sha256']
             and len(offsets)-1 == receipt['episodes'] and int(wanted.sum()) == receipt['total_unique_rgb']
             and int(offsets[-1]) == switch['windows'] and cache.FRAME_BYTES == FRAME, 'legacy cache mismatch')
    for name in ('domain_cache.py', 'domain_data.py'):
        _require(cache.sha(cache.BASE/'src'/name) == pinned['source'][f'R13B/{DOMAIN}/src/{name}'],
                 'GR1 source changed: '+name)
    identity = dict(format=FORMAT, domain=DOMAIN, revision=data.REV, adapter_sha256=ADAPTER_SHA,
                    legacy_signature=folder.name, legacy_root=receipt['root_sha256'], camera=data.CAMERA,
                    index=old['index_sha256'], decoder=old['reader_sha256'], corpus=corpus['manifest_sha256'],
                    frame_bytes=FRAME, horizon=32, future=12)
    return Reader(cache, data.rgb_at, ROOT/'cache', identity, writable)
