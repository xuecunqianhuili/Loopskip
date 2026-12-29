"""In-memory/small scratch checks and an optional single read-only GR1 training batch."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import raw_cache19 as rgb


def synthetic(root):
    import domain_cache as old
    lengths = np.array([50, 1])
    offsets = np.array([0, 50, 51])
    wanted = np.zeros(51, bool)
    wanted[[0,12,36,50]] = True
    slots = np.full(51, -1, dtype=np.int64)
    slots[wanted] = [0,1,2,0]
    legacy = root/'legacy'
    vectors = np.arange(51*2*29, dtype=np.float32).reshape(51,2,29)
    events = []
    identity = dict(revision='synthetic', format=rgb.FORMAT, domain=rgb.DOMAIN)

    def image(e, t):
        return np.full((256,256,3), 60*e+t, dtype=np.uint8)

    for e in range(2):
        path = old.episode_file(legacy,e)
        path.parent.mkdir(parents=True,exist_ok=True)
        data = [image(e,t).tobytes() for t in range(lengths[e]) if wanted[offsets[e]+t]]
        path.write_bytes(b''.join(data)+b''.join(sha256(a).digest() for a in data))
    first = old.episode_file(legacy,0)
    before = old.sha(first)
    ds = SimpleNamespace(lengths=lengths, text=np.array([[7,0],[8,0]]), revision='synthetic',
                         paths=lambda e: (first, old.episode_file(legacy,e)))

    def decode(video, ids):
        events.append(tuple(ids))
        return {i:image(int(video.stem), i) for i in ids}

    def check(reader, items):
        rows = reader.read_many(ds,items)
        assert len(rows) == len(items)
        for (e,t), row in zip(items, rows):
            assert np.array_equal(row['image'],image(e,t))
            if t+12 < lengths[e]:
                assert np.array_equal(row['future'],image(e,t+12))
            else:
                assert row['future'] is None
            assert row['prompt_id'] == 7+e
            assert np.array_equal(row['state'],vectors[offsets[e]+t,0])
            target = [vectors[offsets[e]+min(t+k, lengths[e]-1),1] for k in range(32)]
            assert np.array_equal(row['action'],target)

    layout = (legacy, {}, offsets, wanted, slots)
    with patch.object(old,'layout',return_value=layout), patch.object(old,'VECTORS',first), \
         patch.object(old,'vector_table',return_value=vectors):
        reader = rgb.Reader(old,decode,root,identity,writable=True,reserve=0)
        items = [(0,0),(1,0),(0,12),(0,24),(0,48),(0,1),(0,13),(0,1)]
        check(reader,items)
        assert events == [(24,), (48,), (1,13), (25,)]
        path = reader.folder/'00/00000.rgb'
        assert not (reader.folder/'00/00001.rgb').exists()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _:check(reader,[(0,2)]), range(8)))
        assert events.count((2,14)) == 1
        with path.open('r+b') as f:
            for t in (0,12,36):
                f.seek(50*rgb.FRAME+t*32)
                assert f.read(32) == bytes(32)
            f.seek(2*rgb.FRAME)
            f.write(b'X')
            # Leave a torn commit tag as well as a corrupted payload.
            f.seek(50*rgb.FRAME+14*32)
            f.write(bytes(5))
        check(reader,[(0,2)])
        assert events[-1] == (2,14) and reader.stats()['damaged_frames'] == 2
        assert old.sha(first) == before
        prior = old.sha(path)
        reader.reserve = 1<<62
        check(reader,[(0,4)])
        assert old.sha(path) == prior and reader.stats()['low_space'] == 1
        readonly = rgb.Reader(old,decode,root,identity)
        check(readonly,items)
        assert readonly.stats().get('seeks',0) == 0 and old.sha(path) == prior
        reader.reserve = 0
        with patch.object(rgb.os,'pwrite',side_effect=OSError('simulated full disk')):
            check(reader,[(0,3)])
        assert reader.stats()['write_errors'] == 2 and old.sha(path) == prior
        with first.open('r+b') as f:
            f.seek(rgb.FRAME)
            f.write(b'X')
        try:
            check(reader,[(0,12)])
        except ValueError as exc:
            assert 'legacy RGB integrity' in str(exc)
        else:
            raise AssertionError('accepted damaged legacy frame')
        return dict(status='PASS', concurrent_requests=8, concurrent_decodes=1,
                    mixed_pairs=True, order_and_duplicates=True, old_slots_unwritten=True,
                    terminal_padding=True, torn_tag_and_corruption_recovered=True,
                    space_guard=True, write_error_fallback=True, legacy_damage_rejected=True,
                    bytes_allocated=path.stat().st_blocks*512, logical_bytes=path.stat().st_size,
                    counters=reader.stats())


def one_batch():
    import data19 as d
    import domain_data as src
    reader = rgb.make_reader(writable=False)
    ds = src.Dataset()
    k = d.position()
    assert d.SWITCH <= k < d.END and d.packet(k).exists()
    meta = d.read(d.packet(k))
    known = d.pk.readpacket(k)
    win = d.pk.windows()[known['position']]
    items = [(int(row['episode']),int(row['t'])) for row in win]
    assert len(items) == d.GB == 128
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        parts = [items[i:i+4] for i in range(0,len(items),4)]
        rows = [v for group in pool.map(lambda a:reader.read_many(ds,a),parts) for v in group]
    seconds = time.monotonic()-began
    assert np.array_equal([v['future'] is not None for v in rows],win['future'])
    hashes = {}
    for name in ('image','future','action','state','prompt_id'):
        actual = np.stack([v[name] for v in rows if v[name] is not None])
        assert actual.shape == known[name].shape and actual.dtype == known[name].dtype
        assert actual.tobytes() == known[name].tobytes(), name
        hashes[name] = sha256(actual.tobytes()).hexdigest()
    assert not reader.stats().get('written',0)
    return dict(status='PASS', batch=k, size=d.GB, future_count=len(known['future']), seconds=seconds,
                threads=2, identity=reader.identity, signature=reader.signature, packet_sha256=meta['sha256'],
                raw_key=meta['key'], hashes=hashes, counters=reader.stats(), writable=False)


def main():
    assert __debug__ and os.environ['BENCH']==rgb.DOMAIN and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sys.argv[1:] in ([], ['--one-batch'])
    checks = rgb.ROOT/'checks'
    with tempfile.TemporaryDirectory(prefix='raw_cache19-',dir=checks) as scratch:
        result = synthetic(Path(scratch))
    print('Synthetic:',json.dumps(result,sort_keys=True),flush=True)
    if sys.argv[1:]:
        import data19 as d
        path = checks/'raw_cache19.json'
        if path.exists():
            raise RuntimeError('prior proof retained; no second real batch requested')
        batch = one_batch()
        print('Read only:',json.dumps(batch,sort_keys=True),flush=True)
        d.write(path,dict(status='PASS',time=d.stamp(),domain=rgb.DOMAIN,adapter_sha256=rgb.ADAPTER_SHA,
                          test_sha256=d.sha(__file__),cpu_only=True,formal_updates=0,
                          synthetic=result,batch=batch),True)


if __name__=='__main__':
    main()
