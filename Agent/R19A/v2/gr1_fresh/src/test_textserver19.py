"""Private CPU test endpoints. Run with CUDA_VISIBLE_DEVICES='' and Python -B."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import textserver19 as ts


def wrapper():
    # Use the exact wrapper currently in request19.py without importing the policy,
    # simulators, CUDA graph backend or evaluation entry points.
    source = Path(__file__).with_name('request19.py')
    cls = next(node for node in ast.parse(source.read_bytes()).body
               if isinstance(node,ast.ClassDef) and node.name=='RequestText')
    scope = {'check':ts.check}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),scope)
    return scope['RequestText']


def raw(x):
    import torch
    return x.view(torch.uint8).numpy().tobytes()


class Fixture:
    cache_dir = None

    def __init__(self):
        self.memo = {}
        self.invocations = 0

    def __call__(self,prompt):
        import torch
        if self.memo:
            raise AssertionError('unexpected cache')
        self.invocations += 1
        c = torch.zeros((128,4096),dtype=torch.bfloat16)
        c[0,:3] = torch.tensor([len(prompt),-0.,1.5],dtype=torch.bfloat16)
        m = torch.arange(128)<1
        self.memo[prompt] = (c,m)
        return self.memo[prompt]


@contextmanager
def server():
    source = Fixture()
    instance = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(dir=ts.A/'tmp',prefix='test-t5-') as root, \
            patch.object(ts,'CONTROL',Path(root)), patch('builtins.print'):
        errors = []
        def run():
            try:
                ts._serve(source,dict(uuid='CPU-fixture'),instance)
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=run,daemon=True)
        thread.start()
        try:
            end=time.monotonic()+3
            while not ts.ready() and not errors and time.monotonic()<end:
                time.sleep(0.01)
            if errors:
                raise errors[0]
            if ts.ready() is None:
                raise AssertionError('CPU service did not start')
            yield source
        finally:
            (ts.CONTROL/('stop_text.'+instance)).touch()
            thread.join(timeout=4)
            if thread.is_alive() or ts.ready() is not None:
                raise AssertionError('CPU server shutdown failed')
            if errors:
                raise errors[0]


class TextServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise RuntimeError('CPU-only fixture requires CUDA_VISIBLE_DEVICES=""')
        import torch
        torch.set_num_threads(1)

    def test_fresh_byte_identity(self):
        prompt = 'Reheat the dish — 微波炉'
        with server() as source:
            client = ts.Client()
            request = wrapper()(client)
            x = request(prompt)
            prior = client.last
            y = request(prompt)
            self.assertEqual(source.invocations,2)
            self.assertEqual(request.calls,2)
            self.assertFalse(source.memo or client.memo)
            self.assertNotEqual(prior['nonce'],client.last['nonce'])
            self.assertGreater(client.last['request_id'],prior['request_id'])
            self.assertGreaterEqual(client.last['round_trip_s'],client.last['encode_s'])
            for i,expected in enumerate(Fixture()(prompt)):
                self.assertEqual(raw(x[i]),raw(expected))
                self.assertEqual(raw(y[i]),raw(expected))
                self.assertNotEqual(x[i].data_ptr(),y[i].data_ptr())
                self.assertEqual(hashlib.sha256(raw(expected)).hexdigest(),client.last['output'][i]['sha256'])
            self.assertEqual(hashlib.sha256(raw(y[0])+raw(y[1])).hexdigest(),client.last['output_sha256'])

    def test_independent_clients(self):
        with server() as source:
            def call(i):
                obj = ts.Client()
                wrapper()(obj)('identical')
                return obj.last
            with ThreadPoolExecutor(max_workers=4) as pool:
                out = list(pool.map(call,range(8)))
            self.assertEqual(sorted(r['request_id'] for r in out),list(range(1,9)))
            self.assertEqual(len({r['nonce'] for r in out}),8)
            self.assertEqual(len({r['output_sha256'] for r in out}),1)
            self.assertEqual(source.invocations,8)
            self.assertFalse(source.memo)

    def test_replay_and_size(self):
        with server() as source:
            old = ts.Client()
            first = old('one')
            self.assertIs(old.memo['one'],first)
            with self.assertRaises(ValueError):
                old('one')
            old.memo.clear()
            for replay in (True,False):
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
                    sock.settimeout(2)
                    sock.connect(ts.ready()['socket'])
                    data = ts._receive(sock,ts.HELLO.size,time.monotonic()+2)
                    _,_,nonce = ts.HELLO.unpack(data)
                    bad = bytes.fromhex(old.last['nonce']) if replay else nonce
                    sock.sendall(ts.REQUEST.pack(ts.MAGIC,bad,3 if replay else ts.MAX_PROMPT+1))
                    self.assertEqual(sock.recv(1),b'')
            self.assertEqual(source.invocations,1)
            wrapper()(old)('two')
            self.assertEqual(source.invocations,2)

    def test_corrupt_response(self):
        def corrupt(sock,encoder,request,index):
            _,nonce,_,digest = request
            sock.sendall(ts.RESPONSE.pack(ts.MAGIC,nonce,index,1,digest,b'x'*32))
            sock.sendall(b'\x00'*ts.PAYLOAD)
        with server(), patch.object(ts,'_respond',corrupt):
            obj = ts.Client()
            with self.assertRaisesRegex(ValueError,'checksum'):
                wrapper()(obj)('test')
            self.assertFalse(obj.memo or obj.last)

    def test_stop_and_stale(self):
        with server():
            client = ts.Client()
            marker = ts.CONTROL/'text_ready.json'
            rec = ts.ready()
            ts.write(marker,dict(rec,birth='invalid'))
            self.assertIsNone(ts.ready())
            ts.write(marker,rec)
            (ts.CONTROL/'stop_text').touch()
            self.assertIsNone(ts.ready())
            with self.assertRaises(ConnectionError):
                client('stopped')
        with server():
            with self.assertRaises(ConnectionError):
                client('different service')

    def test_short_timeout(self):
        left,right = socket.socketpair()
        with left,right:
            left.sendall(b'abc')
            with self.assertRaises(TimeoutError):
                ts._receive(right,6,time.monotonic()+0.02)
            left.close()
            with self.assertRaises(EOFError):
                ts._receive(right,3,time.monotonic()+1)

    def test_clear_on_encoder_error(self):
        class BadEncoder(Fixture):
            def __call__(self, prompt):
                self.memo[prompt]=None
                raise RuntimeError('fixture failure')
        encoder = BadEncoder()
        with self.assertRaisesRegex(RuntimeError,'fixture failure'):
            ts._encode(encoder,'fail')
        self.assertFalse(encoder.memo)


if __name__=='__main__':
    if 'torch' in sys.modules:
        raise AssertionError('supervisor import loaded torch')
    unittest.main(verbosity=2)
