"""CPU-only fixtures. No CUDA contexts, service endpoints, leases or on-disk receipts."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import os
import sys
import unittest
from unittest.mock import Mock, patch

import graphtext19 as gt


UID = 'GPU-00000000-0000-0000-0000-000000000001'
PROMPTS = ['first','second prompt']


def simulated():
    refs = {p:[p] for p in PROMPTS}
    rows = []
    for i,p in enumerate(gt._sequence(refs,PROMPTS)):
        order = ['graph','eager'] if i%2 else ['eager','graph']
        row = dict(order=order,prompt=gt.sig(p),parts=refs[p],byte_equal=True)
        for j,k in enumerate(order):
            n = i*2+j+1
            ns = 80000000 if k=='eager' else 20000000
            row[k] = dict(id=n,nonce=f'{n:032x}',encode_ns=ns,round_trip_ns=ns+5000000,
                          output_sha256=gt.sig(p),prompt_sha256=sha256(p.encode()).hexdigest())
        rows.append(row)
    return rows,refs


class GateTests(unittest.TestCase):
    def test_reference_inputs(self):
        gates = sorted((gt.CHECKS/'gates').glob('GPU-*.json'))
        self.assertTrue(gates)
        for p in gates:
            binding,refs,real = gt._inputs(p.stem)
            self.assertEqual((len(refs),len(set(real)),len(gt._sequence(refs,real))),(40,2,44))
            self.assertEqual(binding['uuid'],p.stem)
            self.assertEqual(gt._sequence(refs,real)[:4],real*2)

    def test_timings(self):
        rows,refs = simulated()
        summary = gt._summary(rows,refs,PROMPTS)
        self.assertEqual(summary['encode_ms']['speedup'],4.)
        self.assertEqual(summary['round_trip_ms']['graph']['p50'],25.)
        self.assertTrue(gt._benefit(summary))
        for r in rows:
            r['graph']['round_trip_ns'] = 86000000
        self.assertFalse(gt._benefit(gt._summary(rows,refs,PROMPTS)))

    def test_bad_proof(self):
        rows,refs = simulated()
        for key,data in [('id',2),('nonce',rows[2]['graph']['nonce']),('encode_ns',0),
                         ('round_trip_ns',1),('output_sha256',gt.sig('wrong')),
                         ('prompt_sha256',gt.sig('wrong'))]:
            changed = deepcopy(rows)
            changed[1]['graph'][key] = data
            with self.subTest(key=key), self.assertRaises(ValueError):
                gt._summary(changed,refs,PROMPTS)
        for bad in (rows[:-1],rows[::-1],rows[:2]+rows):
            with self.assertRaises(ValueError):
                gt._summary(bad,refs,PROMPTS)

    def test_gate_receipt(self):
        rows,refs = simulated()
        binding = dict(uuid=UID,gate='a'*64,graphtext19=gt.ENTRY)
        native = dict(uuid=UID,gate=binding['gate'],memo=False,t5_bytes=11*1024**3)
        mem = dict(allocated=11*1024**3,peak_allocated=12*1024**3,peak_reserved=13*1024**3)
        doc = dict(stage='textbench',binding=binding,status='PASS',scored=False,native=native,
                   B=1,dtype='torch.bfloat16',memory=dict(end=mem),pairs=rows,
                   replays=gt.WARMUP+len(rows),timing_ms=gt._summary(rows,refs,PROMPTS))
        path = gt._folder(UID)/'textbench-fixture.json'
        with patch.object(gt,'signed',return_value=doc),patch.object(gt,'sha',return_value='c'*64), \
             patch.object(gt,'_inputs',return_value=(binding,refs,PROMPTS)):
            self.assertEqual(gt.verify(path,UID)['sig'],gt.sig(doc))
            doc['replays'] -= 1
            with self.assertRaises(ValueError):
                gt.verify(path,UID)
            doc['replays'] += 1
            doc['memory']['end']['peak_reserved'] = 0
            with self.assertRaises(ValueError):
                gt.verify(path,UID)

    def test_no_publish_on_failure(self):
        with patch.dict(os.environ,{'R19A_LEASE':'fixture','CUDA_VISIBLE_DEVICES':UID}), \
             patch.object(gt.os,'umask'),patch.object(gt.server,'_private'), \
             patch.object(gt.server,'_stopped',return_value=False),patch.object(gt.socket,'socket'), \
             patch.object(gt,'_run',side_effect=ValueError('graph denied')), \
             patch.object(gt.server,'_serve') as serve:
            with self.assertRaisesRegex(ValueError,'denied'):
                gt.main(dict(stage='text',domain=gt.DOMAIN))
            serve.assert_not_called()

    def test_textbench_no_publish_or_production_socket(self):
        with patch.dict(os.environ,{'R19A_LEASE':'fixture','CUDA_VISIBLE_DEVICES':UID}), \
             patch.object(gt.os,'umask'),patch.object(gt.socket,'socket') as sock, \
             patch.object(gt,'_run') as run,patch.object(gt.server,'_serve') as serve:
            gt.main(dict(stage='textbench',domain=gt.DOMAIN))
            run.assert_called_once_with(UID,'textbench')
            sock.assert_not_called()
            serve.assert_not_called()

    def test_protocol_and_alternation(self):
        from test_textserver19 import Fixture
        e,g = Fixture(),Fixture()
        refs = {p:gt._parts(gt.server._encode(e,p)[0]) for p in PROMPTS}
        rows = []
        output = io.StringIO()
        with redirect_stdout(output):
            gt._pairs(e,g,dict(uuid=UID),refs,PROMPTS,rows)
        self.assertEqual(output.getvalue(),'')
        self.assertFalse(e.memo or g.memo)
        self.assertEqual((e.invocations,g.invocations),(8,6))
        gt._summary(rows,refs,PROMPTS)
        class Sticky(Fixture):
            def __call__(self,prompt):
                pair = super().__call__('first')
                self.memo.clear()
                self.memo[prompt] = pair
                return pair
        with self.assertRaisesRegex(ValueError,'reference mismatch'):
            gt._pairs(e,Sticky(),dict(uuid=UID),refs,PROMPTS,[])

    def test_one_fresh_replay_and_scratch_cleared(self):
        import torch
        f = gt.Forward.__new__(gt.Forward)
        f.ids = torch.zeros((1,128),dtype=torch.long)
        f.mask = torch.zeros((1,128),dtype=torch.bool)
        f.scratch = torch.zeros((1,128))
        f.graph = Mock()
        f.graph.replay.side_effect = lambda: f.scratch.copy_(f.ids*f.mask)
        f.calls = 0
        class Prompt:
            memo = {}
            encoder = object()
            cache_dir = None
            def __call__(self,p):
                ids = torch.full_like(f.ids,len(p))
                m = torch.arange(128)[None,:]<len(p)
                self.memo[p] = self.encoder(ids,m).clone(),m
                return self.memo[p]
        native = Prompt()
        with patch.object(gt,'Forward',return_value=f):
            graph = gt.GraphPrompt(native,'fixture')
        seen = []
        for p in PROMPTS*2:
            x,m = graph(p)
            seen.append(x)
            self.assertFalse(f.scratch.any())
            self.assertEqual(x[0,0].item(),len(p))
            self.assertEqual(m.sum().item(),len(p))
            with self.assertRaisesRegex(ValueError,'reuse'):
                graph(p)
            graph.memo.clear()
        self.assertEqual(f.graph.replay.call_count,4)
        self.assertEqual(len({x.data_ptr() for x in seen}),4)
        self.assertFalse(native.memo)
        with self.assertRaisesRegex(ValueError,'input mismatch'):
            f(f.ids.repeat(2,1),f.mask)


if __name__=='__main__':
    if 'torch' in sys.modules or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('Use a fresh Python process with CUDA_VISIBLE_DEVICES=""')
    unittest.main(verbosity=2)
