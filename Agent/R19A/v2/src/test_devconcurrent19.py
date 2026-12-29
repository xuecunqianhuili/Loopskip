"""In-memory scheduling and ledger checks. No model, simulator or disk fixtures."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dev200 as dev
import rollup


def job(items):
    return dict(domain=dev.D,stage='score',dev200={'split':dev.SPLIT},items=items,**items[0])


def task_key(item):
    return item['case'],item['cell'],item['start']


class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.done=set()
        for mock in (patch.dict(os.environ,{}),patch.object(dev,'_committed',return_value=self.done),
                     patch.object(dev,'lock_split',return_value={'split':dev.SPLIT})):
            mock.start()
            self.addCleanup(mock.stop)
        os.environ.pop('R19A_LEASE',None)

    def test_interleaved_pairs(self):
        a=job(dev.batch())
        b=job(dev.batch(exclude_cells={a['cell']}))
        self.assertEqual((a['cell'],b['cell']),(0,1))
        for j in (a,b):
            dev.envelope(j)
        self.assertNotEqual(dev.shard_key(a),dev.shard_key(b))
        with patch.dict(os.environ,R19A_LEASE=dev.shard_key(b)):
            dev.envelope(b)
            self.assertEqual(dev.batch(),b['items'])
            with self.assertRaises(ValueError):
                dev.envelope(a)
            self.done.add(task_key(b['items'][0]))
            self.assertEqual(dev.batch(),b['items'][1:])
            with self.assertRaises(ValueError):
                dev.envelope(b)
        retry=job(dev.batch(exclude_cells={0}))
        self.assertEqual(retry['items'],b['items'][1:])
        self.assertEqual(dev.shard_key(retry),dev.shard_key(b))
        dev.envelope(retry)
        self.done.add(task_key(retry))
        self.assertEqual(dev.batch(),a['items'])
        with patch.dict(os.environ,R19A_LEASE=dev.shard_key(b)):
            self.assertEqual(dev.batch(),[])

    def test_four_barriers(self):
        locks=set()
        for trial in (0,1):
            for pair in (('P42','BS2-42'),('F60','U36')):
                # All cells can be leased concurrently. Complete them in reverse order.
                jobs=[job(dev.batch(range(i))) for i in range(100)]
                self.assertEqual(dev.batch(range(100)),[])
                for cell,j in reversed(list(enumerate(jobs))):
                    self.assertEqual([task_key(x) for x in j['items']],[(c,cell,trial) for c in pair])
                    locks.add(dev.shard_key(j))
                    self.assertEqual(dev.batch(range(cell+1)),[])
                    with patch.dict(os.environ,R19A_LEASE=dev.shard_key(j)):
                        dev.envelope(j)
                        for item in j['items']:
                            self.assertEqual(dev.batch()[0],item)
                            self.done.add(task_key(item))
                            self.assertTrue(dev.valid_prefix(self.done))
                        self.assertEqual(dev.batch(),[])
        self.assertEqual(len(locks),400)
        self.assertEqual(len(self.done),800)
        self.assertEqual(list(dev.tasks(self.done)),[])
        self.assertEqual(dev.batch(),[])

    def test_reject_invalid(self):
        for case,cell,trial in [('BS2-42',10,0),('F60',10,0),('P42',10,1),
                                ('P42',100,0),('P42',False,0),('P42',0,2),('unknown',8,0)]:
            with self.assertRaises(ValueError):
                dev.valid_prefix({(case,cell,trial)})
        primary=dev.batch()
        for items in (primary[:1],primary[1:],primary[::-1],[primary[0],dict(primary[1],cell=1)],
                      [dict(primary[0],case='F60'),dict(primary[1],case='U36')]):
            with self.assertRaises(ValueError):
                dev.envelope(job(items))
        with self.assertRaises(ValueError):
            dev.envelope(dict(job(primary),dev200={}))
        with self.assertRaises(ValueError):
            dev.batch({-1})


class TestLedger(unittest.TestCase):
    def test_commit_during_scan_and_tamper(self):
        # Pretend the other worker links both results just after we inspected
        # its missing second route. This scan can see a shorter legal prefix.
        ledger={}
        seen=[]
        def commit(case,pair='paired'):
            x=dict(domain=dev.D,route='E-'+case,cell=7,id='007-000',trial_index=0,
                   pairing_key=pair,scene_digest='scene')
            ledger[case]=dict(data=x,sha256=dev.sig(x))
        def files(folder,pattern):
            case=folder.parent.name
            seen.append(case)
            result=[folder/'007-000.json'] if case in ledger else []
            if len(seen)==7:
                self.assertEqual(case,'BS2-42')
                commit('P42')
                commit('BS2-42')
            return result
        clock=SimpleNamespace(st_dev=1,st_ino=2,st_size=3,st_mtime_ns=4,st_ctime_ns=5)
        dev._verify_row.cache_clear()
        self.addCleanup(dev._verify_row.cache_clear)
        with patch.object(rollup,'dest',side_effect=lambda d,c:Path('/mock')/c), \
             patch.object(Path,'glob',files),patch.object(Path,'is_symlink',return_value=False), \
             patch.object(Path,'stat',return_value=clock), \
             patch.object(Path,'read_bytes',lambda p:dev.canon(ledger[p.parent.parent.name]).encode()):
            self.assertEqual(dev._committed(),{('P42',7,0)})
            self.assertEqual(dev._committed(),{('P42',7,0),('BS2-42',7,0)})
            commit('BS2-42','other')
            clock.st_ctime_ns+=1
            with self.assertRaises(ValueError):
                dev._committed()
            ledger['BS2-42']['sha256']='corrupt'
            clock.st_ino+=1
            with self.assertRaises(ValueError):
                dev._committed()


if __name__=='__main__':
    unittest.main(verbosity=2)
