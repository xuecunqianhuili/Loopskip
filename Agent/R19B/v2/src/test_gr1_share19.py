"""CPU checks for on-device accounting across a GR1 topology change."""
import unittest
from unittest.mock import patch
import resource19 as r
import share19 as s


class SharedGR1(unittest.TestCase):
    def test_supplement_prioritizes_unfilled_packets(self):
        from fill19 import nearby
        for p in range(6):
            done=set(range(p+p%2,p+32,2))
            k=nearby(p,p+2,p+200,lambda _:True,done.__contains__)
            self.assertTrue(k%2 and p+9<=k<=p+20)
            self.assertGreaterEqual(sum(i not in done for i in range(p+4,k)),3)
            for n in range(0,42):
                for close in range(p,p+34):
                    k=nearby(p,close,p+n,lambda i:i<p+28,done.__contains__)
                    if k is not None:
                        self.assertNotIn(k,done)
                        self.assertTrue(max(p+9,close+3)<=k<min(p+28,p+n))
                        done.add(k)
        self.assertEqual(nearby(100,101,200,lambda _:True,lambda _:False),110)

    def test_account_identity(self):
        obj=dict(pid=412,birth='4110',worker_pid=420,device=dict(id=5,uuid='gpu5'),job=dict(stage='score'))
        row=dict(supervisor=412,birth='4110',pid=420,kind='score',domain='robocasa_gr1',id=5,uuid='gpu5',
                 budget_mib=13900,used_mib=12274,extra_mib=1626)
        self.assertEqual(s.declared_mib(dict(jobs=[row]),obj),13900)
        for attr in row:
            changed=dict(row,**{attr:None})
            self.assertIsNone(s.declared_mib(dict(jobs=[changed]),obj))
        self.assertIsNone(s.declared_mib(dict(jobs=[row,row]),obj))
        self.assertIsNone(s.declared_mib(dict(jobs=[dict(row,extra_mib=1625)]),obj))

    def test_budget_refresh_and_missing_lease(self):
        from pathlib import Path
        pid=s.os.getpid()
        birth=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
        obj=dict(pid=pid,birth=birth,worker_pid=420,device=dict(id=0,uuid='gpu0'),
                 job=dict(stage='score',remote=True,items=[{}]*4),peak_mib=12274)
        dec=dict(supervisor=pid,birth=birth,pid=420,kind='score',domain='robocasa_gr1',id=0,uuid='gpu0',
                 budget_mib=13900,used_mib=12274,extra_mib=1626)
        peer=dict(jobs=[dec],gpus={'gpu0':dict(id=0,uuid='gpu0',supervisors=[pid],budget_mib=13900,extra_mib=1626)})
        g=dict(id=0,uuid='gpu0',processes=[dict(pid=420,ppid=pid,memory='12500 MiB')])
        with patch.object(s,'peer',return_value=peer),patch.object(s,'read',return_value=obj),patch.object(Path,'glob',return_value=['file']):
            self.assertEqual(s.charge([g])[0]['peer_extra_mib'],1400)
            obj['peak_mib']=14300
            self.assertEqual(s.charge([g])[0]['peer_extra_mib'],1800)
            g['processes']=[]
            self.assertEqual(s.charge([g])[0]['peer_extra_mib'],14300)
            peer['gpus']['gpu0'].update(supervisors=[pid,555],extra_mib=15800)
            self.assertGreaterEqual(s.charge([g])[0]['peer_extra_mib'],15800)

    def test_eight_distinct_devices(self):
        args=('--world8',)
        minimum=r.floor_mib('train',args,'robocasa_gr1')
        self.assertGreaterEqual(minimum,6502+2100)
        cards=[dict(id=i,uuid=f'u{i}') for i in range(8)]
        rows=[dict(**x,sm=0,mode='Default',free_mib=minimum+(1396 if not x['id'] else 100),
                   peer_extra_mib=100,processes=[]) for x in cards]
        rows[0]['free_mib']=r.floor_mib('train')+100
        with patch.object(r,'live',return_value=rows),patch.object(r,'CONTROL') as control:
            control.glob.return_value=[]
            self.assertEqual(len(r.recheck(cards,'robocasa_gr1','train',args)),8)
            for i in range(8):
                rows[i]['free_mib']-=1
                with self.assertRaises(BlockingIOError):r.recheck(cards,'robocasa_gr1','train',args)
                rows[i]['free_mib']+=1


if __name__=='__main__':
    unittest.main()
