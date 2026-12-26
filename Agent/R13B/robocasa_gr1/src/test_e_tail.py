"""Control flow only. No GPU work or result writes."""
import unittest
from unittest.mock import patch
import qualify_e_tail as t
import early_gr1 as a

class Tests(unittest.TestCase):
    def test_lease_boundary(self):
        keys=dict(E='official',F='trained')
        row=dict(sig='trained',phase='SCORED',services={'0:0':dict(kind='full',cell=23)})
        for state,n,done,expected in [('SCORED',1170,23,False),('HANDOFF',1100,22,False),
                                      ('HANDOFF',1170,23,True),('HANDOFF',1199,23,False)]:
            with patch.object(t,'read',return_value=row),patch.object(t,'maybe',return_value=dict(stage=state,sig='official')),patch.object(t.ctl,'progress',return_value=(set(range(done)),n)):
                self.assertEqual(t.ready(keys),expected)
    def test_free_cards_only(self):
        devs={i:dict(uuid=str(i),id=i) for i in range(5)}
        s=dict(services={'0:0':dict(uuid='0'),'3:0':dict(uuid='3')},qualified=['0','1','3','4'])
        self.assertEqual(t.idle_cards(s,devs,devs[1]),{4:devs[4]})
    def test_secondary_only(self):
        for kind,timing in [('step0',False),('cold',False),('step0',True),('full',False)]:
            spec=dict(kind=kind,timing=timing,sid='E')
            with patch.object(t.ctl,'next_gate',return_value=spec):
                with self.assertRaises(ValueError):t.secondary_job('E',1,1)
                if timing or kind=='full':
                    with self.assertRaises(ValueError):t.secondary_job('E',0,1)
                else:self.assertEqual(t.secondary_job('E',0,1)['lane'],0)
    def test_pair_supply(self):
        self.assertTrue(a.can_start(25,0))
        self.assertFalse(a.can_start(26,2))
        self.assertTrue(a.can_start(50,49))
        self.assertFalse(a.supply_low(50,49))
        self.assertTrue(a.supply_low(49,44))
        self.assertFalse(a.supply_low(49,43))
    def test_closed_lock(self):
        with patch.object(t,'read',return_value={'signatures':{}}),patch.object(t,'note'),patch.object(t,'eligible',side_effect=[True,False]),patch.object(t,'ready',return_value=True),patch.object(t,'locked',side_effect=BlockingIOError),patch.object(t.time,'sleep'),patch.object(t,'preflight') as run:
            t.main()
            run.assert_not_called()

if __name__=='__main__':unittest.main()
