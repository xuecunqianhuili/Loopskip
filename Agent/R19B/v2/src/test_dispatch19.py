"""Exercise the memory dispatcher using in-memory GPU and process records only."""
import os
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import cycle19 as cycle
import resource19 as sched
import tune19 as tune

GR1, TWIN = 'robocasa_gr1', 'robotwin'
MARGIN = 2100


def device(i):
    return dict(id=i, uuid=f'GPU-test-{i}')


def process(pid, mib, owner, ppid=1, kind='C'):
    return dict(pid=pid, ppid=ppid, memory=f'{mib} MiB', owner=owner, kind=kind)


def fake_rows(free):
    # Every card has a simulated third-party lease, a reservation and a graphics user.
    return [dict(**device(i), mode='Default', sm=40, free_mib=free, r19=800+i, r13=900+i,
                 reserved=True, processes=[process(700+i, 2048, 'R19A', kind='G'),
                                           process(800+i, 4000, 'R19A'),
                                           process(900+i, 1400, 'R13B'),
                                           process(600+i, 1200, 'external')]) for i in range(8)]


class SharedDispatch(unittest.TestCase):
    def setUp(self):
        self.assertEqual(sched.POLICY, 'memory_shared_v1')
        self.train = sched.floor_mib('train', (), GR1)
        self.encode = sched.floor_mib('ahead', (), TWIN)

    def test_shared_without_card_quota(self):
        for d, kind, args in [(GR1, 'train', ()), (TWIN, 'train', ()), (TWIN, 'text', ()),
                              (TWIN, 'text', ('--resident',)), (GR1, 'ahead', ()), (TWIN, 'ahead', ()),
                              (GR1, 'fill', ()), (TWIN, 'fill', ())]:
            with self.subTest(domain=d, kind=kind, args=args):
                need = sched.floor_mib(kind, args, d)
                self.assertGreater(need, MARGIN)
                rows = fake_rows(need)
                for n in range(9):
                    for i, g in enumerate(rows):
                        g['free_mib'] = need if i < n else need-1
                    sched.capacity(rows, [])
                    self.assertEqual(sched.candidates(rows, d, kind, args), list(range(n)))
                rows[0]['mode'] = 'Prohibited'
                self.assertNotIn(0, sched.candidates(rows, d, kind, args))
        with patch.object(tune, 'fallback', return_value=(8, 0)):
            self.assertEqual(tune.width(GR1, 8, True), 8)
            self.assertEqual(tune.width(TWIN, 4, True), 4)

    def test_fill_only_nonurgent_batches(self):
        from fill19 import pick
        for step in range(50):
            for t in [0, 2, 15, 16, 17, 26, 33, 35, 60]:
                end=step+t
                sealed={step+16,step+24}
                allowed=[i for i in range(step+16,min(step+33,end)) if i%2==0 and i not in sealed]
                seen=[]
                while True:
                    n=pick(step,end,lambda k: True,sealed.__contains__)
                    if n is None:
                        break
                    self.assertNotIn(n,sealed)
                    seen.append(n)
                    sealed.add(n)
                self.assertEqual(seen,allowed)
        self.assertIsNone(pick(10,100,lambda k: False,lambda k: False))
        self.assertGreater(sched.floor_mib('fill',(),TWIN), self.encode)

    def test_live_peaks_and_planned_jobs(self):
        trainer = dict(pid=100, domain=GR1, kind='train', devices=[device(0), device(1)],
                       peak_mib=self.train+64)
        encoder = dict(pid=200, domain=TWIN, kind='ahead', devices=[device(0)])
        reserve = trainer['peak_mib']-3000 + self.encode-MARGIN-1000
        rows = fake_rows(self.train + reserve)
        rows[0]['processes'] += [process(101, 3000, 'R19B', ppid=100), process(200, 1000, 'R19B'),
                                 process(300, 5000, 'R19B')]
        # The second rank already exceeds the recorded peak. Never credit negative usage.
        rows[1]['processes'].append(process(102, trainer['peak_mib']+1, 'R19B', ppid=100))
        for _ in range(2):
            sched.capacity(rows, [trainer, encoder])
            self.assertEqual(rows[0]['extra_mib'], reserve)
            self.assertEqual(rows[0]['available_mib'], self.train)
            self.assertEqual([r['used_mib'] for r in rows[0]['roles']], [3000, 1000])
            self.assertEqual(rows[1]['extra_mib'], 0)
            self.assertIn(0, sched.candidates(rows, GR1, 'train'))
        sched.spend(rows, TWIN, 'ahead', (), [device(0)])
        self.assertNotIn(0, sched.candidates(rows, GR1, 'train'))
        sched.spend(rows, GR1, 'train', (), [device(1)])
        self.assertEqual(rows[1]['available_mib'], rows[1]['free_mib']-(self.train-MARGIN))

    def test_recheck_group_and_new_reservations(self):
        request = [device(i) for i in range(4)]
        headroom = self.train + self.encode-MARGIN
        rows = fake_rows(headroom)
        running = dict(pid=200, domain=TWIN, kind='ahead', devices=[device(3)])
        control = Mock()
        control.glob.return_value = [Path('fake.active')]
        with patch.multiple(sched, live=Mock(return_value=rows), CONTROL=control,
                            read=Mock(return_value=running), held=Mock(return_value={}),
                            owner=Mock(return_value=201), proc=Mock(return_value='')):
            def recheck(dev):
                return sched.recheck(dev, GR1, 'train', ())
            verified = recheck(request)
            self.assertEqual(verified, {d['uuid']: self.train if i == 3 else headroom
                                        for i, d in enumerate(request)})
            rows[3]['free_mib'] -= 1
            with self.assertRaises(BlockingIOError):
                recheck(request)
            # A stale active file must not reserve a finished job's peak.
            sched.owner.return_value = None
            self.assertEqual(recheck(request)[request[3]['uuid']], headroom-1)
            with self.assertRaises(BlockingIOError):
                recheck([dict(device(0), uuid='GPU-replaced')])
            for repeated in [dict(device(1), uuid=device(0)['uuid']), dict(device(1), id=0)]:
                with self.assertRaises(AssertionError):
                    recheck([device(0), repeated])

    def test_pressure_requires_low_memory(self):
        for free, count, expected in [(639, 1, True), (640, 1, False), (1749, 2, False),
                                      (1749, 3, True), (1750, 3, False), (self.train, 50, False)]:
            self.assertEqual(sched.pressure(fake_rows(free)[0], {'pid': 100}, count), expected)

    def test_recent_oom_retry(self):
        # Exercise cycle.main's nested start function with one injected training request.
        # No real paths, controller jobs, locks, process launches or status writes.
        def choose(free, age, alternate=False):
            rows = fake_rows(self.train-1)
            rows[0]['free_mib'] = free
            if alternate:
                rows[1]['free_mib'] = self.train
            last = dict(rc=1, oom=True, end_time=time.time()-age, devices=[device(0)], job='old')
            root = MagicMock()
            root.__truediv__.return_value = root
            root.exists.return_value = False
            pub = Mock(return_value={'accepted': False})
            sub = Mock()

            def inject(rows, active, free, requests, priority_list, issues):
                self.assertFalse(issues[GR1])
                active.pop((GR1, 'repair'))
                requests.append((1, GR1, 'train'))
                return {'urgent': False}

            with patch('share19.public',return_value=dict(peer_share_ready=True,pressure={})), patch.multiple(cycle, DOMAINS=(GR1,), B=root, CONTROL=root, subprocess=sub,
                                owner=Mock(side_effect=[os.getppid(), None]), held=Mock(return_value={}),
                                proc=Mock(return_value=str(root)), live=Mock(return_value=rows),
                                running=Mock(return_value={(GR1, 'repair'): {'devices': []}}),
                                read=Mock(return_value={'steps': cycle.SWITCH+100}), maybe=Mock(return_value=last),
                                plan_change=Mock(return_value={'requested_change': None}),
                                width=Mock(return_value=1), allocate=inject, publish=pub,
                                write=Mock(side_effect=AssertionError('unexpected write'))):
                cycle.main()
            planned = pub.call_args.args[3]['launching']
            self.assertEqual(sub.Popen.call_count, len(planned))
            return [g['id'] for p in planned for g in p['devices']]

        self.assertEqual(choose(self.train+4095, 300), [])
        self.assertEqual(choose(self.train+4096, 300), [0])
        self.assertEqual(choose(self.train+4096, 300, alternate=True), [1])
        self.assertEqual(choose(self.train, 3601), [0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
