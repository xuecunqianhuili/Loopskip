"""CPU structure-only failure injection on private copies. No training or official scoring."""
from train19 import *
import tempfile,types
import state19 as s
def main():
    assert not torch.cuda.is_available()
    with tempfile.TemporaryDirectory(dir=D/'tmp') as folder:
        root=Path(folder)
        for part in ('run','checks','checkpoints','logs'):(root/part).mkdir()
        s.R=root/'run';s.C=root/'checks';s.CK=root/'checkpoints';s.D=root
        shutil.copy(C/'lr.json',s.C/'lr.json')
        s.collect_old=lambda k:None
        x=origin()
        r=types.SimpleNamespace(rank=0,world=2,micro=8,recompute=SW['contract']['recompute'])
        fake=types.SimpleNamespace(step=SWITCH)
        def snap():
            y={k:x[k] for k in ('lora','head','ema','optimizers','schedulers','amp')}
            y['step']=n=fake.step
            for i,o in enumerate(y['optimizers']):
                for g in o['param_groups']:g['lr']=rates(n)[i]
                for v in o['state'].values():v['step'].fill_(n)
                y['schedulers'][i]['next_lr']=rates(min(n+1,END))[i]
            return y
        fake.snap=snap
        e.rng=lambda:x['rng'][0];e.gather=lambda _:x['rng']
        assert rates(SWITCH)==LR['origin_lr'] and rates(SWITCH+500)==LR['warm_lr'] and rates(END)==LR['final_lr']
        lr=np.array([rates(i) for i in range(SWITCH,END+1)])
        assert (np.diff(lr[:501],axis=0)>0).all() and (np.diff(lr[500:],axis=0)<0).all()
        for n in [SWITCH+1,SWITCH+100,11000]:
            fake.step=n;s.checkpoint(r,fake)
        q=s.CK/read(s.CK/'latest.json')['file']
        with q.open('ab') as f1:f1.write(b'corrupted')
        assert s.repair()==SWITCH+100 and not q.exists()
        for n in [*MILESTONES[:1],MILESTONES[0]+1,MILESTONES[0]+2,*MILESTONES[1:]]:
            fake.step=n;s.checkpoint(r,fake)
        (s.CK/'latest.json').unlink()
        assert s.repair()==END and read(s.CK/'latest.json')['step']==END
        (s.CK/f'ema_{END:06}.pt').unlink()
        assert s.repair()==END and checked(s.CK/f'ema_{END:06}.pt',True)['step']==END
        for n in MILESTONES:
            assert (s.CK/f'update_{n:06}.pt').is_file() and (s.CK/f'ema_{n:06}.pt').is_file()
        assert len(list(s.CK.glob('update_*.pt')))==3
        for m in [1,2,4,8]:
            split=np.split(pk.packet_positions(SWITCH),m)
            assert all(len(q)%8==0 for q in split) and np.array_equal(np.concatenate(split),pk.packet_positions(SWITCH))
        old=checked(SOURCE/'cache/visual'/SW['signature']/f'{PROBE:06}.pt')
        assert old['raw_hash']==read(packet(PROBE))['sha256']
        rec,items=f.prepare_cpu(PROBE,slice(None),0)
        assert torch.equal(items['future_mask'],torch.tensor(pk.windows()[pk.packet_positions(PROBE)]['future'].copy()))
        assert rec.get('signature',f.key())==f.key()
        assert f.key()!=SW['signature'] and f.saved(PROBE).is_relative_to(D)
        write(C/'test_storage.json',dict(date=stamp(),status='PASS',scope='CPU isolated structure test, simulated steps',
            formal_updates=0,fallback=SWITCH+100,permanent=MILESTONES,lr_knots=[lr[i].tolist() for i in [0,1,500,-1]],
            derived=f.key(),old_probe_raw_verified=True))
        print('PASS',BENCH)
if __name__=='__main__':main()
