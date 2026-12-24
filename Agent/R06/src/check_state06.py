"""CPU regression test, including optimizer and EMA round trips and bad-provenance rejection."""
from common import *
from state06 import *
from tempfile import TemporaryDirectory
import torch

def test():
    checks=[]
    torch.manual_seed(42)
    with TemporaryDirectory(dir=OUT/'work') as d:
        path=Path(d)/'restart.pt'
        for stage,parent in [('P1',read(C/'P0_export.json')['sha256']),('P2','ab'*32)]:
            p=torch.nn.Parameter(torch.randn(5))
            opt=torch.optim.AdamW([p],lr=.001,betas=(.9,.95))
            def update(p,opt):
                opt.zero_grad()
                p.square().sum().backward()
                opt.step()
            update(p,opt)
            params={'p':p}
            ema={'p':p.detach().clone()}
            rng=[torch.get_rng_state() for _ in range(8)]
            for step in [1,1000,6510,13020]:
                m=training_meta(stage,step,parent,60.)
                assert m['source']==OFFICIAL_SHA and m['parent_sha256']==parent
                write_restart(path,m,params,ema,opt,rng)
                x=read_training(path,stage,parent)
                assert torch.equal(x['raw']['p'],p) and torch.equal(x['ema']['p'],ema['p'])
                for key in ['source','stats_sha256','parent_sha256']:
                    try: check_training({**x,key:'0'*64},stage,parent)
                    except AssertionError:pass
                    else:raise AssertionError(key)
                if step in (6510,13020):
                    f=Path(d)/'ema.pt'
                    atom_tensor(f,dict(**m,ema=ema))
                    assert torch.equal(read_training(f,stage,parent)['ema']['p'],ema['p'])
                checks.append([stage,step])
            q=torch.nn.Parameter(x['raw']['p'].clone())
            opt2=torch.optim.AdamW([q])
            opt2.load_state_dict(x['optimizer'])
            update(p,opt);update(q,opt2)
            assert torch.equal(p,q)
        f=Path(d)/'curve.csv'
        f.write_text('step,metric\n1,0.1\n1000,0.3\n1010,0.4\n')
        restore_curve(f,1000)
        assert f.read_text().splitlines()==['step,metric','1,0.1','1000,0.3']
    save(C/'checkpoint_regression.json',dict(status='PASS',checks=checks,device='cpu',next_update_equal=True,sha_rejection=True,
        curve_rollback=True,scope='Synthetic tensor round-trip, production checkpoint functions. No model training.'))
    print('checkpoint regression PASS')
if __name__=='__main__': test()
