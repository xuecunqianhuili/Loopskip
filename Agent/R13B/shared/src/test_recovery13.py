"""CPU functional regression of checkpoint publication, rollback and local slicing. No training."""
from recover13 import *
from frames13 import prepare_cpu
import signal,tempfile
def test():
    with tempfile.TemporaryDirectory(dir=D/'tmp') as tmp:
        root=Path(tmp)
        contract={'test':'independent'}
        def sample(n):
            state=dict(contract=contract,step=n,next_step=n+1,cursor=n*GB,ema=[torch.arange(6.)])
            p=root/f'update_{n:05}.pt'
            signed=publish(p,state)
            return dict(file=p.name,step=n,state=signed['state'],sha256=signed['sha256'])
        prev=sample(100)
        latest=sample(500)
        write(root/'previous.json',prev)
        write(root/'latest.json',latest)
        repair(root,contract)
        with (root/latest['file']).open('r+b') as f:f.truncate(256)
        repair(root,contract)
        assert read(root/'latest.json')==prev and checked(root/'ema_00100.pt',True)['step']==100
        assert sample(500)==latest
    (D/'sandbox').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=D/'sandbox') as tmp:
        root=Path(tmp)
        write(root/'latest.json',sample(6))
        signed=sha(root/'latest.json')
        rc=subprocess.call([sys.executable,S/'crash13.py',root])
        assert rc==-signal.SIGKILL and sha(root/'latest.json')==signed and not (root/'interrupt-test.pt').exists()
        assert checked(root/'update_00006.pt',True)['step']==6
    if not TWIN:
        whole=prepare_cpu(0)[1]
        for rank in range(4):
            sl=slice(32*rank,32*(rank+1))
            part=prepare_cpu(0,sl,rank)[1]
            assert all(torch.equal(whole[k][sl],v) for k,v in part.items())
        assert torch.equal(whole['context'][~whole['context_mask']],torch.zeros_like(whole['context'][~whole['context_mask']]))
    write(C/'recovery_cpu.json',dict(device='cpu',corrupt_latest='restored previous',replay=True,process_signal=rc,slice_sha=hashstate(whole) if not TWIN else None))
if __name__=='__main__':test()
