"""CPU regression of immutable files, atomic replace, recovery and manifests (no training)."""
import tempfile
from pathlib import Path
import torch
import state08 as s
from common import C,read,digest,save

def main():
    with tempfile.TemporaryDirectory(dir=C/'tmp_ckpt_test') as tmp:
        root=Path(tmp)
        s.OUT=root
        s.LATEST=root/'checkpoints/latest.pt'
        s.STORE=root/'weights'
        s.LOG=root/'logs'
        s.MANIFEST=root/'manifest.json'
        s.JOURNAL=s.LOG/'publishing.json'
        for d in (s.STORE,s.LOG,s.LATEST.parent): d.mkdir()
        s.evaluation_payload=lambda ema,step: dict(ema=ema,step=step)
        ema={'x':torch.ones(7)}
        def obj(ep):
            return dict(model_state_dict=ema,step=ep*s.PER_EPOCH)
        for ep in [10,15,20,25,30]:
            p=s.LATEST
            t,rec=s.atomic_write(p,obj(ep))
            save(s.JOURNAL,dict(tmp=str(t),entry=rec))
            if ep==15: t.replace(p)
            s.finish_publish(recover=True)
            s.milestones(ema,rec['step'])
            s.milestones(ema,rec['step'])
            assert s.registered(p)==rec
            if ep>=15: assert s.registered(p.parent/'ckpt_ep15.pt')['step']==15*s.PER_EPOCH
        assert len(read(s.MANIFEST)['files'])==13
        for line in (root/'weights.sha256').read_text().splitlines():
            h,name=line.split()
            assert digest(root/name)==h
        try: s.publish(s.STORE/'H8_ep10_ema.pt',obj(15))
        except AssertionError: pass
        else: raise RuntimeError('unexpected overwrite')
        print('PASS CPU publication, recovery, hard links, index, SHA256 and no overwrite')
if __name__=='__main__': main()
