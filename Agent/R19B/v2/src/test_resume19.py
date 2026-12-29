"""Exercise reconciliation on real copied checkpoints in temporary storage, with GPUs hidden."""
import os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import tempfile
import state19 as s
from recovery19 import reconcile
from base19 import *
def run():
    original=B/BENCH
    latest=read(original/'checkpoints/latest.json')
    previous=read(original/'checkpoints/previous.json')
    result=dict(bench=BENCH,latest=latest,previous=previous,formal_updates=0,offline_cpu=True)
    assert latest['step']<s.MILESTONES[0]
    with tempfile.TemporaryDirectory(dir=original/'tmp') as tmp:
        s.D=root=Path(tmp);s.CK=root/'checkpoints';s.C=root/'checks';s.R=root/'run'
        for p in [s.CK,s.C,s.R,root/'logs']:p.mkdir()
        for p in (original/'checkpoints').iterdir():
            if p.is_file():shutil.copy2(p,s.CK/p.name)
        for name in ('lr.json','contract.json',*(f"readback_{p['step']:06}.json" for p in (previous,latest))):
            shutil.copy2(original/'checks'/name,s.C/name)
        shutil.copyfile(original/'logs/updates.jsonl',root/'logs/updates.jsonl')
        with locked(s.R/'formal.lock',False):
            n=latest['step']
            assert read(s.CK/'latest.json')==latest
            (s.CK/'latest.json').write_text('truncated')
            (s.CK/latest['file']).with_suffix('.ok').write_text('truncated')
            ema=s.CK/f'ema_{n:06}.pt'
            ema.write_bytes(b'truncated')
            assert reconcile()==n
            assert read(s.CK/'latest.json')==latest
            x=s.load_pointer(latest)
            assert s.hashstate(x['ema'])==s.hashstate(s.checked(ema,True)['ema'])
            assert s.cursor(n)==x['stratum_cursor'] and s.rates(n+1)==[g['next_lr'] for g in x['schedulers']]
            result.update(reconstructed_original=n,verified_next_lr=s.rates(n+1),verified_cursor=x['cursor'])
            with (s.CK/latest['file']).open('ab') as fh:fh.write(b'inside test copy only')
            assert reconcile()==previous['step']
            assert read(s.CK/'latest.json')==previous and read(s.R/'progress.json')['step']==previous['step']
            assert len((root/'logs/updates.jsonl').read_text().splitlines())==previous['step']-SWITCH
            assert not (s.CK/latest['file']).exists()
            assert s.sha(original/'checkpoints'/latest['file'])==latest['sha256']
            result.update(fallback=previous['step'],status='PASS',time=stamp())
    write(original/'checks'/f"resume_test_{latest['step']:06}.json",result)
    print(BENCH,result['status'],result['reconstructed_original'],result['fallback'])
if __name__=='__main__':run()
