import shutil, subprocess
from common import *
from model08 import load, original, evaluation_payload
from devices import now
import torch

if __name__=='__main__':
    assert os.getenv('TMUX')
    assert read(C/'health.json')['status']=='PASS' and len(read(C/'health.json')['results'])==8
    assert len(read(C/'cache_hashes.json'))>=51
    inp=read(C/'inputs.json')
    assert (inp['size'],inp['tasks'],inp['episodes'])==(SIZE,40,1712)
    assert read(C/'windows.json')['status']==read(C/'task_inputs.json')['status']=='PASS'
    free=shutil.disk_usage(OUT).free/2**30
    assert free>80
    assert digest(OFFICIAL_MODEL)==OFFICIAL_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    assert subprocess.check_output(['git',f'--git-dir={HARNESS}/.git','rev-parse','HEAD'],text=True).strip()==COMMIT
    net=load('cpu')
    assert net.action.get_freqs(8).shape==(8,1,64)
    src=original()
    out=evaluation_payload(net.state_dict(),0)
    for group in ('mot','step_condition','proprio_encoder','student_action'):
        assert out[group].keys()==src[group].keys()
        assert all(torch.equal(out[group][k],v) for k,v in src[group].items())
    report=OUT/'audit_architecture.md'
    assert 'R08 实现与门禁' in report.read_text() and '89.20' in report.read_text()
    save(C/'gate0.json',dict(status='PASS',utc=now(),official=OFFICIAL_SHA,stats=OFFICIAL_STATS_SHA,
        free_gib=free,virtual=net.schedule,params=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        video=sum(p.numel() for p in net.video.parameters()),report=digest(report),data=inp,
        slots=30,horizon=8,roundtrip_equal=True))
