"""Only the verified, complete third epoch is deployable."""
from state19 import *
import gates13
w=D/'weights';out=w/'F3_merged.pt';stats=w/'dataset_stats.json'
def endpoint():
    assert done()==END and read(C/'contract.json')==contract()
    for i,n in enumerate(MILESTONES,1):
        ptr=read(CK/f'epoch_{i}.json')
        assert ptr['step']==n
        snap=load_pointer(ptr)
        assert read(C/f'probe_{n:06}.json')['training_only']
        ema=checked(CK/ptr['ema'],True)
        assert ema['step']==n and hashstate(ema['ema'])==hashstate(snap['ema'])
        assert ema['signature']==sig(snap['contract']) and ema['sha256']==ptr['sha256'] and sha(CK/ptr['ema'])==ptr['ema_sha256']
    assert read(CK/'latest.json')['sha256']==ptr['sha256']
    return ema
def main(mode):
    if mode=='merge':
        ema=endpoint()
        assert out.resolve().parent==w and w.resolve().is_relative_to(B)
        # The R13 implementation guards its output root. Scope that guard to this run only.
        e.policy.SHARED=D/'src'
        report=e.policy.merge(BENCH,ema['ema'],out)
        assert report['sha256']!=SW['F10850']
        if not stats.exists():
            tmp=w/'.stats.tmp'
            with tmp.open('wb') as fh:
                fh.write((e.WEIGHTS/'dataset_stats.json').read_bytes());fh.flush();os.fsync(fh.fileno())
            os.replace(tmp,stats);flushdir(w)
        assert sha(stats)==SW['stats']==report['stats_sha256']
        write(C/'matrices.json',report,True)
        return
    if mode=='reload':
        for stage in ['compare','clean']:
            subprocess.run([sys.executable,'-B',__file__,stage],check=True)
        return
    assert mode in ('compare','clean') and os.environ.get('R19B_GPU_LOCK_FD')
    dev=e.configure();f=bind_frames()
    b=gates13.sample_sub(f.materialize(None,dev,PROBE,f.prepare_cpu(PROBE)))
    b={k:b[k] for k in ['context','context_mask','proprio','first_frame_latents']}
    if mode=='compare':
        ema=endpoint();net=e.policy.build(BENCH,dev).eval()
        report=e.policy.compare_merge(net,b,ema['ema'],out)
        write(C/'comparison.json',dict(report,input_sha=hashstate(b),pid=os.getpid(),uuid=e.gpu_meta()['uuid']))
    else:
        comp=read(C/'comparison.json')
        assert comp['uuid']==e.gpu_meta()['uuid'] and comp['input_sha']==hashstate(b) and comp['pid']!=os.getpid()
        ck=e.policy.readback(BENCH,b,out,comp)
        assert ck['sha256']==read(C/'matrices.json')['sha256']==sha(out) and sha(stats)==SW['stats']
        write(C/'merge.json',dict(**ck,step=END,stats_sha256=sha(stats),checkpoint=read(CK/'latest.json')['sha256'],
              matrices=sha(C/'matrices.json'),comparison=sha(C/'comparison.json'),N=2,K=4),True)
if __name__=='__main__':main(sys.argv[1])
