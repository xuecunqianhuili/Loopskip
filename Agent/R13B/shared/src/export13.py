"""Only update 10850 EMA in this domain is deployable."""
from engine13 import *
from gates13 import sample_sub
from frames13 import prepare_cpu,materialize
def final_weights():
    gate=read(C/'G4.json')
    assert gate['status']=='PASS' and gate['identity']['contract']==signature()
    pt=CK/'update_10850.pt'
    snap=checked(pt,True)
    ema=checked(CK/'ema_10850.pt',True)
    require(snap['step']==ema['step']==END and snap['contract']==gate['identity'] and ema['sha256']==sha(pt)==read(CK/'latest.json')['sha256'] and hashstate(snap['ema'])==hashstate(ema['ema']),'endpoint EMA')
    return ema
def export(mode):
    w=D/'weights';out=w/'F10850_merged.pt';stats=w/'dataset_stats.json'
    if mode=='merge':
        ema=final_weights()
        report=policy.merge(BENCH,ema['ema'],out)
        source=WEIGHTS/'dataset_stats.json'
        if not stats.exists():
            tmp=w/'.dataset_stats.tmp'
            with tmp.open('wb') as f:f.write(source.read_bytes());f.flush();os.fsync(f.fileno())
            os.replace(tmp,stats);flushdir(w)
        require(sha(stats)==sha(source)==report['stats_sha256'],'deployment stats')
        write(C/'matrices.json',report,True)
        print('merged',report['sha256']);return
    dev=configure()
    # Same training inputs as G1. No training labels in the exported forward.
    b=sample_sub(materialize(None,dev,0,prepare_cpu(0)))
    b={k:b[k] for k in ['context','context_mask','proprio','first_frame_latents']}
    if mode=='compare':
        ema=final_weights()
        net=policy.build(BENCH,dev).eval()
        results=policy.compare_merge(net,b,ema['ema'],out)
        results.update(input_sha=hashstate(b),pid=os.getpid(),uuid=gpu_meta()['uuid'])
        write(C/'comparison.json',results)
    elif mode=='clean':
        comparison=read(C/'comparison.json')
        assert comparison['uuid']==gpu_meta()['uuid'] and comparison['input_sha']==hashstate(b) and comparison['pid']!=os.getpid()
        ck=policy.readback(BENCH,b,out,comparison)
        audit=read(C/'matrices.json')
        assert ck['sha256']==audit['sha256']==sha(out) and sha(stats)==audit['stats_sha256']
        write(C/'merge.json',dict(**ck,step=END,stats_sha256=sha(stats),checkpoint=sha(CK/'update_10850.pt'),
                    matrices=sha(C/'matrices.json'),comparison=sha(C/'comparison.json'),N=2,K=4),True)
        print('clean readback verified',ck['sha256'])
    else:raise ValueError(mode)
if __name__=='__main__':export(sys.argv[1])
