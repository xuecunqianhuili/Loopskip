"""Reuse the signed R13B packet reader. All new publications live below the domain in R19B."""
from base19 import *
import pack13 as pk
import extra19 as text
import numpy as np
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
D=B/BENCH;R=D/'run';P=D/'plans';C=D/'checks';CK=D/'checkpoints'
SOURCE=OLD/BENCH
CFG=read(P/'schedule.json')
END=CFG['steps'];MILESTONES=CFG['milestones']
SW=read(C/'switch.json')
PROBE=CFG['probe_zero_based']
assert SW['latest']==CFG['prefix']['checkpoint'] and SW['lr']['milestones']==MILESTONES
assert SW['cursor']==SWITCH*128 and CFG['batch']==128 and CFG['eval_N']==2
assert CFG['prefix']['verified'] and SW['revision']==CFG['revision']
assert SW['windows']==CFG['windows'] and SW['contract']['contract']['data_sha']==CFG['index']
assert BENCH==CFG['bench'] and END==MILESTONES[-1]
def rawkey():
    return sig(dict(domain=BENCH,rev=CFG['revision'],schedule=sha(P/'schedule.json'),source=sha(SOURCE/'src/domain_data.py'),
          layout='PIL-head-left-right' if pk.TWIN else 'egoview',vae=sha(OLD.parent/'R13A/review/wan.sha256'),E=pk.E,H=32))
rawkey=lru_cache(1)(rawkey)
# pk.prepare writes raw packets. Domain decoders themselves still read from the audited source and sparse RGB cache.
pk.P=P;pk.D=D;pk.R=R;pk.raw_key=rawkey
for fn in [pk.windows,pk.promptmap,pk.spec]:fn.cache_clear()
def bind_frames():
    import frames13 as f
    f.raw_key=rawkey;f.key.cache_clear()
    f.features=text.features;f.D=D;f.R=R;f.P=P;f.C=C
    orig=read(SOURCE/'checks/scale.json')
    assert orig==SW['scale'] and orig['plan']==sha(P/'rms.npy')
    # Preserve the calibrated factors exactly, while binding each new label to the extended window plan.
    derived=dict(orig,signature=f.key(),parent_signature=orig['signature'],parent_sha=sha(SOURCE/'checks/scale.json'))
    write(C/'scale.json',derived,True)
    return f
def packet(k):
    return pk.packet_file(k).with_suffix('.json')
def prepared(k):
    return packet(k).exists() and text.ready(k)
def done():
    return maybe(CK/'latest.json',{}).get('step',SWITCH)
def position():
    return max(done(),maybe(R/'progress.json',{}).get('step',SWITCH))
def checkplan():
    for name,h in CFG['sha256'].items():require(sha(P/name)==h,name)
    assert sha(P/'index.json')==CFG['index'] and text.config()['input']==sha(P/'prompt_id.npy')
    assert sha(SOURCE/'plans/schedule.json')==CFG['prefix']['schedule']
    assert int(np.load(P/'cursors.npy',mmap_mode='r')[SWITCH].sum())==SWITCH*GB
def decode(stop_after=None):
    from domain_data import Dataset
    import domain_cache
    checkplan()
    ds=Dataset()
    if BENCH=='robocasa_gr1':domain_cache.layout()
    else:domain_cache.verified_fn()
    start=time.monotonic();n=0
    threads=6
    with ThreadPoolExecutor(max_workers=threads) as pool:
        k=done()
        pending=[PROBE]
        while k<END or pending:
            step=position()
            if not pending and k>=step+48:
                if stop_after:break
                time.sleep(4);continue
            i=pending.pop() if pending else k
            if shutil.disk_usage(D).free<256*2**30:raise OSError('low storage reserve')
            new=not packet(i).exists()
            pk.prepare(i,ds,pool,threads)
            if new:
                n+=1
                data=pk.readpacket(i)
                assert np.array_equal(pk.promptmap()[data['position']],data['prompt_id'])
                if i in (PROBE,SWITCH):
                    win=pk.windows()[pk.packet_positions(i)]
                    # Check native decoder, label alignment and the previous calibration batch without scoring.
                    t=next(j for j,x in enumerate(win) if x['future'])
                    ref=ds.read(int(win[t]['episode']),int(win[t]['t']))
                    for key in ['image','state','action','prompt_id']:
                        assert np.array_equal(data[key][t],ref[key]),key
                    assert np.array_equal(data['future'][0],ref['future'])
                    write(C/f'raw_{i:06}.json',dict(native=True,record=read(packet(i)),plan=CFG['sha256']['windows.npy'],
                          slots=[list(map(int,[x['episode'],x['t']])) for x in win]),True)
                del data
            dt=time.monotonic()-start
            write(R/'decode.json',dict(pid=os.getpid(),time=stamp(),latest=i,source=rawkey(),step=step,
                  packets=n,rate_including_throttle=n*128/dt,extra_text_needed=text.needed(i)))
            if i==k:k+=1
            if stop_after and k>=done()+stop_after:break
            if not k%10:print(stamp(),k,n,'packets',round(n*128/dt,2),'samples/s')
def collect_old(k):
    # A checkpoint floor makes all packets below it reproducible. Keep one fallback interval.
    floor=maybe(CK/'previous.json',{}).get('step',SWITCH)
    old=maybe(R/'gc.json',{}).get('until',SWITCH)
    if old>=floor:return
    for i in range(old,floor):
        p=pk.packet_file(i)
        p.with_suffix('.json').unlink(missing_ok=True);p.unlink(missing_ok=True)
        for f in (D/'cache/visual').glob(f'*/{i:06}.pt'):
            f.with_suffix('.ok').unlink(missing_ok=True);f.unlink(missing_ok=True)
    write(R/'gc.json',dict(until=floor,at=k))
if __name__=='__main__':
    with locked(R/'decode.lock',False):decode(int(sys.argv[1]) if len(sys.argv)>1 else None)
