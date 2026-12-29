"""Supplement a slow VAE with nearby raw packets. Never move a training cursor."""
import os
import time


def pick(p, end, ready, done):
    # The existing producer always handles the urgent batches, skipping signed hits.
    for k in range((p+16+1)//2*2, min(p+33,end), 2):
        if not done(k) and ready(k):
            return k


def nearby(p, close, end, ready, done):
    # Keep an alternating base, then use surplus capacity for earlier holes.
    # The primary moves over pre-published packets without touching their data.
    start=max(p+9,close+3)
    high=min(p+33,end)
    even=next((k for k in range(start+start%2,high,2) if not done(k) and ready(k)),None)
    if close<p+18 and (even is None or even>=p+20):
        # Never race the next two missing packets on the primary. Keep a
        # third one spare when there is enough work.
        queue=[k for k in range(max(p+4,close+1),min(p+21,high)) if not done(k)]
        for k in queue[3:]:
            if k>=start and k%2 and ready(k):return k
    return even


def run():
    import train19 as tr
    from base19 import held, owner, locked, write, stamp, sha, maybe
    assert os.environ['R19B_DEVICE_POLICY']=='memory_shared_v1'
    d=tr.D
    r=d/'run'
    job=os.environ['R19_JOB']
    def active():
        h=held()
        return (owner(r/'formal.lock',h) and owner(r/'ahead.lock',h)
                and not any((r/z).exists() for z in ('release','ahead.release','fill.release')))
    def done(k):
        return tr.f.saved(k).with_suffix('.ok').exists()
    def ready(k):
        return tr.packet(k).is_file()
    with locked(r/'fill.lock',False):
        if not active() or nearby(tr.position(),tr.position(),tr.END,ready,done) is None:
            return
        dev=tr.e.configure()
        v=tr.f.vae(dev)
        probe=tr.encode_test(dev,v)
        assert probe['identical']
        record=dict(time=stamp(),source=sha(d.parent/'src/fill19.py'),probe=probe,**tr.e.gpu_meta())
        write(tr.C/(job+'.json'),record,True)
        count=0
        began=last=motion=time.monotonic()
        p=tr.position()
        while active():
            now=time.monotonic()
            if p!=tr.position():
                motion=now
                p=tr.position()
            if p+9>=tr.END or now-motion>240 or now-last>150:
                return
            close=maybe(r/'ahead.json',{}).get('index',p)
            # Leave the primary producer its next two batches even when we catch up.
            k=nearby(p,close,tr.END,ready,done)
            if k is None:
                time.sleep(2)
                continue
            raw=tr.pk.readpacket(k)
            if done(k) or k<=tr.position()+4:
                continue
            data=tr.f.vision(v,dev,k,raw,again=True)
            # Publication and duplicate detection use the training worker's lock and byte checks.
            seal=tr.publish_frame(tr.f.saved(k),data,verify=False)
            if count==0:
                assert tr.hashstate(tr.checked(tr.f.saved(k)))==tr.hashstate(data)
                write(tr.C/(job+'-first.json'),dict(index=k,seal=seal,identical=True,signature=data['signature']),True)
            count+=1
            last=time.monotonic()
            write(r/'fill.json',dict(job=job,index=k,count=count,time=stamp(),encode_s=last-now,
                       samples_s=count*tr.GB/(last-began),**tr.e.gpu_meta()))
            del data,raw


if __name__=='__main__':
    run()
