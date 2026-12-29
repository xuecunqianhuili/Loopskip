"""Repair a failed raw/visual packet only beneath this v2 domain. No other training or lookahead reader."""
from data19 import *
import zipfile
def restore_queue(n):
    if n>=END:return
    from base19 import held,owner
    assert owner(R/'formal.lock',held())==os.getpid() and not owner(R/'ahead.lock',held())
    f=bind_frames()
    dec=maybe(R/'decode.json',{})
    last=maybe(R/'train.last.json',{})
    old=max(n,dec.get('step',n))
    first=n
    through=min(END-1,max(n+1,old+2))
    reread=bool(last.get('rc') or old>n)
    root=D/'cache/recovery'/str(time.time_ns())
    isolated=[];rebuilt=[]
    def quarantine(p):
        if not (p.exists() or p.is_symlink()):return
        assert p.parent.resolve().is_relative_to(D/'cache')
        q=root/p.relative_to(D/'cache')
        q.parent.mkdir(exist_ok=True,parents=True);os.replace(p,q)
        isolated.append(str(q))
    # A running decoder only creates positions above its published high water mark.
    # After rollback the old decoder may legitimately wait hundreds of steps ahead.
    def gap(k):
        if k==PROBE:return True
        return k<=dec.get('latest',-1) or not owner(R/'decode.lock',held())
    if owner(R/'decode.lock',held()) and owner(R/'decode.lock',held())!=dec.get('pid'):
        raise RuntimeError('decoder is initializing; defer reconciliation')
    ds=None
    from storage13 import checked
    for k in [PROBE,*range(first,through+1)]:
        packetfile=pk.packet_file(k);marker=packet(k)
        if not gap(k):continue
        if not reread and marker.exists() and packetfile.exists() and k not in (n,PROBE):continue
        try:
            assert read(marker)['key']==rawkey() and read(marker)['sha256']==sha(packetfile)
        except (OSError,KeyError,ValueError,AssertionError):
            if not owner(R/'decode.lock',held()): # no second writer while we reconstruct
                assert not owner(CONTROL/(BENCH+'-decode.lock'),held())
            quarantine(packetfile);quarantine(marker)
            if ds is None:
                from domain_data import Dataset
                ds=Dataset()
            with ThreadPoolExecutor(max_workers=6) as workers:pk.prepare(k,ds,workers,6)
            pk.readpacket(k)
            rebuilt.append(k)
        path=f.saved(k);seal=path.with_suffix('.ok')
        if path.exists() or seal.exists():
            try:
                key=read(marker)['sha256'];v=checked(path)
                assert v['raw_hash']==key and v['signature']==f.key()
                assert np.array_equal(v['positions'].numpy(),pk.packet_positions(k))
            except (OSError,KeyError,ValueError,AssertionError,RuntimeError,EOFError,zipfile.BadZipFile):
                quarantine(path);quarantine(seal)
    if isolated or rebuilt:
        write(root/'queue.json',dict(time=stamp(),recovered_step=n,quarantined=isolated,reconstructed=rebuilt))
