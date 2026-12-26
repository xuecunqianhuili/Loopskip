"""Exercise actual repeat-wave validation and original commit protocol in a separate sandbox."""
import os,sys,subprocess as sp
from pathlib import Path
import evalproto as ep
import fleet18 as fleet
from evalproto import checked,read,digest,atomic,make,target
sig=make()['signature_sha256'];base=Path('run/restart')/sig
def tests(mode):
    a=checked('repeatA',0);b=checked('repeatA',62)
    f=base/'wave_000.json';g=base/'wave_062.json';tmp=base/'wave_062.partial.tmp'
    if mode=='cut':
        atomic(f,a)
        val=target('repeatA',62).read_bytes()
        with tmp.open('wb') as h:h.write(val[:len(val)//2]);h.flush();os.fsync(h.fileno())
        assert not g.exists()
        atomic(base/'cut.json',dict(pid=os.getpid(),inode=f.stat().st_ino,mtime=f.stat().st_mtime_ns))
        os._exit(77)
    cut=read(base/'cut.json')
    alt=lambda stage,w:base/f'wave_{w:03d}.json'
    ep.target=fleet.target=alt
    assert checked('repeatA',0)==a
    if mode=='recover':
        assert os.getpid()!=cut['pid']
        if not g.exists():
            assert tmp.exists() and not alt('repeatA',62).exists()
            try:read(tmp)
            except ValueError:pass
            else:raise AssertionError('partial record parsed')
            atomic(g,b)
        class NoWorkers:
            sup=object()
        fleet.group(NoWorkers(),'repeatA',[0,62],None)
        assert cut['mtime']==f.stat().st_mtime_ns and cut['inode']==f.stat().st_ino
        atomic(base/'recover.json',dict(pid=os.getpid(),skipped=2,dispatched=0))
    assert checked('repeatA',62)==b
    assert tmp.exists() and tmp.stat().st_size==g.stat().st_size//2
    assert f.read_bytes()==target('repeatA',0).read_bytes() and g.read_bytes()==target('repeatA',62).read_bytes()
    resume=read(base/'recover.json')
    record=dict(status='PASS',run=sig,committed_before=digest(f),recovered=digest(g),cut_exit=77,cut_pid=cut['pid'],resume=resume,partial_sha256=digest(tmp),excluded=True)
    if mode=='recover':atomic(Path('checks/restart.json'),record)
    assert read('checks/restart.json')==record and resume['pid']!=cut['pid'] and resume['dispatched']==0
if __name__=='__main__':
    if len(sys.argv)>1:tests(sys.argv[1])
    else:
        if not (base/'cut.json').exists():assert sp.run([sys.executable,'-B',__file__,'cut']).returncode==77
        if not (base/'recover.json').exists():sp.run([sys.executable,'-B',__file__,'recover'],check=True)
        tests('check')
        print('isolated wave interrupted and resumed PASS')
