"""Verify exactly which signed waves were committed by 22:00 and preserve the complete group's first release."""
from report_c import *
import shutil
def main():
    assert time.time()>=DEADLINE
    snap=read(RT/'snapshot_2200.json')
    assert snap['beijing'].startswith('2026-12-24T22:00:')
    prefix=RES/'at2200'
    prefix.mkdir(exist_ok=True)
    proof=read(CHECK/'stats.json')
    assert snap['verified']==proof['cases']==[A]
    evidence={}
    for k,h in proof['tables'].items():
        f=RES/(k+'.csv')
        assert digest(f)==h
        atomic(prefix/f.name,f.read_bytes(),raw=True)
        assert digest(prefix/f.name)==h
    for filename in ('stats.json','audit_c.json'):
        atomic(prefix/filename,(CHECK/filename).read_bytes(),raw=True)
    cache=read(RT/'verified_files.json')
    for c in GROUPS:
        emitted={}
        for w in range(500):
            f=target(c,'formal',w)
            if not f.exists() or f.stat().st_mtime_ns>int(DEADLINE)*10**9:continue
            entry=cache[c+'/'+str(w)]
            assert entry['stamp']==[f.stat().st_mtime_ns,f.stat().st_size,snap['groups'][c]['signature']]
            assert entry['t']<=DEADLINE
            emitted[str(w)]=entry['sha256']
        assert len(emitted)==snap['formal_waves'][c],(c,len(emitted),snap['formal_waves'][c])
        evidence[c]=emitted
    out=report(snap)
    for name in proof['tables']:out=out.replace(f'(results/{name}.csv)',f'(results/at2200/{name}.csv)')
    out=out.replace('(STATUS.json)','(runtime/snapshot_2200.json)')
    out+='\n[截止波逐条摘要](results/at2200/committed.json) · [已完成组复核](results/at2200/audit_c.json) · [21:55 进度](runtime/snapshot_2155.json)\n'
    atomic(prefix/'committed.json',dict(deadline=snap['deadline'],signatures=read(PL/'frozen.json')['signatures'],hashes=evidence))
    write(D/'RETURN_2200.md',out)
    atomic(CHECK/'cutoff.json',dict(status='PASS',formal_waves=snap['formal_waves'],remaining=snap['remaining'],sha256=digest(D/'RETURN_2200.md'),
        verified=snap['verified'],committed=digest(prefix/'committed.json'),snapshot=digest(RT/'snapshot_2200.json')))
    print(read(CHECK/'cutoff.json'))
if __name__=='__main__':main()
