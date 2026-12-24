"""Training monitor. Sample every 20 s for 30 min, then on a 1,800 s clock."""
import csv,datetime,math,shutil,subprocess,time,traceback
from common import *
from devices import now,snapshot

def journal(path,data):
    with path.open('a') as out:
        print(json.dumps(data,allow_nan=False,ensure_ascii=False),file=out,flush=True)

def latest(force):
    p=OUT/'checkpoints/latest.pt'
    if not p.exists(): return dict(status='not_saved_yet')
    for _ in range(3):
        if not (OUT/'manifest.json').exists() or (LOG/'publishing.json').exists():
            time.sleep(1)
            continue
        rec=read(OUT/'manifest.json')['files']['checkpoints/latest.pt']
        before=p.stat()
        assert before.st_size==rec['size_bytes']
        if force:
            sha=digest(p)
            if before.st_ino!=p.stat().st_ino: continue
            assert sha==rec['sha256']
        return dict(status='SHA256_OK' if force else 'size_OK',**rec)
    return dict(status='publishing')

def inspect(force):
    data=snapshot()
    proc=read(LOG/'process.json')
    parent=Path(f"/proc/{proc['pid']}")
    children=[]
    if parent.exists():
        for i in range(8):
            for pid in data['devices'][i].get('pids',[]):
                try:
                    p=Path(f'/proc/{pid}')
                    if p.stat().st_uid==os.getuid() and b'train08.py' in (p/'cmdline').read_bytes() and p.joinpath('cwd').resolve()==OUT:
                        children.append((i,pid))
                except (OSError,PermissionError): pass
    live=LOG/'train_live.json'
    row=read(live) if live.exists() else {}
    last=None
    curve=OUT/'train_metrics.csv'
    if curve.exists() and curve.stat().st_size>0:
        with curve.open('rb') as f:
            heads=f.readline().decode().strip().split(',')
            f.seek(max(f.tell(),curve.stat().st_size-2048))
            lines=f.read().decode().splitlines()
            if lines:
                last=dict(zip(heads,(float(x) for x in lines[-1].split(',')),strict=True))
                assert all(math.isfinite(x) for x in last.values())
    rec=latest(force)
    free=[g.get('available_mib') for g in data['devices']]
    info=dict(utc=now(),process=proc,pid_alive=parent.exists(),train_workers=children,free_mib=free,
        disk_free_gib=shutil.disk_usage(OUT).free/2**30,live=row,last=last,checkpoint=rec)
    if row:
        info['eta_utc']=(datetime.datetime.fromisoformat(row['utc'])+datetime.timedelta(seconds=row['eta_s'])).isoformat()
        info['age_sec']=time.time()-live.stat().st_mtime
        if info['age_sec']>300: info['warning']='stale progress'
    if any(x is not None and x<4096 for x in free): info['warning_memory']='headroom below 4 GiB'
    return info

def main():
    begin=next_tick=time.monotonic()
    initial=True
    scheduled=0
    while not (C/'train_done.json').exists():
        if not (LOG/'process.json').exists() or read(LOG/'process.json')['mode']!='train':
            time.sleep(2)
            continue
        if initial:
            begin=next_tick=time.monotonic()
            initial=False
        if not scheduled and (LOG/'train_live.json').exists():
            scheduled=next_tick+1800
        try:
            start=time.monotonic()
            info=inspect(not scheduled or start>=scheduled-.5 or start-begin<1800)
            save(LOG/'last_health.json',info)
            journal(LOG/'health.jsonl',info)
            print(info['utc'],info.get('last'),info['free_mib'],info['checkpoint']['status'],flush=True)
        except Exception:
            journal(LOG/'monitor_exceptions.jsonl',dict(utc=now(),error=traceback.format_exc()))
        if scheduled and next_tick>=scheduled: next_tick+=1800
        else: next_tick+=20
        while time.monotonic()<next_tick:
            if (C/'train_done.json').exists(): return
            time.sleep(min(5,max(.01,next_tick-time.monotonic())))
if __name__=='__main__': main()
