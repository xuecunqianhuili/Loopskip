"""Rejoin the same signature, re-open only uncommitted work. OUT is one sealed namespace."""
from fleet import *
from overnight import complete,deadline
def progress():
    s=read(D/'STATUS.json')
    print(json.dumps(s,indent=2,ensure_ascii=False))
    for c in GROUPS:
        meta=RES/c/'spec.json'
        if not meta.exists():continue
        m=read(meta)
        assert m['signature_sha256']==canonical({k:v for k,v in m.items() if k!='signature_sha256'})
        print(c,m['route'],[(s,sum(target(c,s,w).exists() for w in ids)) for s,ids in
              [('repeatA',REPEATS),('repeatB',REPEATS),('formal',range(500))]],'accepted' if complete(c) else 'progress only')
    print('GPU UUID, free MiB, utilization')
    print(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader'],text=True))
def verify():
    assert check_replay()
    hashes={}
    for g in IDS:
        if (CHECK/f'gpu{g}.json').exists():replay.gate(g)
    for c in GROUPS:
        if not (RES/c/'spec.json').exists():continue
        m=make(c)
        assert m==read(RES/c/'spec.json')
        files={}
        for stage in ['repeatA','repeatB','formal']:
            for w in (range(500) if stage=='formal' else REPEATS):
                f=target(c,stage,w)
                if not f.exists():continue
                if not complete(c):checked(m,stage,w)
                files[str(f.relative_to(D))]=digest(f)
        hashes[c]=dict(waves_sha256=canonical(files),signature=m['signature_sha256'],accepted=complete(c),files=len(files))
    print('Wave signatures',hashes)
    return hashes
def off_worker():
    from offmatrix import completed,lock_candidates
    lock=open(D/'runtime/offresume.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    for mode in ['core','extra']:
        while not completed(mode,240):
            if time.time()>deadline-(2700 if mode=='extra' else 100):return
            dev=scan()
            eligible=[i for i,d in dev.items() if d['free']>=8450 and d['temp']<83 and available(i) and (mode=='core' or d['free']<free_min)]
            if not eligible:
                time.sleep(75)
                continue
            g=min(eligible,key=lambda i:(dev[i]['free']>=free_min,dev[i]['util'],-dev[i]['free']))
            if (RES/'off/core/000.npz').exists():
                rc=launch(['src/offcross.py',g],LOGS/'resumed_offline.log',g).wait()
                if rc==75:time.sleep(65);continue
                assert rc==0
            rc=launch(['src/offrun.py',g]+(['--extra'] if mode=='extra' else []),LOGS/'resumed_offline.log',g).wait()
            if rc==75:time.sleep(65);continue
            assert rc==0
        lock_candidates()
        for f in ('offstats.py','offverify.py'):
            subprocess.run([sys.executable,'src/'+f],check=True)
def resume():
    with (D/'runtime/overnight.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Controller active. Attached to status only.')
            prev=''
            while True:
                q=read(D/'STATUS.json')
                k=(q['group'],q['stage'],q['waves'])
                if k!=prev: print(q['beijing'],k,q.get('eta'),flush=True)
                prev=k
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:time.sleep(60);continue
                return
    subprocess.run([sys.executable,'src/preflight.py'],check=True)
    verify()
    if all(complete(c) for c in GROUPS) and read(D/'STATUS.json')['stage']=='complete':
        progress()
        return
    from offmatrix import completed
    if not completed('extra',240) and time.time()<deadline:
        launch(['src/resume14.py','offline'],LOGS/'offresume.log')
    os.execv(sys.executable,[sys.executable,'src/overnight.py'])
if __name__=='__main__':
    {'inspect':progress,'resume':resume,'verify':verify,'offline':off_worker}[sys.argv[1]]()
