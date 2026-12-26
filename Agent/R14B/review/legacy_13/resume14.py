"""Idempotent conductor entry, private child sessions, immutable per-wave commit files."""
import os,sys,time,subprocess,fcntl,json
from pathlib import Path
from status14 import D,bj,write
from progress import RT,L,C,read,alive
def call(*argv):
    subprocess.run([sys.executable,'src/'+argv[0]+'.py',*map(str,argv[1:])],check=True)
def busy(name):
    with (RT/(name+'.lock')).open('a') as fp:
        try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False

def prepare():
    if not (D/'STATUS.json').exists():
        write(D/'STATUS.json',dict(time=bj(),task='R14B',status='PREFLIGHT'))
    call('preflight')
    call('seal')
    if not (C/'rev_history.json').exists():call('rev_history')
    for c in ('F150','F36','L30'):
        if not (C/f'rev_archive_{c}.json').exists():call('rev_archive',c)
    from fleet import scan,available,free_min
    while not (C/'step0.json').exists():
        dev=scan()
        options=[g for g,s in dev.items() if s['free']>=free_min and s['temp']<83 and available(g)]
        if not options:
            call('progress')
            time.sleep(75)
            continue
        call('step0b',min(options,key=lambda g:(dev[g]['util'],-dev[g]['free'])))
    call('pathcheck')
    (RT/'initial_transfer_done').touch(exist_ok=True)

def validate():
    from fleet import GROUPS,ARCHIVE,RES,REPEATS,make,target,checked,check_replay,read,PL,digest
    frozen=read(PL/'frozen.json')
    assert digest(PL/'frozen.json')==(PL/'frozen.sha256').read_text().split()[0]
    for name,sha in frozen['versions'].items():
        assert digest(D/name)==sha,name
    check_replay()
    for c in GROUPS+ARCHIVE:
        if not (RES/c/'spec.json').exists():continue
        m=make(c)
        assert m==read(RES/c/'spec.json') and frozen['signatures'][c]==m['signature_sha256']
        for stage,ids in (('repeatA',REPEATS),('repeatB',REPEATS),('replay',REPEATS),('formal',range(500))):
            files=list(target(c,stage,0).parent.glob('wave_*.json'))
            count=0
            for w in ids:
                if target(c,stage,w).exists():
                    checked(m,stage,w)
                    count+=1
            assert count==len(files)
            if count:print(c,stage,count,'validated')
        if (RES/c/'run.json').exists():
            assert len(list(target(c,'formal',0).parent.glob('wave_*.json')))==500

def resume():
    lock=(RT/'resume.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return call('monitor14')
    if busy('master') or busy('verify') or (C/'acceptance.json').exists():
        call('monitor14')
        return
    prepare()
    validate()
    if not busy('master'):
        with (L/'controller.log').open('a') as fp:
            p=subprocess.Popen([sys.executable,'src/controller.py'],stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        write(RT/'last_launch.json',dict(pgid=p.pid,start=bj()))
        print('Started controller',p.pid)
    return
if __name__=='__main__':
    if sys.argv[1]=='validate':validate()
    elif sys.argv[1]=='resume':resume()
    else:raise SystemExit(2)
