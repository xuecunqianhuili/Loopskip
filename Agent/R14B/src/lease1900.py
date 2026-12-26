"""Enforce the live lease allowlist on legacy owner-map refreshes. Never start or interrupt a worker."""
from progress import *
lock=(RT/'lease_policy.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
write(RT/'lease_policy.json',dict(pid=os.getpid(),time=bj()))
last=0
while not (RT/'release_deferred').exists():
    f=RT/'owners.json'
    if f.exists() and (mtime:=f.stat().st_mtime_ns)!=last:
        with (RT/'tick.lock').open('a') as fl:
            fcntl.flock(fl,fcntl.LOCK_EX)
            tick=read(RT/'scope_tick.json')
            owners=read(f)
            if owners!=tick['owners']:
                pending=tick['queue']
                admitted={k:('bench' if v=='bench' else tick['owners'].get(k,pending[0])) for k,v in owners.items()} if pending else {k:v for k,v in owners.items() if v=='bench'}
                if pending:
                    for g in admitted:
                        if owners[g]!='bench' and admitted[g] not in pending:admitted[g]=pending[0]
                if admitted!=owners:
                    write(f,admitted)
                    with (L/'lease_policy.jsonl').open('a') as out:print(json.dumps(dict(at=bj(),old=owners,valid=admitted)),file=out)
            last=f.stat().st_mtime_ns
    time.sleep(.15)
