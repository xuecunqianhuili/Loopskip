"""Dev200 advances in four stages. Each cell has one leased path pair per stage."""
from functools import lru_cache
from base19 import *
D='robotwin'
PAIRS=(('P42','BS2-42'),('F60','U36'))
STAGES=tuple((trial,pair) for trial in range(2) for pair in PAIRS)
PUB=A/D/'protocol.json'
def lock_split():
    cfg=read(PUB);ref=read(TW/'READY.json');manifest=TW/'manifest.jsonl'
    check(cfg['status']=='READY' and cfg['split']==SPLIT and cfg['denominator']==200 and ref['split']==SPLIT,'dev200 required')
    h=sha(manifest)
    check(ref.get('manifest_sha256',ref.get('sha256'))==h and len(manifest.read_text().splitlines())==200,'manifest')
    lock=dict(protocol=sha(PUB),manifest_sha256=h,ready_sha256=sha(TW/'READY.json'),split=SPLIT)
    write(A/'control/dev200_lock.json',lock,seal=True)
    return lock

def _cell(x):
    return type(x) is int and 0<=x<100


def _frontier(done):
    """Validate an unordered set of committed rows and find the first open stage."""
    check(isinstance(done,(set,frozenset)), 'expected Dev200 committed key set')
    for key in done:
        check(isinstance(key,tuple) and len(key)==3 and key[0] in CASES and _cell(key[1])
              and type(key[2]) is int and key[2] in (0,1), 'out of split row')
    active=None
    for trial,pair in STAGES:
        n=0
        for cell in range(100):
            first=(pair[0],cell,trial) in done
            second=(pair[1],cell,trial) in done
            check(first or not second,'Dev200 pair prefix mismatch')
            n+=first+second
        check(active is None or n==0,'Dev200 stage prefix mismatch')
        if active is None and n<200:
            active=(trial,pair)
    return active


def valid_prefix(done):
    _frontier(done)
    return True


def _missing(done,trial,pair,cell):
    return [dict(case=c,cell=cell,start=trial,stop=trial+1)
            for c in pair if (c,cell,trial) not in done]


def tasks(done):
    """Canonical order of all remaining work, including stages still behind barriers."""
    valid_prefix(done)
    for trial,pair in STAGES:
        for cell in range(100):
            yield from _missing(done,trial,pair,cell)


def _key(trial,pair,cell):
    return f'{D}-score-pair{PAIRS.index(pair)}-{cell:03d}-{trial}'


def shard_key(job):
    """The same flock protects a full pair and its interrupted second half."""
    case,cell,trial=job.get('case'),job.get('cell'),job.get('start')
    check(job.get('domain')==D and job.get('stage')=='score' and case in CASES
          and _cell(cell) and type(trial) is int and trial in (0,1)
          and type(job.get('stop')) is int and job['stop']==trial+1,'invalid Dev200 shard')
    pair=next(pair for pair in PAIRS if case in pair)
    return _key(trial,pair,cell)


@lru_cache(maxsize=1024)
def _verify_row(path,stamp,case,cell,trial):
    # Rows are immutable hard links. Re-check a replaced or modified file even
    # if its name stays the same. Keep no policy outputs in the scheduler.
    x=signed(path)
    check(x['domain']==D and x['route']=='E-'+case and x['id']==path.stem
          and x['cell']==cell and x['trial_index']==trial,'Dev200 committed row mismatch')
    return x['pairing_key'],x['scene_digest']


def _committed():
    from rollup import dest
    done=set()
    identities={}
    # A later stage (or second route) can appear while we scan. Read it first,
    # then visit the immutable prerequisites which must have been linked earlier.
    for trial,pair in reversed(STAGES):
        for case in reversed(pair):
            for path in (dest(D,case)/'rows').glob('*.json'):
                cell,i=map(int,path.stem.split('-'))
                check(path.name==f'{cell:03}-{i:03}.json' and _cell(cell) and i in (0,1),
                      'invalid Dev200 key')
                if i!=trial:
                    continue
                check(not path.is_symlink(),'Dev200 symlink row')
                st=path.stat()
                stamp=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
                identity=_verify_row(path,stamp,case,cell,i)
                check(identities.setdefault((cell,i),identity)==identity,'Dev200 pairing mismatch')
                done.add((case,cell,i))
    return done


def _select(done,exclude_cells,lease):
    active=_frontier(done)
    excluded=set(exclude_cells)
    check(all(_cell(c) for c in excluded),'invalid Dev200 reservation')
    if active is None:
        return []
    trial,pair=active
    for cell in range(100):
        if cell in excluded or (lease and lease!=_key(trial,pair,cell)):
            continue
        jobs=_missing(done,trial,pair,cell)
        if jobs:
            return jobs
    # Reserving every missing cell never opens the next stage.
    return []


def batch(exclude_cells=()):
    # A request19 worker checks batch()[0] again before each route. Its
    # supervisor's stable lease confines that lookup to its own cell and stage.
    return _select(_committed(),exclude_cells,os.environ.get('R19A_LEASE'))


def envelope(job):
    check(job['stage'] in ('gate','score','timing') and job['domain']==D,'invalid job')
    check(job.get('dev200')==lock_split(),'legacy job or changed split')
    if job['stage']=='score':
        key=shard_key(job)
        check(os.environ.get('R19A_LEASE',key)==key,'Dev200 lease mismatch')
        jobs=_select(_committed(),(),key)
        check(jobs and canon(jobs)==canon(job.get('items')) and
              all(job[k]==v for k,v in jobs[0].items()),'Dev200 pair assignment mismatch')
