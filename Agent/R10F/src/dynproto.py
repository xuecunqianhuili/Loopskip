"""Physical device receipts for intact R10F B4 waves. Logical placements stay frozen."""
import protocolf as original
from protocolf import *

DYNAMIC_PLAN=OUT/'plans/dynamic.json'
IGNORED=original.IGNORED+('physical',)

def source():
    return {n:digest(OUT/n) for n in ('src/dynproto.py','src/dynworker.py')}

def signature():
    return canonical(source())

def verified():
    pl=original.verified()
    plan=read(DYNAMIC_PLAN)
    assert plan['code']==source() and plan['dynamic_sha256']==canonical(plan['code'])
    assert plan['adapter_sha256']==read(EVAL_PLAN)['adapter_sha256']
    return pl

def physical(pl,g,worker_key=None):
    assert type(g)==int and g in IDS
    entry=pl['protocol']['topology'][g]
    assert entry==dict(gpu=g,worker=g,uuid=MAP[g]['visible'],egl=MAP[g]['egl'],pci=MAP[g]['pci'])
    if worker_key is None or str(worker_key)==str(g):return entry
    assert isinstance(worker_key,str)
    device,sep,worker=worker_key.partition('.')
    assert sep and device==str(g) and worker.isdigit() and worker==str(int(worker)) and int(worker)>0
    return dict(entry,worker=worker_key)

def strip_times(row):
    return {k:v for k,v in row.items() if k not in IGNORED}

def legacy(row):
    return {k:v for k,v in strip_times(row).items() if k!='call_trace'}

def transfer_path(case,g,w):
    assert case=='F3_42' and g in IDS and w in (0,62)
    return C/'transfer'/case/f'gpu{g}'/f'wave_{w:03d}.json'

def validate_placement(entry,meta,pl,w,expected=None):
    execution=entry['execution']
    wave=pl['protocol']['waves'][w]
    logical=pl['protocol']['topology'][wave['worker']]
    assert execution['signature']==meta and execution['topology']==logical
    if 'physical' in execution:
        actual=execution['physical']
        assert actual==physical(pl,actual['gpu'],actual['worker'])
        assert execution['dynamic_sha256']==signature()
        assert all(row['physical']==actual for row in entry['rows'])
        if expected is not None:assert actual['gpu']==expected
    else:
        assert expected is None and 'dynamic_sha256' not in execution
        assert all('physical' not in row for row in entry['rows'])

def transfer(case,g,meta,pl,w):
    entry=read(transfer_path(case,g,w))
    rows=entry['rows']
    assert canonical(rows)==entry['sha256']
    validate_placement(entry,meta,pl,w,g)
    wave=pl['protocol']['waves'][w]
    validate(rows,meta,wave,pl['protocol']['topology'][wave['worker']])
    timing(rows)
    return rows

def committed(case,stage,meta,pl,w):
    assert stage in ('repeatA','repeatB','formal')
    rows=original.committed(case,stage,meta,pl,w)
    entry=read(wave_path(case,stage,w))
    assert rows==entry['rows']
    validate_placement(entry,meta,pl,w)
    return rows

def install(ef):
    """Attach only to the importing process. The signed source files stay immutable."""
    ef.committed=committed
    ef.strip_times=strip_times
    ef.legacy=legacy
    ef.IGNORED=IGNORED
    ef.verified=verified
    return ef
