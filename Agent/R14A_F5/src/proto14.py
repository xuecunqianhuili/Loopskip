"""Signed, logical B4 records. All data sinks are private to this experiment."""
from protocolf import *
from devices import occupancy,env_for,require,rendering
D=Path(os.environ['R14ROOT'])
assert Path.cwd()==D and D.name=='R14A_F5' and OUT.name=='R10F'
CHECK=D/'checks'
RES=D/'results'
LOGS=D/'logs'
PL=D/'plans'
W=read(PL/'waves.json')
P=W['protocol']
REPEATS=P['repeat']
assert canonical(P)==PROTOCOL and P['repeat']==[62*i for i in IDS]
GROUPS=['F36','X30','R30','X138','R138','E30','L30','B30','K11']
def make(case):
    from paths14 import plan_for
    assert case in GROUPS
    route=case
    lock=None
    if case.startswith(('X','R')):
        f=PL/('locked_N2.json' if case.endswith('30') else 'locked_N5.json')
        lock=digest(f)
        assert lock==f.with_suffix('.sha256').read_text().split()[0]
        route+='_'+read(f)['winner'][case]
    cf=PL/'comparisons.json'
    assert digest(cf)==cf.with_suffix('.sha256').read_text().split()[0]
    files={k:digest(D/k) for k in ('src/paths14.py','src/worker14.py','src/proto14.py','env.sh')}
    files.update({'R10F/'+k:digest(OUT/k) for k in ('src/workerf.py','src/inference.py','src/protocolf.py','src/protocol09.py','src/fullbench.py','src/adapter/harness.py','src/adapter/eval_libero.py','src/adapter/rendering.py')})
    m=dict(read(CHECK/'protocol.json')['spec'],case=case,route=route,code=files,
           code_sha256=canonical(files),lock_sha256=lock,comparisons_sha256=digest(cf),**plan_for(route))
    assert m['noise_seed']==m['env_seed']==42 and m['model']=='F5'
    return dict(m,signature_sha256=canonical(m))
def target(case,stage,w):
    return (D/'recordings'/case if stage=='formal' else CHECK/'repeat'/case/stage)/f'wave_{w:03d}.json'
def expected(m):
    slots=m['steps_slots']
    return dict(Kv=4,N=m['N'],d=m['d'],H=8,E=8,batch=4,video_depth=30,action_blocks=m['action_blocks'],
       video_prefills=1,velocity_calls=len(slots),video_order=ORDER,action_order=[[ORDER[i] for i in s] for s in slots],steps_slots=slots)
def checked(m,stage,w):
    path=target(m['case'],stage,w)
    x=read(path)
    r=x['rows']
    assert canonical(r)==x['sha256']
    b=P['waves'][w]
    top=P['topology'][b['worker']]
    a=x['execution']
    phys=a['physical']
    assert a['signature']==m and a['stage']==stage and a['topology']==top and phys==P['topology'][phys['gpu']]
    assert a['cross_sha256']==digest(CHECK/f"gpu{phys['gpu']}.json")
    validate(r,m,b,top)
    import protocolf
    protocolf.EXPECTED_TRACE=expected(m)
    timing(r)
    for z in r:
        assert z['physical']==phys and len(z['input_sha256'])==z['requests'] and all(len(h)==64 for h in z['input_sha256'])
    return x
def comparable(r):
    return canonical([{k:v for k,v in strip_times(z).items() if k!='physical'} for z in r])
