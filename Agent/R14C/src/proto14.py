"""Signed, logical B4 records. All data sinks are private to this experiment."""
from protocolf import *
from devices import occupancy,env_for,require,rendering
D=Path(os.environ['R14ROOT'])
assert Path.cwd()==D and D.parent==OUT.parent and D.name=='R14C' and OUT.name=='R10F'
CHECK=D/'checks'
RES=D/'results'
LOGS=D/'logs'
PL=D/'plans'
W=read(PL/'waves.json')
P=W['protocol']
REPEATS=P['repeat']
assert canonical(P)==PROTOCOL and P['repeat']==[62*i for i in IDS]
GROUPS=['BS5-90','BS2-42']
ARCHIVE=['P90-B','P42','F150','F60']
def make(case):
    from paths14b import plan_for
    assert case in GROUPS+ARCHIVE
    route=case
    lock=digest(PL/'paths.json')
    assert plan_for(case)==read(PL/'paths.json')[case]
    cf=PL/'comparisons.json'
    assert digest(cf)==cf.with_suffix('.sha256').read_text().split()[0]
    files={k:digest(D/k) for k in ('src/paths14b.py','src/step0c.py','src/pathcheck.py','src/worker14.py','src/proto14.py','env.sh')}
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
    cert=CHECK/a['path_check_file']
    assert cert==CHECK/f"path_gpu{phys['gpu']}_{m['case']}.json"
    assert read(cert)['status']=='PASS' and read(cert)['case']==m['case']
    assert a['path_check_sha256']==digest(cert)
    validate(r,m,b,top)
    import protocolf
    protocolf.EXPECTED_TRACE=expected(m)
    timing(r)
    for z in r:
        assert z['physical']==phys and len(z['input_sha256'])==z['requests'] and all(len(h)==64 for h in z['input_sha256'])
        for k in ('normalized_sha256','proprio_sha256'):
            assert len(z[k])==z['requests'] and all(len(h)==64 for h in z[k])
        assert 0<z['reset_start_ns']<z['start_ns']
        for start,a,b_,end,ms in zip(*(z[k] for k in ('request_start_ns','service_start_ns','service_end_ns','request_end_ns','batch_ms')),strict=True):
            assert start<=a<b_<=end and (b_-a)*1.e-6==ms
    return x
def comparable(r):
    return canonical([{k:v for k,v in strip_times(z).items() if k not in ('physical','reset_start_ns','service_start_ns','service_end_ns')} for z in r])
