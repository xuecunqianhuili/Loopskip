"""Verify the accepted R14B stack and hardware without replaying historical jobs."""
from pathcheck import *
from devices import check_proc,egl_id
import subprocess
B=D.parent/'R14B'
def assets():
    assert read(CHECK/'protocol.json')==read(B/'checks/protocol.json')
    assert digest(PLAN)==digest(PL/'waves.json')==digest(B/'plans/waves.json')
    fr=read(B/'plans/frozen.json')
    assert fr['sha256']==read(CHECK/'protocol.json')['spec']['model_sha256']
    assert fr['stats_sha256']==P['stats']==digest(STATS)
    assert fr['harness']==P['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    git=['git',f'--git-dir={HARNESS}/.git',f'--work-tree={HARNESS}']
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==P['commit']
    assert not subprocess.check_output(git+['status','--porcelain'],text=True).strip()
    assert all(digest(x['file'])==x['sha256'] for x in fr['loaded'].values())
    assert read(B/'checks/acceptance_1900.json')['status']=='PASS'
    for g,top in enumerate(P['topology']):
        check_proc(g)
        assert top['uuid']==MAP[g]['visible']==egl_id(g)
        q=read(B/f'checks/gpu{g}.json')
        assert q['status']=='PASS' and q['device']==top and q['signature']==read(CHECK/'protocol.json')['spec']
        assert [k['wave'] for k in q['evidence']]==[0,62]
        for k in q['evidence']:
            w=k['wave']
            f=B/f'checks/transfer/gpu{g}/wave_{w:03d}.json'
            assert digest(f)==k['raw_sha256']
            values=[]
            for z in [read(f),read(REC/f'F5_42/wave_{w:03d}.json')]:
                assert canonical(z['rows'])==z['sha256']
                values.append(canonical([{i:j for i,j in strip_times(r).items() if i!='physical'} for r in z['rows']]))
            assert k['matched_sha256']==values[0]==values[1] and k['history_sha256']==z['sha256']
        fixed(CHECK/f'gpu{g}.json',dict(q,source=str(B/f'checks/gpu{g}.json'),source_sha256=digest(B/f'checks/gpu{g}.json'),additional_gate='step0c.gate per device and path before first wave'))
    fixed(CHECK/'step0.json',dict(status='PASS',type='assets and static definitions only',harness=P['commit'],R14B=digest(B/'plans/frozen.json'),loaded=fr['loaded'],protocol=digest(CHECK/'protocol.json'),paths=digest(PL/'paths.json'),device_checks='R14B transfers reverified, R14C execution gate mandatory in worker'))
    print('asset verification PASS')
def freeze():
    paths,pairs=build()
    assert read(PL/'paths.json')==paths and read(PL/'comparisons.json')==pairs
    assert read(CHECK/'step0.json')['status']=='PASS'
    keys=['preflight','pathcheck','seal','worker14','paths14b','step0c','proto14','fleet','case14','publish14']
    files=['src/'+k+'.py' for k in keys]+['env.sh','plans/waves.json','plans/paths.json','plans/comparisons.json','checks/protocol.json','checks/step0.json']
    info=dict(status='FROZEN',task='R14C',versions={k:digest(D/k) for k in files},signatures={c:make(c)['signature_sha256'] for c in GROUPS},
              formal=GROUPS,bench=list(paths),protocol_sha256=PROTOCOL,step=10850,harness=P['commit'],stats_sha256=P['stats'])
    seal(PL/'frozen.json',info)
    print(info['signatures'])
if __name__=='__main__':
    if 'freeze' not in sys.argv:assets()
    if 'assets' not in sys.argv:freeze()
