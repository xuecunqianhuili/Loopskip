"""Freeze all paths and test identifiers before any scoring worker can start."""
from proto14 import *
import stat
A=OUT.parent/'R14A_F5'
def seal():
    assert read(A/'checks/acceptance.json')['status']=='PASS'
    assert digest(A/'plans/waves.json')==digest(PL/'waves.json')==digest(PLAN)
    for file in ('paths','comparisons'):
        assert digest(PL/(file+'.json'))==(PL/(file+'.sha256')).read_text().split()[0]
    calls=read(PL/'comparisons.json')['calls']
    proposals=read(PL/'paths.json')
    assert set(calls)==set(proposals)==set(GROUPS+ARCHIVE)
    for k,v in proposals.items():
        assert v['depths']==calls[k] and v['N']==len(calls[k]) and v['action_blocks']==sum(calls[k])
    assert P['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    git=['git',f'--git-dir={HARNESS}/.git',f'--work-tree={HARNESS}']
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==P['commit']
    assert not subprocess.check_output(git+['status','--porcelain'],text=True).strip()
    from adapter import eval_libero,harness,rendering
    import vla_eval, vla_eval.runners, loopedwam.models.elastic, inference, fullbench
    loaded={m.__name__:{'file':str(Path(m.__file__).resolve()),'sha256':digest(m.__file__)} for m in
        [eval_libero,harness,rendering,vla_eval,vla_eval.runners,loopedwam.models.elastic,inference,fullbench]}
    assert Path(vla_eval.runners.__file__).resolve().is_relative_to(HARNESS/'src')
    assert all(egl_id(g)==MAP[g]['visible'] for g in IDS)
    versions={k:digest(D/k) for k in ('src/preflight.py','src/seal.py','src/replay.py','src/publish14.py',
        'src/worker14.py','src/paths14b.py','src/step0b.py','src/proto14.py','src/fleet.py','src/case14.py',
        'env.sh','plans/waves.json','plans/paths.json','plans/comparisons.json','checks/protocol.json')}
    old={k:digest(A/k) for k in ('RETURN.md','reproduce_commands.sh','checks/acceptance.json','review/paths.md',
       'src/paths14.py','src/worker14.py','src/fleet.py','src/replay.py','plans/waves.json')}
    info=dict(status='FROZEN',task='R14B',versions=versions,R14A=old,R11_paths=digest(D.parent/'R11/src/paths11.py'),
        F5=str(model_path('F5')),step=10850,sha256=read(CHECK/'protocol.json')['spec']['model_sha256'],stats=str(STATS),
        stats_sha256=P['stats'],loaded=loaded,harness=P['commit'],harness_changes=[],references=ARCHIVE,priority=GROUPS,
        signatures={c:make(c)['signature_sha256'] for c in calls},protocol_sha256=PROTOCOL,
        wave_signature='sha256 of spec, case and wave number',script_policy='code and protocols signed before scoring',
        history='500/500 raw waves plus eight cold replay waves per path',cold='8 waves x 2 independent processes',
        targets={'Slow':[97.,1.],'Balanced':[96.5,1.5],'Fast':[95.,2.],'Extreme':[93.,2.5]})
    f=PL/'frozen.json'
    atomic(f,info)
    atomic(f.with_suffix('.sha256'),(digest(f)+'  frozen.json\n').encode(),raw=True)
    for q in (f,f.with_suffix('.sha256'),PL/'waves.json'):q.chmod(0o400)
    print('R14B',digest(f),list(calls))
if __name__=='__main__':seal()
