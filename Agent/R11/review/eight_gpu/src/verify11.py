"""Re-run independent readers and match all published artifacts from scratch on CPU."""
import os,re,subprocess,sys
from protocol11 import *
from decision11 import decide,DEC,selection
from report11 import report
from timing11 import verify_file
from audit_b1_11 import verify as replay_b1
def execute(*cmd):
    subprocess.run([sys.executable,'src/'+cmd[0]+'.py',*cmd[1:]],check=True)
def main():
    manifest=verified()
    assert manifest==make_manifest()
    old=historical_protocol()
    current=protocol09.plan(IDS)
    assert all(old['protocol'][k]==x for k,x in current['protocol'].items() if k!='code')
    sel=locked(SEL)
    models=['C3','M1'] if locked(DEC)['trigger'] else ['C3']
    cases=[];weight={};result_map={}
    for model in models:
        w=digest(model_path(model));weight[model]=w
        gates=read(C/f'gates_{model}.json')
        assert gates['sha256']==w and gates['status']==gates['G1']==gates['G2']=='PASS'
        assert all(digest(k)==v for k,v in gates['sources'].items())
        assert gates['plans']==fixed() and gates['feature_reuse_bitwise']==list('SCAB')
        assert gates['perturbation']['delta']['B']['max_abs']==0<gates['perturbation']['delta']['A']['max_abs']
        for t in gates['traces'].values():
            if 'reference' in t:assert t['reference']==t['deployed'] and t['bitwise']
            else:assert t['bitwise_A']
    assert (OUT/'weights.sha256').read_text()==''.join(f'{h}  {model_path(m)}\n' for m,h in weight.items())
    for seed,order in [(42,'SCAB'),(43,'BACS')]:
        if seed==43:assert selection()==sel
        for m in models:
            for r in order:
                case=f'{m}_{r}{seed}'
                cases.append(case)
                print('review',case,flush=True)
                folder=RESULTS/case
                data=spec(case,manifest)
                assert read(folder/'spec.json')==data
                if seed==43:assert SEL.stat().st_mtime_ns<(folder/'spec.json').stat().st_mtime_ns
                execute('raw_review11',case)
                a=read(C/f'raw_{case}.json')
                assert a['status']=='PASS' and a['G3_pairs']==32
                assert a['episodes']==2000 and a['waves']==500 and a['historical_differences'] in (0,None)
                result_map[case]=dict(episodes=a['episodes_sha256'],run=a['run_sha256'],review=digest(C/f'raw_{case}.json'),
                    G3=digest(C/f'G3_{case}.json'),success=a['success'],long=a['long_success'])
            path=RESULTS/f'b1_{m}_{seed}.json'
            b=verify_file(path)
            assert b['protocol']['timing_source_sha256']==digest(OUT/'src/timing11.py') and b['gpu']==0
            assert replay_b1(m,seed)['status']=='PASS'
            if seed==43:assert SEL.stat().st_mtime_ns<path.stat().st_mtime_ns
    assert decide()==locked(DEC)
    if len(models)==2:
        for d in ('zero_deployment','regression11','train_M1','merge_M1'):
            assert read(C/(d+'.json'))['status']=='PASS'
        tr=read(C/'train_M1.json')
        assert tr['valid_windows']==277713 and tr['step']==2170 and tr['first12_exact']
        for k in (500,1000,1500,2000,2170):
            f=OUT/f'checkpoints/M1/step_{k:05d}.pt'
            assert digest(f)==read(f.with_suffix('.json'))['sha256']
        assert read(C/'merge_M1.json')['sha256']==weight['M1']
    else:
        assert not list((OUT/'checkpoints').rglob('*.pt')) and not (C/'zero_deployment.json').exists()
    execute('pair_review11')
    review=read(C/'pair_review.json')
    assert review['status']=='PASS' and not review['disagreements'] and len(review['tables'])==11
    assert all(digest(RESULTS/k)==v for k,v in review['tables'].items())
    doc,info=report()
    assert doc==(OUT/'RETURN.md').read_text() and info==read(RESULTS/'R12_handoff.json')
    for link in re.findall(r'\]\(([^)]+)\)',doc):
        if link!='checks/final_validation.json':assert (OUT/link).is_file(),link
    files=[OUT/'reproduce_commands.sh',OUT/'env.sh',OUT/'weights.sha256',OUT/'RETURN.md',MAN,SEL,DEC,*sorted((OUT/'src').rglob('*.py')),
        *sorted(RESULTS.glob('*.csv')),*sorted(RESULTS.glob('*.json')),*sorted((OUT/'review/profiler').glob('*'))]
    index={str(f.relative_to(OUT)):digest(f) for f in files}
    value=dict(status='PASS',models=models,cases=cases,formal_episodes=2000*len(cases),excluded_G3=64*len(cases),
        waves=500*len(cases),weights=weight,reused=0,protocol_sha256=manifest['protocol_sha256'],topology_sha256=TOPO,
        raw=result_map,paired_episodes=2000,raw_checks=digest(C/'pair_review.json'),provenance=index)
    save(C/'final_validation.json',value)
    print('R11 PASS',value['formal_episodes'],digest(OUT/'RETURN.md'))
if __name__=='__main__':main()
