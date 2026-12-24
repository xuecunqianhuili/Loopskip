"""Re-run independent readers and match all published artifacts from scratch on CPU."""
import csv,os,re,subprocess,sys
from protocol11 import *
from decision11 import decide,DEC,selection
from report11 import report
from timing11 import verify_file,timing_source_sha256
from audit_b1_11 import verify as replay_b1
def execute(*cmd):
    subprocess.run([sys.executable,'src/'+cmd[0]+'.py',*cmd[1:]],check=True)


def training_evidence(weight):
    """Read-only reconstruction. Never regenerate a missing receipt or EMA archive here."""
    from merge11 import FULL,EMA,M1,RECEIPT,check_archives
    from state09 import verified as load_checkpoint
    from train11 import validate,tracefile
    state,meta=check_archives()
    cfg=state['contract']
    artifacts=[P/'train_gpus.json',P/'train_gpus.sha256',EMA,EMA.with_suffix('.json'),
               M1.with_suffix('.json'),C/'train_M1.json',C/'regression11.json',
               C/'zero_deployment.json',C/'merge_M1.json',C/'gates_M1.json',LOG/'train_M1.csv']
    for step in (500,1000,1500,2000,2170):
        file=FULL.with_name(f'step_{step:05d}.pt')
        obj=state if step==2170 else load_checkpoint(file)
        validate(obj,cfg,step)
        assert obj['frozen_sha256']==state['frozen_sha256']
        artifacts.extend([file,file.with_suffix('.json')])
    keys={f'{seed}/{active}/{r}' for seed in (42,43) for active in (4,3,1) for r in 'SCAB'}
    zero=read(C/'zero_deployment.json')
    old=read(C/'gates_C3.json')['traces']
    assert zero['status']=='PASS' and zero['bitwise'] and zero['base_sha256']==C3_SHA
    assert zero['traces']=={key:old[key]['deployed'] for key in keys}
    reg=read(C/'regression11.json')
    folder=Path(reg['sandbox']).resolve()
    assert folder==C/f"restart_m{cfg['micro']}" and read(folder/'verify.json')==reg
    artifacts.append(folder/'verify.json')
    for mode in ('gradient','continuous','half','interrupt','reload'):
        file=folder/f'{mode}.json'
        stage=read(file)
        assert stage['status']=='PASS' and stage['mode']==mode and stage['contract']==reg['contract']
        artifacts.append(file)
    gradient=read(folder/'gradient.json')
    assert len(gradient['ranks'])==4
    for rank,row in enumerate(gradient['ranks']):
        assert row['rank']==rank and row['lanes']==cfg['lanes'][rank]
        assert row['physical_gpu']==cfg['physical_ids'][rank]
        gate=row['gradient']
        assert gate['initial']==cfg['initial'] and gate['frozen']==state['frozen_sha256']
        for route in 'AB':
            assert gate['routes'][route]['identical'] and len(gate['routes'][route]['graph_sha256'])==64
        assert [v['global_valid'] for v in row['comparison']]==[128,128,81]
        for v in row['comparison']:
            assert len(v['reduced_once'])==len(set(v['reduced_once']))==48
            assert v['manual_relative_l2']<1.e-5
        for t in range(1,13):
            expected=reg['trace_sha256'][str(rank)][t-1]
            for root in (folder/'continuous',folder/'split',FULL.parent):
                trace=tracefile(root,rank,t)
                assert canonical(read(trace))==expected
                artifacts.append(trace)
    merged=read(C/'merge_M1.json')
    assert merged['status']=='PASS' and merged['bitwise'] and merged['source']==meta['source']
    assert merged['sha256']==meta['sha256']==weight and merged['step']==2170
    assert merged['checkpoint_sha256']==meta['archives'][str(FULL)]
    assert merged['ema_sha256']==meta['ema_sha256'] and merged['base_sha256']==C3_SHA
    assert merged['aliases']==len(meta['aliases'])==338 and merged['changed']==len(meta['changed'])==24
    assert merged['unchanged']==meta['unchanged']>0
    assert len(merged['evidence'])==3 and merged['evidence'][str(RECEIPT)]==digest(RECEIPT)
    traces=read(C/'gates_M1.json')['traces']
    modes={}
    for name,sha in merged['evidence'].items():
        file=Path(name).resolve()
        assert file.parent==C and digest(file)==sha
        artifacts.append(file)
        if file==RECEIPT:
            continue
        evidence=read(file)
        assert evidence['status']=='PASS' and evidence['sha256']==weight and evidence['source']==meta['source']
        assert evidence['uuid']==merged['uuid'] and evidence['gpu'] in PHYSICAL
        assert evidence['traces']=={k:traces[k]['deployed'] for k in keys}
        modes[evidence['mode']]=evidence['pid']
    assert set(modes)=={'canonical','clean'} and len(set(modes.values()))==2
    return artifacts


def verify_rebind():
    from worker11 import fixed
    from collections import Counter
    root=OUT/'review/eight_gpu'
    reference=root/'recordings/C3_S42'
    previous=read(root/'results/C3_S42/run.json')
    files=sorted((OUT/'recordings/C3_S42').glob('wave_*.json'))
    assert len(files)==500
    changed=Counter()
    for f in files:
        assert digest(reference/f.name)==previous['wave_sha256'][f.name]
        left,right=[fixed(read(x)['rows']) for x in (f,reference/f.name)]
        for x,y in zip(left,right,strict=True):
            diff={k for k in x if x[k]!=y[k]}
            assert diff=={'protocol_sha256','topology_sha256'}|({'gpu','uuid','pci','egl'} if x['worker']==7 else set())
            changed.update(diff)
    path=OUT/'review/S42_rebinding.json'
    assert read(path)==dict(status='PASS',waves=len(files),episodes=len(files)*4,changed=dict(changed),timing='excluded',old_manifest=digest(root/'plans/manifest.json'),manifest=digest(MAN),old_run=digest(root/'results/C3_S42/run.json'))
    return path

def verify_case_tables(cases):
    def rows(path):
        with path.open(newline='') as f:
            return list(csv.DictReader(f))
    files=[]
    for name in ('summary','latency','per_task_time','paired','per_task','paired_time','transition'):
        filename=name+'.csv'
        full=rows(RESULTS/filename)
        for case in cases:
            model,route,seed=case[:2],case[3],case[-2:]
            expected=[]
            for row in full:
                if row['model']!=model or row.get('noise_seed',seed)!=seed:continue
                if row.get('path',route)!=route:continue
                if 'comparison' in row and route not in (row['comparison'][0],row['comparison'][-1]):continue
                expected.append(row)
            path=RESULTS/case/filename
            assert expected and expected==rows(path),path
            files.append(path)
    return files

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
            assert b['protocol']['timing_source_sha256']==timing_source_sha256() and b['gpu']==0
            assert replay_b1(m,seed)['status']=='PASS'
            if seed==43:assert SEL.stat().st_mtime_ns<path.stat().st_mtime_ns
    assert decide()==locked(DEC)
    training_files=[]
    if len(models)==2:
        training_files=training_evidence(weight['M1'])
    else:
        assert not list((OUT/'checkpoints').rglob('*.pt')) and not (C/'zero_deployment.json').exists()
    execute('time42_cpu11')
    execute('pair_review11')
    review=read(C/'pair_review.json')
    assert review['status']=='PASS' and not review['disagreements'] and len(review['tables'])==11
    assert all(digest(RESULTS/k)==v for k,v in review['tables'].items())
    case_files=verify_case_tables(cases)
    doc,info=report()
    assert doc==(OUT/'RETURN.md').read_text() and info==read(RESULTS/'R12_handoff.json')
    for link in re.findall(r'\]\(([^)]+)\)',doc):
        if link!='checks/final_validation.json':assert (OUT/link).is_file(),link
    files=[verify_rebind(),OUT/'review/b1_C3_42_reuse.json',*training_files,OUT/'reproduce_commands.sh',OUT/'env.sh',OUT/'weights.sha256',OUT/'RETURN.md',MAN,SEL,DEC,*sorted((OUT/'src').rglob('*.py')),
        *sorted(RESULTS.glob('*.csv')),*sorted(RESULTS.glob('*.json')),*sorted((OUT/'review/profiler').glob('*'))]
    index={str(f.relative_to(OUT)):digest(f) for f in files+case_files}
    value=dict(status='PASS',models=models,cases=cases,formal_episodes=2000*len(cases),excluded_G3=64*len(cases),
        waves=500*len(cases),weights=weight,reused=0,protocol_sha256=manifest['protocol_sha256'],topology_sha256=CURRENT_TOPO,
        raw=result_map,paired_episodes=2000,raw_checks=digest(C/'pair_review.json'),provenance=index)
    save(C/'final_validation.json',value)
    print('R11 PASS',value['formal_episodes'],digest(OUT/'RETURN.md'))
if __name__=='__main__':main()
