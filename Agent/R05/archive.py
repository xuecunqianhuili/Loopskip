"""R05 content manifest and read-only verification."""
from pathlib import Path
import csv,datetime,sys,subprocess,json,difflib
from freeze import R,P,sha
D=R.parent/'R04'
def load(path):return json.loads(Path(path).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def git(*args):return subprocess.check_output(['git','-C',str(R),*args],text=True).strip()
def asrel(p):return str(p.relative_to(R))
def scripts():
    return sorted([*R.glob('*.py'),*R.glob('*.sh'),*(R/'variants').glob('*.py'),R/'work/outputs/libero_config/config.yaml'])
def diff():
    with (R/'code.diff').open('w') as out:
        for p in scripts():
            k=asrel(p);old=D/k
            before=old.read_text().splitlines(True) if old.exists() else []
            out.writelines(difflib.unified_diff(before,p.read_text().splitlines(True),fromfile='a/'+k if old.exists() else '/dev/null',tofile='b/'+k))
def verify():
    assert __debug__
    m=load(R/'manifest.json')
    for p,h in m['files'].items():assert sha(R/p)==h,p
    hashed={}
    def same(p,h):
        p=Path(p)
        if p not in hashed:hashed[p]=sha(p)
        assert hashed[p]==h,p
    for name,run in m['groups'].items():
        root=D if run['historical'] else R
        path=root/f'plans/{name}.json'
        same(path,run['plan_sha256'])
        plan=load(path)
        for k,h in plan['source_files'].items():same(root/k,h)
        for k,h in plan['weights'].items():same(P/k,h)
        for k in ('harness_files','text'):
            for f,h in plan[k].items():same(f,h)
        assert run['unique']==2000 and run['tasks']==40
        same(run['summary'],run['summary_sha256'])
    entries=list(csv.DictReader(open(R/'raw_index.csv')))
    assert len(entries)==480
    for row in entries:
        assert row['valid']=='50' and row['sql_success']==row['json_success']
        for k in ('sqlite','task_json','aggregate'):same(row[k],row[k+'_sha256'])
    assert sha(R.parent/'FullEval/verify.py')==m['upstream_verifier']
    print('Verified',len(m['files']),'archive hashes,',len(hashed),'distinct records and dependencies. 12 x 2000 valid episodes.')
def build():
    history=load(R/'history.json')
    audit=load(R/'audit.json')
    previous=load(D/'manifest.json')
    groups={}
    keys=['E1','E2','E3',*'ABCDEFGHI']
    clock=load(R/'raw/close.json')
    assert (R/'logs/audit_verified.rc').read_text().strip()=='0'
    assert len(history['outcomes'])==len(history['decisions'])==9
    diff()
    for name in keys:
        record=audit[name]
        r=record['master']
        assert r['valid']==record['unique']==2000 and r['unresolved']==r['duplicates']==r['missing']==0
        assert r['success']==sum(t['success'] for t in record['suites'].values())
        p=(D if r['historical'] else R)/f'plans/{name}.json'
        plan=load(p)
        groups[name]={'plan':str(p),'argv':plan['argv'],**{k:record[k] for k in ('plan_sha256','summary','summary_sha256','unique','tasks')},
                      **{k:r[k] for k in ('historical','success','dynamic','mode','video_mode','H','E','N','gear_counts','elapsed_s','framework_errors','unresolved','exit_codes','start_bjt','end_bjt')}}
        if not r['historical']:
            assert load(R/f'raw/check_{name}.json')['plan_sha256']==record['plan_sha256']
            groups[name]['launch']='bash launch.sh '+name
            groups[name]['reproduction']='bash reproduce.sh replay '+name
            groups[name]['git']=next(x['git'] for x in history['outcomes'] if x['name']==name)
            groups[name]['attempts']=[load(k) for k in sorted((R/'raw').glob('run_*.json')) if load(k)['name']==name]
    assert all(row['unmatched']==0 and row['new_success']==row['base_success']+row['rescue']-row['new_failure'] for row in audit['paired'])
    base=load(R/'plans/C.json')
    raw=R/'raw'
    deps=load(raw/'env_easywam.json')
    files=set(scripts())
    for pattern in ('*.md','*.csv','*.diff','audit.json','history.json','plans/*.json','autoresearch/*/*','raw/*.json','raw/*.jsonl','raw/*.sha256','raw/start','logs/*'):
        files.update(p for p in R.glob(pattern) if p.is_file())
    save(R/'manifest.json',dict(project=str(P),output=str(R),clock=clock,threshold=1970,config='C',status='FAIL',
        policy='Joint balanced with three-step translation alignment conditional on matching gripper commands',
        new_groups=9,valid_new=18000,repeated=False,stop=history['stop'],git_head=git('rev-parse','HEAD'),
        r04_manifest=sha(D/'manifest.json'),source_r04_project=previous['project_head'],upstream_verifier=audit['verification_source'],
        harness=previous['harness'],harness_commit=previous['harness_commit'],version=base['harness'],env=deps['env'],python=deps['python'],torch=deps['packages']['torch'],
        deps='raw/env_easywam.json',runtime_extra=load(raw/'harness_dependencies.json'),
        hardware=[load(raw/f'smoke_{i}.json') for i in range(7)],weights_sha256=base['weights'],step=base['step'],epoch=10,
        checkpoint=base['checkpoint'],router=base['router'],controls={k:base[k] for k in ('settling','seed','fixed_noise','max_batch_size','batch_wait_ms','envs_per_gpu','graphs','epsilon','video_threshold')},
        precision='fp32 weights, bfloat16 autocast',protocol='LIBERO Spatial/Object/Goal/10, 10 x 50 official states per suite, 400/400/400/700',
        base_noise_sha256=load(raw/'check_C.json')['observations']['native']['noise_sha256'],
        exception='F reverses the sign of the same CPU tensor on prolonged stagnation only',
        best_command='bash '+str(R/'reproduce.sh')+' best',raw_index='raw_index.csv',health='logs/health.jsonl',
        retry=history['recovery'],groups=groups,files={asrel(p):sha(p) for p in sorted(files)}))
    print('Manifest created.')
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='verify':verify()
    else:raise ValueError('build or verify')
