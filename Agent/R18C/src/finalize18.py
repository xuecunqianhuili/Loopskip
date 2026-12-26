"""Link audits to the single locked cohort. No GPU run is allowed in acceptance."""
from pathlib import Path
from evalproto import read,digest,canonical,atomic,make
import os,sys,csv,math,json,re
R=Path.cwd()
def count(path):
    with open(path,newline='') as f:return sum(1 for _ in csv.DictReader(f))
def acceptance(ro):
    assert R.name=='R18C' and os.environ['CUDA_VISIBLE_DEVICES']==''
    for f in ('base','model','eval','verify'):
        for k,h in read('plans/'+f+'.release').items():assert digest(k)==h,k
    sig=read('plans/run.json');dep=read('plans/deployment.json')
    assert sig['signature']==canonical(sig['spec']) and sig['spec']['model']==dep['signature']
    assert dep['signature']==canonical({k:v for k,v in dep.items() if k!='signature'})
    assert dep['mapping']['original_slots']==list(range(9,15)) and dep['mapping']['steps']==[3,4] and len(dep['mapping']['plans'])==21 and dep['trainable']==[] and dep['threshold']==0
    assert dep['router_sha256']==digest('weights/router.pt')==digest('../R17/weights/router.pt')
    assert sig['spec']['inference']==read('plans/eval.json')==make()
    for k,h in dep['source'].items():assert digest(k)==h,k
    checks={p:read('checks/'+p+'.json') for p in ('assets','model_step0','history18','anchor','repeat','restart','waves_audit','stats_audit')}
    for p,d in checks.items():assert d['status']=='PASS',p
    a=checks['waves_audit'];b=checks['stats_audit']
    assert checks['repeat']['excluded']==64 and not checks['repeat']['differences']
    assert checks['restart']['resume']['dispatched']==0
    assert a['signature']==make() and not a['smoke'] and a['waves']==500 and a['episodes']==2000==b['episodes']
    assert not a['violations'] and not b['violations'] and b['tasks']==40 and a['full_last']==a['requests']
    assert set(a['calls_histogram'])<=set(map(str,range(90,97)))
    assert len(a['per_wave_sha256'])==len(list(Path('recordings').glob('wave_*.json')))==500
    for fn,h in a['per_wave_sha256'].items():assert digest(Path('recordings')/fn)==h,fn
    for fn,h in b['files'].items():assert digest(fn)==h,fn
    s=read('results/summary.json');lat=read('results/latency.json');cost=read('results/resources.json')
    required={'episodes':2000,'requests':a['requests'],'per_task_time':40,'routing':21,'suite_scores':8,'by_suite':4,
              'paired':6,'pairs_by_episode':14000,'batches':s['batches'],'b1_samples':960,'b1_paired':7,'b1_summary':8}
    for fn,n in required.items():assert count('results/'+fn+'.csv')==n,(fn,n)
    assert count('results/module_latency.csv')>0
    assert lat['status']==cost['status']=='PASS' and lat['protocol']['deployment']==a['signature']
    assert lat['protocol']['rounds']==120 and lat['protocol']['warmup']==20
    assert set(lat['cases'])=={'F150','P90-B','BS5-90','F60','P42','BS2-42','R17','R18C'}
    for c in lat['cases'].values():assert c['n']==120 and c['mean_ms']>0
    assert s['requests']==a['requests']==b['requests'] and s['success']==a['success']==b['success']
    assert s['violations']==0 and s['switches']==s['gate_changes']+s['nonempty_changes']
    assert s['full_last']==s['requests'] and s['splits']==s['non123_exec']+a['mask_counts']['123']
    primary=s['paired'][0];assert (primary['left'],primary['right'],primary['scope'])==('R18C','F150','all')
    assert primary['W']-primary['L']==s['success']-1941==b['net_R18C_minus_F150']
    assert s['physical_calls']==sum(int(k)*n for k,n in a['calls_histogram'].items()) and s['logical_calls']==90*s['requests']
    assert set(lat['extra'])=={'R18C_F150','R18C_P90-B','R18C_BS5-90','R17_F60','R17_P42','R17_BS2-42','R17_F150'}
    assert s['steps']<=sum([400,400,400,700])*500
    assert len(s['by_suite'])==4 and s['success']==sum(s['suite_success'].values())
    for p in re.findall(r'\]\(([^)]+)\)',Path('RETURN.md').read_text()):
        if p!='checks/acceptance.json':assert Path(p).is_file(),p
    proof=dict(status='PASS',run=sig['signature'],deployment=sig['spec']['deployment'],router=dep['router_sha256'],inference=a['signature']['signature_sha256'],
        source_runs={'R17':digest('../R17/DONE'),'R18A':digest('../R18A/DONE')},episodes=2000,tasks=40,success=s['success'],long=s['suite_success']['libero_10'],
        suite_success=s['suite_success'],primary=primary,requests=s['requests'],nonempty_changes=s['nonempty_changes'],violations=0,non123_exec=s['non123_exec'],
        splits=s['splits'],full_last=s['full_last'],physical=s['physical_calls'],logical=s['logical_calls'],
        checks={p:digest('checks/'+p+'.json') for p in checks},timing=digest('results/latency.json'),resources=digest('results/resources.json'),
        summary=digest('results/summary.json'),report=digest('RETURN.md'),tables=required,verify='bash reproduce_commands.sh --verify')
    receipt=Path('checks/acceptance.json')
    if ro:assert read(receipt)==proof
    else:atomic(receipt,proof)
    files=['RETURN.md','launch.sh','status.sh','env.sh','run_all.sh','reproduce_commands.sh','review/diagnosis.md','review/r17_to_r18c.diff','review/history18.json']
    for folder,pattern in [('results','*.csv'),('results','*.json'),('checks','*.json'),('plans','*.json'),('plans','*.release'),('weights','router.*'),
        ('src','*.py'),('recordings','wave_*.json'),('checks/repeat','*/wave_*.json'),('results/latency_raw','**/*.json'),
        ('logs/R18C','**/*_events.jsonl'),('logs/R18C','**/session.json'),('run/restart','**/*.json')]:
        files.extend(str(p) for p in sorted(Path(folder).glob(pattern)) if p.is_file())
    assert len(files)==len(set(files))
    done=''.join(digest(p)+'  '+p+'\n' for p in files).encode()
    if ro:assert Path('DONE').read_bytes()==done
    else:atomic(Path('DONE'),done,raw=True)
    print('R18C PASS',primary,'report',R/'RETURN.md',flush=True)

def verify(c):
    s=c.sup
    assert not c.procs
    assert len(list(Path('recordings').glob('wave_*.json')))==500
    s.progress(detail='复算两个独立冷启动、正式原始波、同场计时与归档签名')
    for name in ('base','model','eval','verify'):s.release(name)
    first=[c.spawn('wave_audit',['src/audit_waves18.py']),c.spawn('history_recheck',['src/stats18.py','--history','--readonly']),
        c.spawn('timing_recheck',['src/latency18.py','--verify'])]
    for p in first:c.finish(p)
    c.run('deployment_recheck',['src/freeze18.py','--verify'])
    c.run('recovery_recheck',['src/restart18.py','--verify'])
    s.progress(detail='500 波完整，复核五步静态与全深配对、按任务重抽和时长表')
    c.run('outcomes',['src/stats18.py'])
    s.progress(detail='从正式原始命令独立复核 2000 局五步原槽、净差、批次和统计')
    jobs=[c.spawn('audit_stats',['src/verify_stats18.py']),c.spawn('cost',['src/cost18.py'])]
    for p in jobs:c.finish(p)
    s.progress(detail='独立复核结束，生成报告与签名')
    c.run('report',['src/report18.py'])
    c.run('report_check',['src/report18.py','--verify'])
    assert not c.procs
    acceptance(False)
if __name__=='__main__':
    assert sys.argv[1:]==['--verify']
    acceptance(True)
