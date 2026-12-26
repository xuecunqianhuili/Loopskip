"""Seal only the one complete, independently audited closed-loop run."""
from pathlib import Path
from common import digest,read
from evalproto import atomic

def verify(c):
    s=c.sup
    audits=[]
    for job,args in [('waves_audit',['src/audit_waves17.py']),('label_recheck',['src/labels17.py','--readonly']),
                     ('timing_recheck',['src/latency17.py','--verify']),('roots_recheck',['src/recheck_roots17.py']),
                     ('history_recheck',['src/history17.py','--readonly'])]:
        audits.append(c.spawn(job,args))
    for p in audits:c.finish(p)
    assert read('checks/waves_audit.json')['status']=='PASS'
    c.run('fit_recheck',['src/audit_fit17.py','--readonly'])
    c.run('native_recheck',['src/native_check17.py','--audit'])
    s.progress(detail='逐波复核与拟合复算完成，核对逐局配对、请求和任务表')
    for job,script in [('report','report17'),('paired_audit','audit_pairs17'),('writeup','writeup17'),('acceptance','accept17')]:
        c.run(job,['src/'+script+'.py'])
    proof=read('checks/acceptance.json')
    assert proof['status']=='PASS' and proof['episodes']==2000 and not c.procs
    files=['RETURN.md','launch.sh','status.sh','env.sh','run_all.sh','reproduce_commands.sh','review/diagnosis.md']
    for folder,pattern in [('results','*.csv'),('results','*.npz'),('results','*.json'),('results','*.md'),
        ('checks','*.json'),('checks','*.jsonl'),('plans','*'),('weights','*'),('src','*.py'),
        ('review/goal_gripper','**/*.json'),('review/goal_gripper','**/*.jsonl'),('collection','*/*.json'),('checkpoints/roots','*/*.json'),('checkpoints/fit','**/*.npz'),
        ('recordings','wave_*.json'),('checks/repeat','*/wave_*.json'),('results/latency_raw','**/*.json'),
        ('logs/R17','**/*_events.jsonl')]:
        files.extend(str(p) for p in sorted(Path(folder).glob(pattern)) if p.is_file())
    assert len(list(Path('recordings').glob('wave_*.json')))==500
    s.atomic('RETURN.md',Path('results/final.md').read_text())
    assert digest('RETURN.md')==digest('results/final.md')
    data=''.join(digest(k)+'  '+k+'\n' for k in files).encode()
    with s.lock:
        atomic(Path('DONE'),data,raw=True)
        s.progress(stage='DONE',detail='2,000 局、独立分叉标签、拟合、计时与配对复核通过',eta=s.now(),
                   eta_basis='实际结束时间',error=None,active={},children={},result=proof['success'],long=proof['long'])
        s.beat()
        print(s.now(),'DONE')
