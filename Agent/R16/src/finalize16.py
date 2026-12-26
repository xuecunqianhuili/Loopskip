import time,os,json
from pathlib import Path
from common import digest,read,canonical

def verify(c):
    s=c.sup
    audits=[]
    for job,args in [('waves_audit',['src/audit_waves16.py']),('train_recheck',['src/audit_train16.py']),
                     ('timing_recheck',['src/latency16.py','--verify']),('fill_recheck',['src/fill16.py','audit'])]:
        audits.append(c.spawn(job,args))
    for p in audits:c.finish(p)
    assert read('checks/waves_audit.json')['status']=='PASS'
    s.progress(detail='完成轨迹与权重复核，计算逐局配对与任务表')
    for job,script in [('report','report16'),('paired_audit','audit_pairs16'),('acceptance','accept16')]:
        c.run(job,['src/'+script+'.py'])
    assert read('checks/acceptance.json')['status']=='PASS'
    assert not c.procs
    files=['RETURN.md','launch.sh','env.sh','run_all.sh','reproduce_commands.sh','review/diagnosis.md','review/deployment.md']
    for folder,pattern in [('results','*.csv'),('results','*.json'),('results','*.md'),('checks','*.json'),('plans','*'),('weights','*'),('src','*.py'),('recordings','wave_*.json'),('checks/repeat','*/wave_*.json'),('results/latency_raw','**/*.json')]:
        files.extend(str(p) for p in sorted(Path(folder).glob(pattern)) if p.is_file())
    assert len(list(Path('recordings').glob('wave_*.json')))==500
    with s.lock:
        s.atomic('RETURN.md',Path('results/final.md').read_text())
        s.atomic('DONE',''.join(digest(k)+'  '+k+'\n' for k in files))
        s.progress(stage='DONE',detail='全部 2000 局、离线指标、延迟及配对复核通过',eta=s.now(),error=None,active={})
        s.beat()
        print(s.now(),'DONE')
