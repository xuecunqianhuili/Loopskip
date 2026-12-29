"""Autonomous native confirmation, one release, cold tests, and prespecified scored runs."""
import time,sys,os,statistics
from pathlib import Path
from collections import Counter
import pipeline as c
import fleet
from executor import command
from evalproto import read,atomic,canonical,digest,D
from inspectb import lines
def room(M):
    # No outcomes in this forecast. Estimate throughput by durable work, with a loading allowance.
    l=[x for x in lines('logs/commits.jsonl') if x['stage'] in ('dev','independent','formal')]
    last=l[-120:]
    mean=statistics.mean(x['seconds'] for x in last)
    t=time.time()
    rate=3600/mean
    if len(last)>24:
        observed=3600*(len(last)-1)/(last[-1]['ts']-last[0]['ts'])
        rate=max(.85*rate,min(observed,rate*8))
    # A one-worker forecast remains the default until effective concurrency changes it.
    reserve=1032/(rate*.84)+1.12
    left=(M.deadline-t)/3600
    v=dict(at=M.bj(),waves=len(last),wave_s=mean,hourly=rate,reserve_h=reserve,left_h=left,
           latest_freeze=M.bj(M.deadline-reserve*3600))
    M.update(forecast=v);M.log('logs/forecast.jsonl',v);M.pulse()
    return v
def step(M,name,*args):
    M.update(batch=name)
    return command(M,dict(name=name,args=list(args)))
def active(M):
    if (M.S.get('dispatch')!='shared_uuid_incremental' and Path('run/drain').exists()) or time.time()>M.deadline-120:
        M.update(stage='DEADLINE' if time.time()>M.deadline-120 else 'PAUSED');M.pulse();return False
    return True
def confirm(M):
    if Path('plans/finalists.json').is_file():return True
    if not Path('plans/shortlist.json').is_file():step(M,'screen','src/comparison.py','screen')
    chosen=read('plans/shortlist.json')['spec']['cases']
    # First obtain genuinely new paired roots, then test the reserved native tail.
    for i,(stage,blocks) in enumerate([('independent',[0]),('dev',[3]),('independent',[1]),('dev',[1,2]),('independent',[2,3])]):
        if not active(M):return False
        jobs=[(k,w) for block in blocks for w in range(block,160,4) for k in ['R17',*chosen]]
        name=f'confirm_{i}_{stage}'
        path=Path('plans')/(name+'.json')
        left=[a for a in jobs if not fleet.evalb.target(stage,*a).exists()]
        if Path('checks/confirm_cutoff.json').exists():break
        if not left and path.is_file():continue
        info=room(M)
        need=len(left)/(info['hourly']*.87)+.07
        if (path.is_file() and not read(path)['spec']['advance']) or (not path.is_file() and info['left_h']-info['reserve_h']<need):
            if not path.is_file():
                z=dict(advance=False,forecast=info,needed_h=need,jobs=[list(x) for x in jobs])
                atomic(path,dict(spec=z,signature=canonical(z)))
            break
        if not path.is_file():
            z=dict(advance=True,forecast=info,needed_h=need,jobs=[list(x) for x in jobs])
            atomic(path,dict(spec=z,signature=canonical(z)))
        req=read(path)
        assert req['signature']==canonical(req['spec']) and req['spec']['jobs']==[list(x) for x in jobs]
        M.update(batch=name)
        if not fleet.start_phase(M,stage,jobs):
            if not active(M):return False
            missing=[list(pair) for pair in jobs if not fleet.evalb.target(stage,*pair).is_file()]
            atomic(Path('checks/confirm_cutoff.json'),dict(stage=stage,name=name,status='RESOURCE_CUTOFF',missing=missing))
            break
    if not active(M):return False
    step(M,'selection','src/comparison.py','select')
    return True
def package(M):
    for st in ('dev','independent'):
        if any(Path(st).glob('*/wave_*.json')) and not Path(f'checks/independent_{st}.json').exists():
            step(M,'independent_'+st,'src/verify_waves.py','--stage',st,'--seal')
    if not Path('plans/deployment.json').is_file():step(M,'freeze','src/freeze.py','freeze')
    step(M,'clean_reload','src/freeze.py','check')
    if not Path('checks/repeat.json').exists():
        for st in ('repeatA','repeatB'):
            if not active(M):return False
            M.update(batch=st)
            if not fleet.start_phase(M,st,[(k,w) for k in ['Adaptive','Shuffle'] for w in range(0,160,20)]):return False
        step(M,'repeat','src/evalb.py','audit_repeat')
    if not Path('checks/history.json').exists():step(M,'archives','src/histb.py')
    return True
def benchmark(M,wait):
    if not active(M):return False
    M.update(batch='B1')
    return command(M,dict(name='timing',args=['src/timeb.py'],gpu=True,timing_path='results',optional_wait=wait))
def scored(M):
    if not active(M):return False
    need=room(M)
    if not any(Path('recordings').glob('*/wave_*.json')):
        if need['reserve_h']>need['left_h']:Path('run/primary_first').touch()
        if not Path('results/latency.json').exists() and need['left_h']>need['reserve_h']*.75:
            if not benchmark(M,300):return False
    if not active(M):return False
    M.update(batch='official')
    if not fleet.start_phase(M,'formal',[(k,w) for k in ['Adaptive','Shuffle'] for w in range(500)]):return False
    if not Path('results/latency.json').exists() and active(M):
        if not benchmark(M,max(0,min(2400,M.deadline-time.time()-1100))):return False
    return True
def output(M):
    for name,args in [('aggregate',['src/aggregateb.py']),('independent_formal',['src/verify_waves.py','--stage','formal','--seal']),
              ('variation',['src/variation.py','--formal']),('crosscheck',['src/crosscheck.py']),('recompute',['src/aggregateb.py','--readonly']),
              ('verify_results',['src/verify_waves.py','--stage','formal','--readonly']),('readback',['src/crosscheck.py','--readonly'])]:
        if not active(M):return False
        step(M,name,*args)
    Path('run/publishing').touch()
    step(M,'publish','src/reportb.py')
    step(M,'verify_report','src/reportb.py','--verify')
    M.update(stage='DONE',verified=True,episodes=4000,batch='archived',sha256=digest('RETURN.md'),keys_pending=0,
             B1='PASS' if Path('results/latency.json').is_file() else 'B1_PENDING')
    M.pulse();return True
def advance(M):
    for p in sorted(Path('plans/queue').glob('*.json')):
        assert read(Path('checks/queue')/p.name)['signature']==read(p)['signature']
    for action in [confirm,package,scored,output]:
        if not active(M) or not action(M):
            M.update(stage='DEADLINE' if time.time()>=M.deadline-120 else 'PAUSED')
            M.pulse();return
