"""Orchestrate the gated stages in r06_untie_loop. Never repeat a valid episode."""
import traceback,subprocess,sys,time,os,fcntl
from common import *
from devices import snapshot,now,env_for
from dispatch import dry,full
from round06 import run

def state(name,**fields):
    data=dict(stage=name,utc=now(),time=time.time(),pid=os.getpid(),**fields)
    print(data,flush=True)
    save(LOG/'state.json',data)
    with (LOG/'progress.jsonl').open('a') as f: print(json.dumps(data),file=f)

def single(label,exe,script,*args,gpu=0):
    state(label)
    env=None
    if gpu is not None:
        info=snapshot()
        assert gpu in info['eligible']
        env=env_for([gpu])
    with (LOG/f'{label}.log').open('a') as fp:
        subprocess.run([os.environ[exe],f'src/{script}.py',*args],env=env,stdout=fp,stderr=fp,check=True)

def train(stage):
    if (OUT/f'training/{stage}/done.json').exists(): return
    if not (C/f'{stage}_dry.json').exists():
        if not (C/f'{stage}_sizing.json').exists():
            idx=min(snapshot()['devices'],key=lambda g:g['available_mib'])['id']
            single(stage+'_sizing','TRAIN','capacity',stage,gpu=idx)
        state('DRY',model=stage)
        dry(stage)
    state('TRAIN',model=stage)
    full(stage,resume='--resume' in sys.argv and (OUT/f'training/{stage}/restart.pt').exists())
    state('TRAINED',model=stage)

def evaluate(label):
    path=LOG/f'eval_{label}_times.json'
    if path.exists() and read(path).get('ended'):
        done=read(path)
        assert done['total']==2000 and done['errors']==0
        return sum(done['counts'].values())
    state('EVAL',case=label)
    total=run(label)
    state('EVALUATED',case=label,wins=total)
    single('incremental','TRAIN','report','partial',gpu=None)
    return total

def sequence():
    assert os.getenv('TMUX') and read(C/'step0_parity.json')['status']=='PASS'
    train('P1')
    for tag in ('ep6','ep3'):
        if not (C/f'{tag}_export.json').exists(): single('merge_'+tag,'TRAIN','merge06',tag)
    if not (C/'base.json').exists():
        score=evaluate('P1_N5')
        evaluate('P1_N2'); evaluate('P1_N6')
        third=None
        if score<1921:
            third=evaluate('P1_ep3_N5')
            evaluate('P1_ep3_N2');evaluate('P1_ep3_N6')
        choice='ep3' if third is not None and third>score else 'ep6'
        save(C/'base.json',dict(choice=choice,ep6_N5=score,ep3_N5=third,rule='run ep3 if ep6 < 1921; select strictly higher N5, ties keep ep6',sha256=read(C/f'{choice}_export.json')['sha256']))
    state('BASE_LOCKED',choice=base())
    if not (C/'p2_gate.json').exists(): single('gate2','TRAIN','gate2')
    assert read(C/'p2_gate.json')['status']=='PASS'
    train('P2')
    if not (C/'P2_export.json').exists(): single('merge_P2','TRAIN','merge06','P2')
    if not (OUT/'latency_benchmark.json').exists(): single('latency','EASY','inference')
    for label in ('P2_N5','P2_N2'): evaluate(label)
    single('probes','TRAIN','probe06')
    single('final','TRAIN','report','final',gpu=None)
    single('verify','TRAIN','report','verify',gpu=None)
    state('COMPLETE')

if __name__=='__main__':
    with (LOG/'controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: sequence()
        except BaseException:
            state('BLOCKED',previous=read(LOG/'state.json') if (LOG/'state.json').exists() else None,trace=traceback.format_exc())
            raise

