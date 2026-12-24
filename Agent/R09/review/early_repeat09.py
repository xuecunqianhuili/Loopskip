"""Start preselected B0_42 self-check waves on the 8-device plan during training admission."""
from eval09 import *
if __name__=='__main__':
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
    signal.signal(signal.SIGTERM,controlled_exit)
    with (OUT/'runtime/eval.lock').open('a+') as lk:
        claim(lk)
        recover_orphans()
        case='B0_42'
        pl=verified()
        meta=spec(case,pl)
        atomic(RESULTS/case/'spec.json',meta)
        for stage in ('repeatA','repeatB'):
            if read(LOG/'stage.json').get('stage')!='WAITING_TRAIN_TOPOLOGY':break
            state=resources()
            wave_ids=[i for i in pl['protocol']['repeat'] if pl['protocol']['waves'][i]['gpu'] in state['eligible']
                     and state['devices'][pl['protocol']['waves'][i]['gpu']]['free_MiB']>=27*1024]
            print(now(),stage,wave_ids)
            if wave_ids:launch(case,stage,wave_ids,pl,lk.fileno())
