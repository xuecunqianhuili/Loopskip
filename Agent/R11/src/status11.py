from common import *
from monitor09 import log,resources
from pathlib import Path
import datetime as dt,time,subprocess
BJT=dt.timezone(dt.timedelta(hours=8))
def get(p):return read(p) if p.exists() else {}
def status(stage,case=None,err=None):
    ts=dt.datetime.now(BJT)
    ev=get(LOG/'eval_live.json')
    if case is None or ev.get('case')!=case:ev={}
    runs={file.parent.name:read(file)['episodes'] for file in sorted((OUT/'results').glob('*/run.json'))}
    count={file.name:len(list(file.glob('wave_*.json'))) for file in (OUT/'recordings').glob('*') if file.is_dir() and file.name!='b1'}
    done=len(runs)*500
    try:res=resources()
    except Exception as e:res=dict(error=repr(e))
    req=get(C/'capacity.json').get('required_free_MiB',9250)
    if 'devices' in res:
        res.update(eligible=[d['i'] for d in res['devices'] if d['i']!=7 and d['free_MiB']>=req],required_free_MiB=req)
    val=get(LOG/'train_live.json') if 'TRAIN' in stage else ev
    eta=None if val.get('waiting_gpus') else val.get('eta_s')
    first_missing={}
    if case and case not in runs:
        for item in read(OUT/'plans/manifest.json')['protocol']['waves']:
            w=item['wave']
            if not (OUT/'recordings'/case/f'wave_{w:03d}.json').exists():
                first_missing.setdefault(str(item['worker']),w)
    obj=dict(excluded_physical=[7],beijing=ts.isoformat(timespec='seconds'),stage=stage,group=case,phase=ev.get('stage'),
        completed_groups=runs,completed_waves=count.get(case,0),committed_per_group=count,
        total_formal_waves=sum(count.values()),total_formal_episodes=sum(count.values())*4,
        valid_steps=val.get('valid_steps',val.get('step',0)),throughput=val.get('episodes_per_hour',val.get('steps_s')),
        units='updates/s' if 'TRAIN' in stage else 'episodes/h',
        eta_bjt=(ts+dt.timedelta(seconds=eta)).isoformat(timespec='seconds') if eta is not None else None,
        anomalies=([err] if err else [])+(['waiting GPU '+str(ev['waiting_gpus'])] if ev.get('waiting_gpus') else []),
        recovery=dict(command='bash reproduce_commands.sh resume',next_formal_wave_by_worker=first_missing,
                      checkpoint=val.get('checkpoint'),evidence='logs/commands.jsonl'),
        current=val,gpu=res,manifest_sha256=digest(OUT/'plans/manifest.json') if (OUT/'plans/manifest.json').exists() else None,
        selection=get(OUT/'plans/selection_42.json'),host_load=os.getloadavg(),training_decision=get(OUT/'plans/decision_42.json'))
    if case=='C3_A42' and (LOG/'released_live.json').exists():
        extra=get(LOG/'released_live.json')
        extra['episodes_per_hour']=extra['episodes']*3600/max(.01,extra['elapsed'])
        extra['deferred_workers']=[0]
        extra['eta_bjt']=None
        extra['recovery']='after A42 verify, primary resumes B42 from checked waves'
        obj['concurrent_formal']=extra
    save(OUT/'STATUS.json',obj)
    log(LOG/'status.jsonl',obj)
if __name__=='__main__':status(*sys.argv[1:])
