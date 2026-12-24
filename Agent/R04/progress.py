"""Supervisor callbacks. Called only on the training deadlines."""
import os, time, json, math, re
from pathlib import Path
R=Path(__file__).resolve().parent
T=R/'training'
A=R/'router'
def records(p):
    if p.exists():
        for line in p.open():
            if line.endswith('\n'):
                yield json.loads(line)
def current(p):
    if not p.exists():return {}
    with p.open('rb') as f:
        f.seek(max(p.stat().st_size-65536,0))
        lines=f.read().splitlines(keepends=True)
        for ln in lines[::-1]:
            if ln.endswith(b'\n'):
                try:return json.loads(ln)
                except ValueError:pass
    return {}
def initial(name):
    if name=='train':
        return current(T/'checkpoint_events.jsonl').get('update',4340)
    return len(list((A/'shards').glob('*.pt')))
def state(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[-1].split()[0]
    except OSError:return 'exited'
def base(run,proc,t0):
    dt=time.monotonic()-t0
    p=R/f'logs/{run}_controller.log'
    errs=sum(bool(re.search(r'Traceback \(most recent|OutOfMemoryError|CUDA error:|non.?finite|ChildFailedError|RuntimeError:',s,re.I)) for s in p.open(errors='replace'))
    return dict(utc=time.strftime('%FT%TZ',time.gmtime()),elapsed_s=round(dt,1),controller=proc.pid,process=state(proc.pid),error_lines=errs)
def training(name,run,proc,t0,baseline):
    row=base(run,proc,t0)
    p=T/'checkpoints'
    last=current(p/'metrics.jsonl')
    update=last.get('update',baseline)
    dt=row['elapsed_s']
    speed=(update-baseline)/dt
    keys=('local','end','grip','anchor','grad_norm')
    bad=0
    for rec in records(p/'metrics.jsonl'):
        if rec['update']>baseline and any(not math.isfinite(rec[k]) for k in keys): bad+=1
    ckpt=current(T/'checkpoint_events.jsonl')
    row.update(update=update,of=21700,epoch=last.get('epoch'),metrics={k:last[k] for k in keys if k in last},
        bad_loss_or_grad=bad,updates_h=round(speed*3600,2),eta_s=round((21700-update)/speed) if speed>0 else None,
        latest_mtime=(p/'latest.pt').stat().st_mtime if (p/'latest.pt').exists() else None,checkpoint=ckpt.get('update'),
        peak_mib=last.get('peak_mib'),ema_saved=sorted(x.stem for x in p.glob('epoch_*.pt')))
    return row
def router(name,run,proc,t0,baseline):
    row=base(run,proc,t0)
    status=json.loads((A/'status.json').read_text()) if (A/'status.json').exists() else {}
    count=len(list((A/'shards').glob('*.pt')))
    epochs=list(records(A/'joint_train.jsonl'))
    last=epochs[-1] if epochs else {}
    speed=(count-baseline)/row['elapsed_s']
    bad=sum(not math.isfinite(v) for rec in epochs for part in ('train','valid') for v in rec[part].values() if isinstance(v,float))
    row.update(shards=count,total_shards=53,epochs=len(epochs),of=15,stage=status.get('stage'),metrics=last,
        bad_loss=bad,gradient_check=current(A/'gradients.jsonl'),shards_h=round(speed*3600,2),
        eta_s=round((53-count)/speed) if count<53 and speed>0 else None)
    return row
