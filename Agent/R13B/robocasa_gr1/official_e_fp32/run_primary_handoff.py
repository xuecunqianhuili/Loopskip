"""Change the initial qualification GPU only before a cold pair starts and before any scoring."""
import run as c,os,signal,shutil,time
from protocol import *
s=read(R/'eval_E.json')['sig']
doc=validate(s,False)
require(doc['model']['candidate']=='E','official only')
base=root('cold',s); primary=base/'primary.json'
prior=L.load(primary)
old=gate(s,prior)
next_device=c.render_map()[5];dest=gate(s,next_device)
snap=read(R/'baseline.json')
rows={g['id']:g for g in cuda_query()}
require(prior['id']==3 and rows[3]['free_mib']<c.GUARD+c.payload('cold',{}) and rows[5]['free_mib']>15000,'changed pressure')
def check():
    require(not list(base.glob('GPU-*/gate.json')) and not list(base.glob('GPU-*/differences/*.json')) and not (base/'drift.json').exists(),'existing decision')
    require(c.progress(s)==(set(),0) and not list(old.glob('C/*.json')) and not list(old.glob('interrupted.json')),'already started')
    require(not read(R/'preflight.json')['workers'],'active preflight')
    require(L.load(dest/'step0/0.json')['proof']==L.load(old/'step0/0.json')['proof'],'step0 differs')
    require(not list(dest.glob('interrupted.json')),'prior interruption')
    require(len(list(dest.glob('C/*.json')))==1,'missing secondary')
    for q in dest.rglob('*.json'): L.load(q)
check()
require(snap['pid']==2636612 and snap['sig']==s and snap['stage']=='WAITING' and not snap['services'],'only idle private controller')
pid=snap['pid']
require(str(D/'eval/run.py').encode() in Path('/proc',str(pid),'cmdline').read_bytes(),'foreign controller')
require(not Path('/proc',str(pid),'task',str(pid),'children').read_text().strip(),'live process')
os.kill(pid,signal.SIGTERM)
for i in range(40):
    if read(R/'baseline.json')['stage']=='PAUSED' and read(R/'preflight.json')['stage']=='HANDOFF' and read(D/'STATUS.json')['stage']=='PAUSED': break
    time.sleep(1)
with locked(R/'controller.lock',False),locked(R/'eval.lock',False),locked(R/'preflight.lock',False):
    require(read(R/'baseline.json')['stage']=='PAUSED','no pause')
    check()
    arch=C/'pre_qualification'/s/('gpu3-to-gpu5-'+str(time.time_ns()))
    arch.mkdir(parents=True)
    for f in [R/'baseline.json',R/'preflight.json',D/'STATUS.json']:shutil.copyfile(f,arch/f.name)
    L.seal(arch/'reason.json',dict(when=stamp(),why='insufficient headroom after two interrupted starts, no cold commit or score on primary',old=prior,proposed=next_device,old_snapshot=snap,pressure=rows[3],available=rows[5],keep='all untimed secondary evidence on new primary archived, recompute both timed tasks and both pairs, keep initial scene bank',sig=s))
    os.rename(dest,arch/dest.name)
    os.rename(primary,arch/primary.name)
    L.seal(primary,next_device)
    print('archived',arch,flush=True)
