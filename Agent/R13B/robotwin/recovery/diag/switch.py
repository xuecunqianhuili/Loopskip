from protocol import *
import signal
sid=read(R/'eval_F.json')['sig']
st=read(R/'eval.json')
require(st['sig']==sid and st['stage']=='WAITING' and not st['services'] and not st['committed'],"not idle")
require(sid.startswith('b5506d74') and not list(root('full',sid).glob("C/*.json")),"only supersede a no-score qualification")
require(not list(root('cold',sid).glob('GPU-*/C/*.json')) and not (root("cold",sid)/'drift.json').exists(),"no qualified outcomes")
pid=st['pid']
p=Path('/proc',str(pid))
require(pid==3535791 and str(HERE/'run.py').encode() in (p/'cmdline').read_bytes() and not (p/'task'/str(pid)/'children').read_text().strip(),"not an idle isolated controller")
os.kill(pid,signal.SIGTERM)
for i in range(42):
    if read(D/'STATUS.json')['stage']=='PAUSED':break
    time.sleep(1)
with locked(R/'controller.lock',False),locked(R/'monitor.lock',False),locked(R/'eval.lock',False):
    require(read(R/'eval.json')['stage']=='PAUSED','waiting for release')
    dest=D/'review'/sid
    dest.mkdir()
    for f in [R/'eval.json',R/'eval_F.json',D/'STATUS.json',D/'monitor.py',D/'reproduce_commands.sh',D/'watch.sh']:
        shutil.copyfile(f,dest/f.name)
    L.seal(dest/'transition.json',dict(when=stamp(),previous=st,scored=False,reason="both devices yielded on headroom; use signed independent placement with separate locks"))
    for f in ['reproduce_commands.sh','watch.sh']:
        p=D/f
        x=p.read_text().replace('recovery/env.sh','recovery/env_pair.sh').replace('$D/eval/run.py','$D/eval_pair/run.py')
        if f=='reproduce_commands.sh':x=x.replace('exec "$PY" -u "$D/eval_pair/', 'exec "$PY" -u "$D/eval_pair/')
        p.write_text(x)
    p=D/'monitor.py'
    x=p.read_text().replace('not in (old_sid,sid)',f'not in (old_sid,sid,"{sid}")')
    x=x.replace("rep=v.get('rep'),episodes=", "rep=v.get('rep'),renderer=(v.get('renderer') or {}).get('id'),episodes=")
    p.write_text(x)
    print('closed',sid,'without scored trials')
