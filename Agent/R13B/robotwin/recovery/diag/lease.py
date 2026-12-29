from protocol import *
import signal
st=read(R/'eval.json')
pre=st['sig']; pid=st['pid']
assert pre.startswith('fed283fb') and st['stage']=='WAITING' and not st['services'] and pid==2709077
assert not (root('cold',pre)/'primary.json').exists() and not (LOG/pre).exists()
assert str(HERE/'run.py').encode() in Path('/proc',str(pid),'cmdline').read_bytes()
os.kill(pid,signal.SIGTERM)
for i in range(42):
    if read(D/'STATUS.json')['stage']=='PAUSED':break
    time.sleep(1)
with locked(R/'controller.lock',False),locked(R/'monitor.lock',False),locked(R/'eval.lock',False):
    assert read(R/'eval.json')['stage']=='PAUSED'
    dest=D/'review'/pre
    dest.mkdir(parents=True)
    for f in [R/'eval.json',R/'eval_F.json',D/'STATUS.json',D/'monitor.py',D/'reproduce_commands.sh',D/'watch.sh']:
        shutil.copyfile(f,dest/f.name)
    pair=D/'eval_lease'
    shutil.copytree(HERE,pair)
    def change(path,a,b):
        s=path.read_text()
        assert a in s,a
        path.write_text(s.replace(a,b))
    shutil.copyfile(D/'env_stream.sh',D/'env_lease.sh')
    change(D/'env_lease.sh','/eval_stream:', '/eval_lease:')
    change(pair/'protocol.py','"env_stream.sh"','"env_lease.sh"')
    change(pair/'sim_entry.py','parent/"eval_stream"','parent/"eval_lease"')
    p=pair/'run.py'
    change(p,'    cards = {}\n    if primary and', '''    unpaired=devices.copy()
    cards = {}
    if primary and''')
    change(p,'            if not primary and not config.exists() and not waiting:\n                available=', '''            if not primary and not config.exists() and not waiting:
                devices=unpaired.copy()
                available=''')
    change(p,'<payload("full",peaks)+GUARD:', '<payload("cold",peaks)+GUARD:')
    change(p,'''                        L.seal(config,pair)
                        print("selected policy/renderer",stamp(),b["id"],a["id"],flush=True)''','''                        # The snapshot does not reserve hardware. Bind only after
                        # flock, a second memory check and successful process startup.''')
    change(p,'                        L.seal(primary_file, d)','''                        if "renderer" in d:L.seal(config,d)
                        L.seal(primary_file,d)''')
    change(p,'            for _ in range(3 if active else 6):','            for _ in range(3 if active else 4):')
    change(D/'monitor.py','not in (old_sid,sid,','not in (old_sid,sid,"'+pre+'",')
    change(D/'reproduce_commands.sh','/eval_stream/run.py','/eval_lease/run.py')
    for f in ['reproduce_commands.sh','watch.sh']:
        change(D/f,'env_stream.sh','env_lease.sh')
    L.seal(dest/'reason.json',dict(sig=pre,why='placement reservation raced GPU availability before first lease. Require locked admission before sealing a pair.',scored=0))
