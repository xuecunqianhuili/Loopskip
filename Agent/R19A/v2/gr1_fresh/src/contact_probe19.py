"""Replay only the verified first action block for first-contact provenance."""
from engine19 import *
j=json.loads(sys.argv[1])
dev,gate=hardware(j)
check(j['stage']=='pilot' and j['contact_only'] and j['case']=='P42' and j['cell']==0,'diagnostic scope')
engine=req.Engine(G)
script=PARENT/'robocasa_gr1/stability/contact19.py'
check(sha(script)=='96980c185e84a4e18eb2aa78befd7224f23b4e9c9822fb197f0181ba2b2554f3','diagnostic signature')
lane=Lane(engine,threading.Lock(),j,0,True)
try:
    t=gate['tests'][0]
    obs,text=resident.fetch(G,t)
    cmd,meta=lane.predict(obs,text)
    check(all(meta[k]==v for k,v in t['test']['paths']['P42']['io'].items()),'contact action mismatch')
    with tempfile.TemporaryDirectory(dir=A/'tmp',prefix='contact-') as temp:
        root=Path(temp)
        env=e.sim(G).prepare(root,dev)
        x,y=socket.socketpair()
        task=e.layout(G)[0]['task']
        bash='set -eu; source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"'
        p=subprocess.Popen(['bash','-c',bash,'R19A-contact',str(script),str(root/'src/bridge.py'),str(y.fileno()),
             'gr1',task,'tabletop','1','0','full'],cwd=temp,env=env,pass_fds=[y.fileno()])
        y.close();link=Connection(x.detach())
        try:
            check(link.poll(300),'reset timeout')
            kind,i,commands,current,instruction,info=link.recv()
            check(kind=='plan' and i==0 and not commands and instruction==text and e.raw('gr1',current)==e.raw('gr1',obs),'episode mismatch')
            link.send(cmd)
            check(link.poll(120),'step timeout')
            kind,i,commands,*other=link.recv()
            check(kind=='plan' and i==0 and len(commands)==12,'first segment')
            link.send(None)
            check(link.recv()==('done',),'not terminated')
        finally:
            link.close()
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:p.terminate();p.wait()
        result=read(root/'checks/contact.json')
        check(not p.returncode and result['status']=='PASS' and result['scored'] is False and len(result['substeps'])==300,'unverified contacts')
        e.freeze(F/'contact.json',dict(result=result,device=dev,script=sha(script),time=now(),scored=False))
finally:
    lane.engine.close()
    engine.close()
