"""Read-only follow-up check for the R15 live session, with a signed handoff record."""
import os,json,subprocess as sp,sys,time,datetime as dt
from pathlib import Path
from common import read,digest,canonical
from labels_index import atomic
from accept15 import accept
from evalproto import P
D=Path.cwd()
def check():
    expected=set('precheck index pipeline night label smoke train fleet verify'.split())
    files={f.stem:digest(f) for f in Path('plans').glob('*.release')}
    assert expected==set(files),expected-set(files)
    code={}
    for unit in expected:
        for k,h in read('plans/'+unit+'.release').items():
            assert digest(k)==h,k
            if k.endswith('.py'):compile(Path(k).read_text(),k,'exec')
            elif k.endswith('.sh'):sp.run(['bash','-n',k],check=True)
            code[k]=h
    assert not {str(p) for p in Path('src').glob('*.py')}-code.keys()
    accept(True,True)
    assert read('run/smoke/checks/chain.json')['release']==files['smoke']
    assert read('run/smoke/checks/timing_exit.json')['rc']==0
    a=read('checks/assets.json')
    assert a['status']==read('checks/label_gate.json')['status']=='PASS'
    start=read('STATUS.json')['started']
    spec=dict(task='R15',root=str(D),model=a['model'],stats_sha256=a['stats_sha256'],harness=a['harness'],
        protocol_sha256=canonical(P),device_map=P['topology'],label_signature=read('checks/label_gate.json')['signature'],
        seed=42,steps=2,step_size=.5,K=4,H=8,E=8,allowable_paths=21,logical_calls=42,batch=4,
        train_episodes=1542,train_windows=30598,dev_episodes=170,dev_windows=3372,
        morning='2026-12-25T10:00:00+08:00',steps_order='PREFLIGHT LABEL TRAIN SELECT DEPLOY_CHECK EVAL VERIFY DONE'.split(),
        releases=files,files=code,valid_launch=start,smoke_check=digest('run/smoke/checks/acceptance.json'))
    dst=Path('plans/run.json')
    if dst.exists():
        prev=read(dst);spec['valid_launch']=prev['spec']['valid_launch']
        assert prev==dict(spec=spec,signature=canonical(spec))
    else:atomic(dst,(json.dumps(dict(spec=spec,signature=canonical(spec)),indent=2)+'\n').encode())
    print('all stages published',canonical(spec))
def inspect():
    s=read('STATUS.json')
    pid=s['pid']
    lines=sp.check_output(['tmux','-S',str(D/'run/tmux.sock'),'list-panes','-t','r15:night','-F','#{pid} #{pane_pid} #{pane_dead} #{pane_current_command}'],text=True).strip()
    server,pane,dead,command=lines.split()
    assert int(pane)==pid and dead=='0'
    proc=lambda n:Path('/proc',str(n))
    def ppid(n):return int((proc(n)/'status').read_text().split('PPid:')[1].split()[0])
    assert ppid(pid)==int(server) and ppid(server)==1
    assert (proc(pid)/'cwd').resolve()==D and (proc(pid)/'fd/9').resolve()==D/'run/coordinator.lock'
    records=[]
    for k,v in s['active'].items():
        g=int(k);child=v['pid'];f=proc(child)
        assert ppid(child)==pid and os.getpgid(child)==child
        assert (f/'cwd').resolve()==D and (f/'fd/0').resolve()==Path('/dev/null')
        assert all(x.resolve()!=D/'run/coordinator.lock' for x in (f/'fd').iterdir())
        env=dict(v.split('=',1) for v in (f/'environ').read_text().strip('\0').split('\0') if '=' in v)
        assert not [name for name in env if 'CODEX' in name or name.startswith('SSH_') or name.upper() in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY']]
        assert env['CUDA_VISIBLE_DEVICES']==P['topology'][g]['uuid']==v['uuid']
        assert env['TMPDIR'].startswith(str(D)+'/') and env['MASTER_PORT']=='46815'
        if s['stage']=='LABEL' and v['job'].startswith('label_gpu'):
            assert 'site-packages/nvidia/cudnn/lib/libcudnn.so.9' in (f/'maps').read_text()
            receipts=[json.loads(x[10:]) for x in Path(v['log']).read_text().splitlines() if x.startswith('committed ')]
            assert len(receipts)>=2
            for r in receipts[-2:]:
                item=Path('labels')/r['split']/('%05d.npz'%r['shard'])
                assert digest(item)==r['sha256']==item.with_suffix('.sha256').read_text().split()[0]
            records.append(dict(gpu=g,pid=child,uuid=v['uuid'],pgid=child,last_two=receipts[-2:]))
    pulses=[x for x in map(json.loads,Path('logs/heartbeat.jsonl').read_text().splitlines()) if x['pid']==pid][-2:]
    assert len(pulses)==2 and pulses[1]['heartbeat']>pulses[0]['heartbeat']
    packet=dict(time=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds'),
       socket=str(D/'run/tmux.sock'),server=int(server),pane=pid,dead=int(dead),command=command,workers=records,
       heartbeat=[{k:x.get(k) for k in ('heartbeat','stage','progress_at','train','dev','shards','step','waves','eta','label_eta')} for x in pulses],
       release=digest('plans/run.json'))
    atomic('checks/handoff.json',(json.dumps(packet,indent=2)+'\n').encode())
    print('live',lines,len(records),packet['heartbeat'])
if __name__=='__main__':
    check()
    if '--live' in sys.argv:inspect()
