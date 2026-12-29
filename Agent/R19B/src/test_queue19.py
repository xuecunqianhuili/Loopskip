"""Controller dry runs on fully mocked resources and a local read-only copy of the initial queue."""
from base19 import *
import cycle19 as c
import resource19
import types,tempfile
from unittest.mock import patch
def verify():
    with tempfile.TemporaryDirectory(dir=B/'tmp') as path:
        root=Path(path)
        c.B=root;c.CONTROL=root/'control'
        (root/'control').mkdir();(root/'logs').mkdir();(root/'eval').mkdir();(root/'eval/READY').touch()
        write(c.CONTROL/'inventory.json',{'twin':{'controller':123,'phase':'GATES'}})
        for d in DOMAINS:
            (root/d/'run').mkdir(parents=True);(root/d/'review').mkdir()
            (root/d/'review/progress.json').touch()
            (root/d/'run/repaired.json').touch()
            for name in ('plans','checks'):(root/d/name).symlink_to(B/d/name,target_is_directory=True)
            write(root/d/'run/decode.json',dict(latest=SWITCH+47))
        cards=[dict(id=i,uuid=f'GPU-mock-{i}',free_mib=81000,idle=False,r13=None) for i in range(8)]
        c.live=lambda:cards
        c.held=lambda:{}
        c.owner=lambda p,h:1 if p.name=='decode.lock' else None
        c.running=lambda:[]
        c.publish=lambda *a:None
        c.log=lambda *a:None
        c.release=lambda *a:(_ for _ in ()).throw(AssertionError(a))
        resource19.peer_need=lambda:2
        c.inspect=lambda d,m:dict(state='NEED_WEIGHT' if m=='F3' else ('FOLLOW' if d=='robotwin' else 'READY'),allowed_gpus=[0,1,3,4,5,6,7],
                phase='GATES',committed=0,expected=10000,history={'committed':0},controller_pids=[123])
        submissions=[]
        def fake(cmd,**kwargs):
            d,k=cmd[4:6];ids=[a['id'] for a in json.loads(cmd[6])]
            assert all(a['uuid'].startswith('GPU-mock-') for a in json.loads(cmd[6]))
            assert not (d=='robotwin' and k=='F10850')
            assert not set(ids).intersection([i for _,_,dev in submissions for i in dev])
            assert (d,k) not in [(b,m) for b,m,_ in submissions]
            submissions.append((d,k,ids))
            return types.SimpleNamespace(pid=0)
        with patch.object(c.subprocess,'Popen',fake),patch.object(c.time,'sleep',lambda t:None):
            for card in cards:card.update(idle=False,r13=None)
            c.tick();assert not submissions
            cards[0].update(idle=True)
            c.tick();assert submissions==[('robocasa_gr1','train',[0])]
            submissions.clear()
            for card in cards:card.update(idle=card['id'] in [2,3,4],r13=23 if card['id'] not in [2,3,4] else None)
            c.tick();assert submissions==[('robotwin','text',[3]),('robocasa_gr1','train',[2])]
            submissions.clear()
            for card in cards:card.update(idle=True,r13=None)
            c.tick();assert {k for _,k,_ in submissions}=={'text','train','F10850'} and max(i for _,_,dev in submissions for i in dev)<=5
            submissions.clear()
            write(root/'robotwin/run/text.json',dict(written=3335))
            c.tick();assert sum(k=='train' for _,k,_ in submissions)==2
            assert any(k=='F10850' for _,k,_ in submissions)
        print('PASS, no real jobs, zero / one / five occupied / all eight, both domains parallel')
if __name__=='__main__':verify()
