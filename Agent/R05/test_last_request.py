from precheck import *
from variants.last_request import install
from types import SimpleNamespace as Ctx
feed=examples(IDS)
p=student(json.load(open(R/'plans/C.json')))
s=WAMServer(p,False,4,15)
ob=[dict(physical_step=0,task_description=feed[i]['inputs'][2],states=feed[i]['inputs'][1],contact_delta=feed[i]['inputs'][3],
         images=dict(zip(('agentview','wrist'),feed[i]['pix']))) for i in IDS]
ctx=[Ctx(session_id=i) for i in IDS]
s.sessions={i:i for i in IDS}
s.traces={i:[] for i in IDS}
def infer(order):
    return [x['actions'] for x in s.predict_batch([ob[j] for j in order],[ctx[j] for j in order])]
ref=infer(range(4))
s.traces={i:[] for i in IDS}
install(p,s,{'N':5,'E':10})
assert np.array_equal(ref,infer(range(4)))
def check(order):
    for a,b in zip(order,[1.,0.,1.,0.]):
        tr=s.traces[IDS[a]]
        ob[a]['physical_step']=10*len(tr)
    p.video_gate.forward=lambda x:x.new_tensor([1.,0.,1.,0.])
    infer(order)
    for i in IDS:
        tr=s.traces[i]
        x=tr[-1]
        if len(tr)==1:assert x['action_gears']==x['proposed']
        else:
            assert x['hint']==tr[-2]['joint_last']
            assert x['action_gears']==[min(3 if x['video_depth']==12 else 6,max(x['proposed'][0],x['hint']))]*5
    print([(t[-1]['hint'],t[-1]['action_gears'],t[-1]['proposed']) for t in s.traces.values()])
for j,i in enumerate(IDS):s.traces[i][0]['joint_last']=[6,0,4,5][j]
check([3,0,1,2])
s.traces[IDS[3]]=[]
check([2,1,0,3])
check([0,3,2,1])
print('first inference exact; both vision modes, 6 to 3 clamp, mixed cold and warm sessions, reset and order OK')
