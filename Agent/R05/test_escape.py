from precheck import *
from variants.escape import install
from types import SimpleNamespace as Ctx
feed=examples(IDS)
p=student(json.load(open(R/'plans/C.json')))
srv=WAMServer(p,False,4,15)
ob=[dict(physical_step=0,task_description=feed[i]['inputs'][2],states=feed[i]['inputs'][1],contact_delta=feed[i]['inputs'][3],
         images=dict(zip(('agentview','wrist'),feed[i]['pix']))) for i in IDS]
ctx=[Ctx(session_id=i) for i in IDS]
srv.sessions={i:i for i in IDS}
srv.traces={i:[] for i in IDS}
def infer(order):
    return [x['actions'] for x in srv.predict_batch([ob[j] for j in order],[ctx[j] for j in order])]
ref=infer(range(4))
srv.traces={i:[] for i in IDS}
real=batched.denoise
seen={}
def spy(p,s,c,z,mode):
    seen[mode]=z.detach().cpu()
    return real(p,s,c,z,mode)
batched.denoise=spy
install(p,srv,{'E':10})
assert np.array_equal(ref,infer(range(4)))
for j,i in enumerate(IDS):
    step=srv.traces[i][0]
    assert not step['escape']
    for t in range(10,60,10):
        xyz=list(step['eef_xyz'])
        if j%2 and t==30:xyz[0]+=.05
        srv.traces[i].append(dict(step,physical_step=t,eef_xyz=xyz))
    ob[j]['physical_step']=60
p.video_gate.forward=lambda x: x.new_tensor([1.,0.,0.,1.])
order=[3,0,1,2]
infer(order)
noise=torch.randn((32,7),generator=torch.Generator(device='cpu').manual_seed(42))
assert len(seen)==2
for mode,z in seen.items():
    ids=[j for j in order if srv.traces[IDS[j]][-1]['video_mode']==mode]
    assert len(ids)==2
    for a,j in zip(z,ids,strict=True):
        assert srv.traces[IDS[j]][-1]['escape']==(j%2==0)
        assert torch.equal(a,noise if j%2 else -noise)
srv.traces={i:[] for i in IDS}
for o in ob:o['physical_step']=0
infer(order)
assert all(not tr[0]['escape'] for tr in srv.traces.values())
print('untriggered actions identical, both visual groups with mixed signs match exact fixed or inverted z, session reorder/reset OK')
