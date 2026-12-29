"""In-memory unit checks for horizon accounting, prefix success and one-time interventions."""
from pathlib import Path
import numpy as np
import tempfile
import sim20 as s

def test():
    with tempfile.TemporaryDirectory(prefix='simunit-',dir=s.ROOT/'tmp') as d:
        old=s.C;s.C=Path(d)
        try:run()
        finally:s.C=old

def run():
    key=s.sig(['engineering','not-real'])
    row=dict(cell=0,split='engineering',ordinal=0,index=0,initial_id='x',rng_sha256='r',seed=10,
             task='unit',anchors=s.anchors(key),root_key=key)
    obs={'state.left_arm':np.zeros((1,1,7)),'annotation.human.coarse_action':['unit']}
    slices=dict(right=[0,7],left=[7,14],torso=[14,17],right_gripper=[17,23],left_gripper=[23,29])
    dims=dict(left_arm=7,right_arm=7,left_hand=6,right_hand=6,waist=3)
    def predict(route,obs,text):
        requested.append(route);u=4 if route==-2 else route
        cmd={'action.'+k:np.full((1,12,width),u,dtype=np.float32) for k,width in dims.items()}
        action={k:dict(sha256=s.sha(v.tobytes())) for k,v in cmd.items()}
        meta=dict(t5_calls=1,seconds=.01,noise='a'*64,image='x',state='y',chunk='z',action=action,
                  route=u,depths=[15,27] if u else [12,30])
        if route==-2:meta.update(u=u,h=[0.]*64,scores=[1.]*20,gate=-1.,score=1.,gap=0.,x=[0.]*7197)
        return cmd,meta
    proof=dict(bridge=s.digest(s.SRC/'simbridge20.py'),protocol=s.digest(s.P/'protocol.json'))
    for stage,j in [('mother',-1),('null',0),('null',1),('null',2),('u',2)]:
        ep=s.Episode(row,stage,j,proof,{'id':0})
        requested=[];controls=[];recent=[]
        for i in range(60):
            witness=dict(prefix_success=i>0,clock=[i*12],remaining=720-i*12,recent=s.sig(recent))
            if stage=='mother':witness['backup']={}
            info=dict(scene_seed=10000,initial_id='x',ordinal=0,rng_sha256='r',control_slices=slices,witness=witness)
            ep.plan(obs,'unit',info,predict)
            ep.consumed([(0,x.copy()) for x in ep.expected])
            recent=[dict(command=v,reward_hex=float(i==0 and q==1).hex()) for q,v in enumerate(ep.sent[-12:])]
            controls.extend(recent)
        trace=dict(mode='fast',cell=0,trial=0,steps=720,success=True,termination='horizon',controls=controls,
                plans=['z']*60,counts=dict(real=60,deferred=660),poses={'0':dict(initial_id='x')})
        ep.commit(trace,(True,720,'horizon'),.2,1.)
        assert len(requested)==60-(row['anchors'][j] if j>=0 else 0)
        assert requested[0]==(-2 if stage=='u' else 0) and not any(requested[1:])
    archive={}
    mom=s.audit_trial(row,'mother',-1,archive)
    for j in range(3):s.audit_trial(row,'null',j,archive,mom)
    branch=s.load(s.out(row,'u',2))
    assert branch['prefix_success'] and branch['success'] and branch['verified_controls']==row['anchors'][2]*12
    print('PASS unit-only replay, cumulative success, suffix budget and forced proposal')
if __name__=='__main__':test()
