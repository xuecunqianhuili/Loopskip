"""A signed, score-free attestation of GR1 003-001 on the formal trajectory."""
import protocol as p, metrics as m
from protocol import L, read, require, sha
name='003-001'
sig=read(p.R/'eval_E.json')['sig']
require(sig=='0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085','revision')
base=p.plan(sig)
checks=p.root('cold',sig)
primary=L.load(checks/'primary.json')
folder=p.root('full',sig)/'C'
def verify():
    require((folder/(name+'.json')).is_file(),'awaiting committed 003-001')
    manifest=p.validate(sig,False)
    require(manifest['model']['candidate']=='E','wrong candidate')
    formal=base/'full'/(name+'.json')
    reset=L.load(base/'selftest'/(name+'.json'))
    require(L.load(formal)==reset,'reset replay differs')
    proof=m.verify_card(sig,primary,primary)
    noise=proof['cases'][0]['noise']
    plans={L.logid(a['cell'],a['trial']):a for a in L.load(base/'layout.json')}
    receipts=[]
    for n in ('003-000','003-001'):
        row=folder/(n+'.json')
        r=L.load(row)
        scene=L.load(base/'full'/(n+'.json'))
        p.check_reset(n,scene)
        m.check_record(r,L.trialkey(plans[n],scene),sig,'full',None,noise)
        m.check_accel(r)
        dev=r['hardware']
        m.authorize(sig,dev,primary)
        if dev!=primary:m.verify_card(sig,dev,primary)
        receipts.append(dict(id=n,file_sha=sha(row),pid=r['producer_pid'],device=dev,control_steps=r['steps'],acceleration=r['acceleration']))
    status=dict(revision=sig,checkpoint=manifest['model']['checkpoint_sha256'],primary=primary,
                gate=sha(p.gate(sig,primary)/'gate.json'),speed=proof['speed'],test_and_full_match=True,
                scene=L.digest(reset),initial_id=reset['initial_id'],rgb=reset['frame_evidence']['latest_rgb']['sha256'],
                raw=reset['frame_evidence']['ego_upright']['sha256'],receipts=receipts)
    L.seal(p.C/'incident_recovery.json',status)
    print(status)
if __name__=='__main__':verify()
