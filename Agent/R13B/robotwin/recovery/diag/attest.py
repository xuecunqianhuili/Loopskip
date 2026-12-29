"""Check the recovered incident with the old observations, independent RNG replay and all new F evidence."""
from protocol import *
import metrics as m
sid=read(R/'eval_F.json')['sig']
orig='e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422'
probe='b5506d746ea8cf258b935cee4c81d87b4ecbcf9b78c4309fd92632103540de93'
pre=C/'expert_only'/probe
fixture=read(TRAINING_ROOT/'review/text_diag/hashseed-0.json')['clean']
rows=L.load(plan(sid)/'layout.json')
require(sha(HERE/'native_twin.py')==sha(D/'eval/native_twin.py'),'different scene generator')
unknown=TRAINING_ROOT/'plans/eval'/orig/'full'
old_base=plan(probe)
require(L.digest(L.load(old_base/'manifest.json'))==probe,'old revision')
require(validate(sid,False)['model']==L.load(old_base/'manifest.json')['model'],'changed weights')
primary=L.load(root('cold',sid)/'primary.json')
main=gate(sid,primary)
evidence=C/'incident'/sid
receipt=[]
prev=None
allcold=True
for i in range(5):
    name=L.logid(0,i)+'.json'
    x=L.load(pre/name)
    prev0=L.load(unknown/name)
    validate_scene(rows[i],x,prev)
    prev=x
    fields=[k for k in prev0 if k!='instruction']
    require(all(x[k]==prev0[k] for k in fields),'legacy observations')
    draw=x['replay']['draw']
    f=fixture[i]
    require((x['instruction'],draw['before'],draw['after'],draw['np_before'],draw['np_after'],draw['pool'])==
            (f['text'],f['python_before'],f['python_after'],f['numpy_before'],f['numpy_after'],f['unseen_sha256']),'text stream')
    receipt.append(dict(trial=i,scene_seed=x["scene_seed"],initial_id=x['initial_id'],complete_obs=x['initial_obs'],
                        instruction=x['instruction'],old_instruction_differs=x['instruction']!=prev0['instruction'],
                        scene=L.digest(x),same_signed_observation_fields=fields))
    for loc in (old_base/'selftest',plan(sid)/'selftest',plan(sid)/'full'):
        if (loc/name).exists():require(x==L.load(loc/name),'real replay mismatch '+str(loc/name))
    a,b=[L.rowfile(main,'C',0,i,r) for r in (1,2)]
    if not (a.exists() and b.exists()):allcold=False;continue
    t=L.trialkey(rows[i],x)
    ab=[]
    for j,y in enumerate([a,b],1):
        z=L.load(y);m.check_accel(z);m.check_record(z,t,sid,'cold',j)
        require(z['hardware']==primary and z['scene_sha256']==L.digest(x),'hardware or scene mismatch')
        ab.append(z)
    m.compare_cold(*ab,str(i))
L.seal(evidence/'expert_recovery.json',dict(scored=False,simulator_probe=probe,legacy=orig,revision=sid,raw=receipt,
      source_sha256=sha(HERE/'native_twin.py'),evidence=sha(D/'logs/trace-1798289781765544837.log'),
      simulator_log=sha(D/'logs/expert-1798290836171602446.log')))
if allcold:
    l,r=[L.load(interrupt_file(main,0,b)) for b in [False,True]]
    require(l['pid']==r['previous']!=r['pid'] and r['sha']==l['sha']==[sha(f) for f in prefix_files(main,0)],'recovery')
    qa=[[L.load(L.rowfile(main,'C',0,j,r))['producer_pid'] for j in range(5)]for r in [1,2]]
    require(len(set(qa[0]))==1 and not set(qa[0]).intersection(qa[1]) and qa[1][3]!=qa[1][4],'process check')
    L.seal(evidence/'prefix_recovery.json',dict(revision=sid,pids=qa,records=[[sha(L.rowfile(main,'C',0,j,x)) for j in range(5)] for x in [1,2]],
      interrupted=l,resumed=r,scored=False,expert=sha(evidence/'expert_recovery.json')))
target=root('full',sid)/'C/000-004.json'
if target.exists():
    cards=m.verified_cards(sid)
    noise=cards[primary['uuid']]['cases'][0]['noise']
    full=[]
    for i in range(5):
        name=L.logid(0,i)+'.json'
        f=root('full',sid)/'C'/name
        scene=L.load(pre/name)
        x=L.load(f)
        m.check_accel(x)
        m.check_record(x,L.trialkey(rows[i],scene),sid,'full',None,noise)
        m.authorize(sid,x['hardware'],primary)
        require(x['scene_sha256']==L.digest(scene),'formal receipt')
        full.append(dict(key=name,digest=sha(f),steps=x['steps'],requests=x['queries'],device=x['hardware']))
    L.seal(evidence/'formal_recovery.json',dict(revision=sid,records=full,prefix=sha(evidence/'prefix_recovery.json')))
print('expert',len(receipt),'control_vs_resumed',allcold,'formal',target.exists())
