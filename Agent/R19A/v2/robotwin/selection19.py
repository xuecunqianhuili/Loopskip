"""Check native signed engineering evidence without opening any policy score."""
from runtime19 import p
import pose19
from pathlib import Path

TRUSTED = 'ddb55eddd9f4eb81aaa13b75e4c686be7b0854d0728832096b28da9d3701b5df'
PROBE = 'b5506d746ea8cf258b935cee4c81d87b4ecbcf9b78c4309fd92632103540de93'
NATIVE = p.B/'eval_lease/native_twin.py'
STATUS = p.HERE/'progress.json'


def envelope(data):
    return dict(data=data,sha256=p.digest(data))


def trusted(rows):
    receipt=p.B/'checks/incident'/p.SID/'expert_recovery.json'
    p.check(p.sha(receipt)==TRUSTED,'changed R13 expert evidence')
    a=p.signed(receipt)
    log=p.B/'logs/expert-1798290836171602446.log'
    p.check(a['scored'] is False and a['revision']==p.SID and a['simulator_probe']==PROBE
            and a['source_sha256']==p.sha(NATIVE)==p.sha(p.B/'eval/native_twin.py')
            and a['simulator_log']==p.sha(log),'expert-only evidence chain changed')
    prev=None
    for i in range(2):
        name=p.key(0,i)
        original=p.B/'checks/expert_only'/PROBE/(name+'.json')
        scene=p.signed(original)
        p.validate_scene(rows[i],scene,prev)
        p.check(scene==p.signed(p.SOURCE/'selftest'/(name+'.json'))
                and p.digest(scene)==a['raw'][i]['scene'],'failed independent expert agreement')
        e=dict(origin='R13_expert_only',key=name,scored=False,scene=scene,native=p.reference(NATIVE),
               source=p.reference(original),attestation=p.reference(receipt),log=p.reference(log))
        p.put(p.OUT/'screen'/(name+'.json'),envelope(e))
        prev=scene


def scan():
    _,rows=p.layout()
    trusted(rows)
    screen=p.OUT/'screen'
    files={q.stem for q in screen.glob('*.json')}
    p.check(files<={p.key(c,i) for c in range(100) for i in range(2)},'outside Dev200')
    scenes={}
    counts=[0]*100
    origin=p.reference(NATIVE)
    for row in rows:
        c,i=row['cell'],row['trial']
        name=p.key(c,i)
        if name not in files:
            continue
        p.check(counts[c]==i,'missing earlier ordinal')
        record=p.signed(screen/(name+'.json'))
        scene=record['scene']
        p.check(record['key']==name and record['native']==origin and record['scored'] is False,
                'unexpected expert evidence '+name)
        prev=scenes[p.key(c,0)] if i else None
        p.validate_scene(row,scene,prev)
        if prev:
            pose19.distinct(p,p.key(c,0),name,prev,scene)
        if c>0:
            modern=(c,i)>(32,0)
            if modern:pose19.read(p,name,scene)
            p.check(record['origin']=='native_expert' and record['screen']==p.reference(p.HERE/('screen_pose19.py' if modern else 'screen19.py'))
                    and record['gpu'] in {d['uuid'] for d in p.raw(p.A/'checks/devices.json')},
                    'invalid v2 worker provenance')
            attempts=[]
            for seed in range(p.FIRST,scene['scene_seed']+1):
                q=p.signed(p.OUT/'attempts'/f'{c:03d}'/f'{seed}.json')
                trial=0 if seed<=(prev or scene)['scene_seed'] else 1
                ref=prev if prev and trial==0 else scene
                yes=seed==ref['scene_seed']
                p.check(q==dict(task=row['task'],mode=row['condition'],cell=c,trial=trial,seed=seed,
                               accepted=yes,draw=ref['replay']['draw'] if yes else None,
                               instruction=ref['instruction'] if yes else None),'candidate audit mismatch')
                attempts.append(p.digest(q))
            p.check(attempts==record['attempts'],'expert attempts changed')
        scenes[name]=scene
        counts[c]+=1
    return rows,scenes,counts


def progress(counts,**extra):
    doc=dict(split=p.SPLIT,status='SCREENING',verified_scenes=sum(counts),counts=counts,
             clean=sum(counts[::2]),randomized=sum(counts[1::2]),expected=200,
             reused_expert=2,new_expert=sum(counts)-2,
             next_cell=next((c for c,n in enumerate(counts) if n<2),None))
    doc.update(extra)
    p.put(STATUS,doc,replace=True)
    return doc
