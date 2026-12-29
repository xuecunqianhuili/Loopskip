"""One atomic manifest and one immutable READY marker for R19A v2."""
from pathlib import Path
import json
import os
import tempfile
import pose19
from selection19 import p, envelope, progress, STATUS, scan

READY=p.OUT/'READY.json'
MANIFEST=p.OUT/'manifest.jsonl'
PROTOCOL=p.OUT/'definition.json'
LABELS=p.OUT/'layout.json'
COMMAND=(f'{p.PY} -Bu {p.HERE}/expert.py --gpu "$R13_GPU" --cells 1')
GENERATOR=('native19.py','runtime19.py','screen19.py','screen_pose19.py','pose19.py','selection19.py','expert.py','freeze19.py','simulator.py','device_scope.py','binding/approved.json')


def deployment(rows):
    native,expected=p.layout()
    p.check(rows==expected and len(rows)==200,'unexpected Dev200 labels')
    doc=p.evidence(native)
    p.put(LABELS,envelope(rows))
    doc.update(layout=dict(**p.reference(LABELS),data_sha256=p.digest(rows)),
               progress=str(STATUS),
               selection='First two different expert-solvable initial states per task and condition, '
                         'native order only, recorded before any tested policy sees a scene.',
               limits=dict(groups=100,per_group=2,episodes=200))
    return doc


def pending(rows):
    p.check(not READY.exists() and not (p.OUT/'ready.json').exists(),'locked Dev200 protocol missing')
    doc=deployment(rows)
    doc.update(status='PENDING',reason='No policy until all 200 expert scenes are signed and frozen.')
    if p.PUB.exists():
        p.check(p.raw(p.PUB).get('status')!='READY','cannot withdraw a locked Dev200 release')
    p.put(p.PUB,doc,replace=True)


def write_manifest(records):
    payload=b''.join(p.canonical(r)+b'\n' for r in records)
    with tempfile.NamedTemporaryFile(dir=p.OUT,prefix='.manifest-',delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp=Path(f.name)
    try:
        try:
            os.link(tmp,MANIFEST)
        except FileExistsError:
            p.check(MANIFEST.read_bytes()==payload,'immutable Dev200 manifest changed')
        fd=os.open(p.OUT,os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)
    p.check(not MANIFEST.is_symlink() and MANIFEST.read_bytes()==payload,
            'Dev200 read-back SHA failure')
    p.check([json.loads(line) for line in MANIFEST.read_bytes().splitlines()]==records,
            'Dev200 JSONL read-back mismatch')


def collect(rows,scenes,doc,signature):
    records=[]
    p.check(len(rows)==len(scenes)==200,'200 scenes required')
    seen=set()
    for j,row in enumerate(rows):
        c,i=divmod(j,2)
        p.check((row['cell'],row['trial'])==(c,i),'wrong Dev200 ordinal')
        name=p.key(c,i)
        scene=scenes[name]
        p.validate_scene(row,scene,scenes[p.key(c,0)] if i else None)
        path=p.OUT/'screen'/(name+'.json')
        capture=p.signed(path)
        p.check(capture['key']==name and capture['scene']==scene and capture['scored'] is False,
                'changed source before publication')
        task,mode=row['task'],row['condition']
        if i:pose19.distinct(p,p.key(c,0),name,scenes[p.key(c,0)],scene)
        roots=pose19.read(p,name,scene) if c>=32 else None
        physical=p.digest(dict(initial_id=scene['initial_id'],articulation_roots=roots))
        unique=(task,mode,physical)
        p.check(unique not in seen,'duplicate physical initial state')
        seen.add(unique)
        records.append(dict(
            **row,key=name,mode=mode,split=p.SPLIT,protocol_signature=signature,
            scene_seed=scene['scene_seed'],initial_id=scene['initial_id'],initial_obs=scene['initial_obs'],
            physical_initial_id=physical,articulation_roots=roots,
            pose_evidence=p.reference(pose19.path(p,name)) if roots else None,
            instruction=scene['instruction'],instruction_type=scene['instruction_type'],
            reproduction=dict(task=task,config='demo_'+mode,env_seed=42,start_seed=p.FIRST,
                              ordinal=i,accepted_seed=scene['scene_seed'],
                              rejected=scene['replay']['rejected'],chain=scene['replay']['chain'],
                              instruction_draw=scene['replay']['draw'],native_source=capture['native']),
            expert=dict(origin=capture['origin'],evidence=p.reference(path),
                        acceptance='R13 native play_once, plan_success, check_success and stable second setup',
                        tested_policy=False),
            H=32,E=24,N=2,noise=doc['noise'],scene_sha256=p.digest(scene),scene=scene))
    p.check(len({r['key'] for r in records})==len(seen)==200 and
            len({r['task'] for r in records})==50,'Dev200 task identity')
    for mode in ('clean','randomized'):
        subset=[r for r in records if r['mode']==mode]
        p.check(len(subset)==100 and len({(r['task'],r['trial']) for r in subset})==100,
                'Dev200 mode totals')
    return records


def freeze(rows,scenes,counts):
    p.check(counts==[2]*100 and len(scenes)==200,'no partial release')
    p.check((rows,scenes,counts)==scan(),'changed expert evidence during release')
    doc=deployment(rows)
    p.runtime_check()
    definition=dict(split=p.SPLIT,version=p.VERSION,native_loader_signature=p.BANK_ID,
                    settings=doc,implementation={name:p.sha(p.HERE/name) for name in GENERATOR},
                    generation_command=COMMAND)
    signature=p.digest(definition)
    records=collect(rows,scenes,doc,signature)
    p.put(PROTOCOL,definition)
    for rec in records:
        p.put(p.OUT/'scenes'/(rec['key']+'.json'),envelope(rec['scene']))
    index=p.OUT/'index.json'
    p.put(index,envelope({r['key']:r['scene_sha256'] for r in records}))
    write_manifest(records)
    h=p.sha(MANIFEST)
    release=dict(status='READY',split=p.SPLIT,benchmark=doc['benchmark'],owner='R19A-v2',
                 manifest=str(MANIFEST),manifest_sha256=h,sha256=h,protocol_path=str(PROTOCOL),
                 protocol_signature=signature,generation_command=COMMAND,
                 counts=dict(tasks=50,groups=100,total=200,clean=100,randomized=100,per_group=2),
                 expert_reuse=2,expert_new=198,policy_results_reused=0,layout=doc['layout'])
    # READY.json is the scheduler's publication boundary. Install it last.
    ref=dict(path=str(READY),sha256=p.sha256(p.canonical(release)+b'\n').hexdigest())
    p.check(not READY.exists() or p.reference(READY)==ref,'existing Dev200 READY mismatch')
    doc.update(status='READY',counts=counts,verified_scenes=200,manifest=str(MANIFEST),
               manifest_sha256=h,source_manifest=p.reference(MANIFEST),source_ready=ref,
               source_protocol=p.reference(PROTOCOL),protocol_signature=signature,
               initial_states=p.reference(MANIFEST),scenes=p.reference(index),
               scene_storage=str(p.OUT/'scenes'),runtime_adapter=p.reference(p.HERE/'runtime19.py'),
               native_adapter=p.reference(p.HERE/'native19.py'),
               pose_adapter=p.reference(p.HERE/'pose19.py'),
               physical_identity='R13 fingerprint plus exact articulation root world poses from cell 032 inclusive. Native replay and full camera/joint digests required for every scene.',
               device_scope=p.reference(p.HERE/'device_scope.py'),
               scope_approval=p.reference(p.HERE/'binding/approved.json'),
               launch=dict(entry=p.reference(p.HERE/'simulator.py'),api='prepare(runtime,device), check_scene(name,scene)'),
               protocol_tool=p.reference(p.HERE/'freeze19.py'))
    p.put(p.OUT/'ready.json',doc)
    if p.PUB.exists():
        old=p.raw(p.PUB)
        p.check(old['status']!='READY' or doc==old,'existing Dev200 release conflict')
    p.put(p.PUB,doc,replace=True)
    p.put(READY,release)
    p.check(ref==p.reference(READY),'READY read-back mismatch')
    progress(counts,status='READY',manifest_sha256=h,protocol=p.reference(p.PUB))
    return release
