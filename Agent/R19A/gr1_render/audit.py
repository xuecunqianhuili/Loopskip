"""Verify R13B's corrected E-F60 evidence from R19A without entering any GPU path."""
from pathlib import Path
import json, os, sys
from datetime import datetime
import protocol as p
import metrics as m
from protocol import L, require, read, sha

SID = '0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085'
OLD = '8e3fdb6a0569f3b208e732d245bef348e405e60604922e52aa9c0609bfa64a14'
HERE = Path(__file__).resolve().parent
V = HERE/'v1'
HANDOFF = HERE.parent/'handoff/robocasa_gr1.protocol.json'
BASE = p.plan(SID)
ROOT = p.root('full',SID)
GATES = p.root('cold',SID)
REG = p.D/'plans/native_reset_keys.json'
KEY = '003-001'
VERSION = 'robocasa_gr1-r13b-egl-msaa4-rgba32f-v1'
CLOSE = p.OUT/'shared/closeout_20261226_2227'
BEFORE = CLOSE/'before/robocasa_gr1/official_e_fp32/run/baseline.json'
SUSPENSION = HERE/'audited_suspension.json'
PARTIAL = HERE/'partial-F60.jsonl'

def immutable(path, data):
    if isinstance(data,dict) or isinstance(data,list):
        data = (json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if path.exists():
        require(path.read_bytes()==data, 'locked content changed '+str(path))
        return
    temp = path.with_name(f'.{path.name}.{os.getpid()}')
    with temp.open('xb') as dest:
        dest.write(data)
        dest.flush()
        os.fsync(dest.fileno())
    try:
        os.link(temp,path)
        p.flushdir(path.parent)
    finally:
        temp.unlink()

def ref(path):
    return dict(path=str(path), sha256=sha(path))

def preflight(expensive=False):
    manifest=p.validate(SID,check=expensive)
    model=manifest['model']
    require(model['candidate']=='E' and model['checkpoint_sha256']=='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932','checkpoint')
    cfg=manifest['protocol']
    require((cfg['route'],cfg['B'],cfg['Kv'],cfg['Ka'],cfg['H'],cfg['E'],cfg['N'],cfg['seed'])==('C',1,4,4,32,12,2,42),'path')
    rows=L.load(BASE/'layout.json')
    require(len(rows)==1200 and L.digest(rows)==p.RESET['layout'],'trial layout')
    byid={L.logid(t['cell'],t['trial']):t for t in rows}
    require(byid.keys()==p.RESET['reset'].keys(),'reset coverage')
    cards=m.verified_cards(SID)
    require(set(x['device']['id'] for x in cards.values())=={0,1,3,4,5,6,7},'GPU admission')
    noise=next(iter(cards.values()))['cases'][0]['noise']
    require(all(x['noise']==noise for c in cards.values() for x in c['cases']),'action noise changed')
    incident=L.load(p.C/'incident_recovery.json')
    scene=L.load(BASE/'selftest'/(KEY+'.json'))
    require(incident['revision']==SID and incident['checkpoint']==model['checkpoint_sha256']
            and incident['test_and_full_match'] and incident['scene']==L.digest(scene)
            and scene==L.load(BASE/'full'/(KEY+'.json')) and incident['primary']==L.load(GATES/'primary.json')
            and incident['gate']==sha(GATES/incident['primary']['uuid']/'gate.json')
            and incident['raw']==scene['frame_evidence']['ego_upright']['sha256']
            and incident['rgb']==scene['frame_evidence']['latest_rgb']['sha256'], 'incident evidence')
    require([r['id'] for r in incident['receipts']]==['003-000','003-001'],'incident order')
    for r in incident['receipts']:
        row=ROOT/'C'/(r['id']+'.json')
        require(sha(row)==r['file_sha'] and r['pid']==L.load(row)['producer_pid'],'incident trajectory')
    return manifest, byid, cards, noise, incident

def check_rows(byid, cards, noise):
    files=sorted((ROOT/'C').glob('*.json'))
    records=[]
    ids=set()
    for path in files:
        i=path.stem
        trial=byid[i]
        sf=BASE/'full'/path.name
        scene=L.load(sf)
        p.check_reset(i,scene)
        require(scene['fields']['video.ego_view'][2]==scene['frame_evidence']['latest_rgb']['sha256']
                and scene['initial_obs']==L.digest(scene['fields']) and scene['ordinal']==trial['trial']
                and scene['scene_seed']==0,'scene identity '+i)
        info=L.trialkey(trial,scene)
        row=L.load(path)
        m.check_record(row,info,SID,'full',None,noise)
        m.check_accel(row)
        require(cards[row['hardware']['uuid']]['device']==row['hardware'],'hardware '+i)
        key=L.digest(dict(scene=L.digest(scene),trial={k:info[k] for k in m.PAIR_FIELDS}))
        require(key not in ids,'duplicate '+i)
        ids.add(key)
        records.append(dict(domain='robocasa_gr1',route='E-F60',id=i,cell=trial['cell'],task=trial['task'],
            mode=trial['condition'],trial_index=trial['trial'],trial=info,
            success=row['success'],termination=row['termination'],steps=row['steps'],queries=row['queries'],
            episode_s=row['episode_s'],planning_s=row['planning_s'],file=str(path),file_sha256=sha(path),
            scene_path=str(sf),scene_sha256=sha(sf),scene_digest=L.digest(scene),pairing_key=key,
            finished=row['finished'],graph_replays=row['acceleration']['graph_replays'],reused=True,
            hardware=row['hardware'],producer_pid=row['producer_pid']))
    return records

def lock_ids(files):
    result={}
    for f in files:
        st=f.stat()
        result[str(f)]=f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}'
    return result

def check_stopped():
    """Observe processes and lock inodes without acquiring any R13 locks."""
    pins={
        p.R/'stop':'f23908c25ca36e1052ea6709d4027d6754753cdc9d782c7f263edc807491431b',
        p.R/'stop_eval':'f23908c25ca36e1052ea6709d4027d6754753cdc9d782c7f263edc807491431b',
        p.R/'baseline.json':'90bc471a1f547eb2a6bd81449b3b1aa718f2ef3683a91f506f30f02ddb4f4082',
        p.D/'STATUS.json':'c63d601dddf111e1dd00da60577b44184321cef91dd5b60b54db35e0f4dbe399',
        CLOSE/'stopped.json':'5e3f6941119c1fa8ba569e1b3f8e5febcfb7d347837e0b9c02184fc93c120093',
        CLOSE/'before_gpu.json':'6469fd2c2b7e488055f49da38107e4639344a57ea990232fe1d33b35f55a7f31',
        BEFORE:'dfcc746b1608aac41b1b8dbf73873ade148286f3c5b0c5acbc44b53aa79e7f92',
    }
    for f,h in pins.items():
        require(sha(f)==h,'changed owner closeout proof '+str(f))
    pre,stopped=read(BEFORE),read(CLOSE/'stopped.json')
    state,monitor=read(p.R/'baseline.json'),read(p.D/'STATUS.json')
    parent=int((p.R/'controller.pid').read_text())
    require((parent, state['pid'], monitor['pid'])==(4030811,4030817,4030813)
            and pre['pid']==state['pid'] and pre['stage']=='RUNNING'
            and pre['committed']==monitor['verified']==264 and pre['expected']==monitor['expected']==1200
            and state['stage']==monitor['stage']=='PAUSED' and state['candidate']==pre['candidate']=='E'
            and SID==pre['sig']==state['sig']==monitor['sid']==read(p.R/'eval_E.json')['sig'],
            'expected owner-confirmed E suspension only')
    require(not stopped['processes'] and stopped['r13_mib']==0 and len(stopped['gpu'])==8
            and all(g['own_mib']==0 and not g['r13'] for g in stopped['gpu']),'owner did not release R13')
    old={int(k) for k,v in read(CLOSE/'before_gpu.json')['processes'].items()
         if Path(v['cwd']).is_relative_to(p.D)}
    old.update(x['pid'] for x in pre['services'].values())
    require({parent,state['pid'],monitor['pid']}<=old,'missing owner process evidence')
    # PID reuse is allowed only for a different process born after the owner's clean snapshot.
    proc=Path('/proc')
    boot=int(next(s.split()[1] for s in (proc/'stat').read_text().splitlines() if s.startswith('btime ')))
    cutoff=datetime.fromisoformat(stopped['beijing']).timestamp()
    ticks=os.sysconf('SC_CLK_TCK')
    active=[]
    for entry in proc.glob('[0-9]*'):
        pid=int(entry.name)
        try:
            info=(entry/'stat').read_text().rsplit(')',1)[1].split()
            if info[0]=='Z':
                continue
            if pid in old and boot+int(info[19])/ticks<=cutoff:
                active.append(pid)
                continue
            if entry.stat().st_uid!=os.getuid():
                continue
            args=(entry/'cmdline').read_bytes().split(b'\0')
            executable=Path(os.fsdecode(args[0])).name.lower()
            if not (executable.startswith('python') or executable in {'bash','sh','dash','zsh'}):
                continue
            names={'run.py','service.py','bridge.py','monitor.py','reproduce_commands.sh',
                   'monitor.sh','replay_reset.py','preflight.py','incident_watch.py'}
            scripts=[f for f in map(Path,map(os.fsdecode,args)) if f.name in names]
            if any(f.is_relative_to(p.D) for f in scripts) or (
                    any(not f.is_absolute() for f in scripts)
                    and Path(os.readlink(entry/'cwd')).is_relative_to(p.D)):
                active.append(pid)
        except (FileNotFoundError,ProcessLookupError):
            pass
    require(not active,'R13 E controller or workers active '+str(active))
    locks=lock_ids([p.R/(name+'.lock') for name in
        ('controller','eval','monitor','preflight','incident_watch')]+
        [p.OUT/'shared/run'/f'gpu{i}.lock' for i in range(8)])
    held=[s for s in (proc/'locks').read_text().splitlines() if set(s.split()).intersection(locks.values())]
    require(not held,'R13 still holds lock(s) '+str(held))
    return dict(source_sha256={str(f):h for f,h in pins.items()},controller=parent,
        baseline=state['pid'],monitor=monitor['pid'],former_pids=sorted(old),active=active,
        paused_at=state['time'],stopped_at=stopped['beijing'],held_locks=held,lock_inodes=locks,
        last_running_snapshot_seconds=pre['full_elapsed_s'],owner_marker=(p.R/'stop').read_text().strip())

def task_prefixes(rows):
    have=[set() for _ in range(24)]
    for x in rows:
        cell,t=x['cell'],x['trial_index']
        require(0<=cell<24 and 0<=t<50 and x['id']==L.logid(cell,t)
                and t not in have[cell],'duplicate or invalid ordinal')
        have[cell].add(t)
    gaps=[L.logid(i,j) for i,cell in enumerate(have) for j in range(max(cell,default=-1)+1) if j not in cell]
    return [len(a) for a in have],gaps

def freeze_partial(rows,byid,info,before):
    counts,gaps=task_prefixes(rows)
    require(not gaps,'non-prefix R13 episodes, missing '+str(gaps))
    require(len(rows)==len(set(x['id'] for x in rows))==264 and len(info['missing'])==936,'closeout coverage')
    ids={x['id'] for x in rows}
    # Eight resets had already been observed but did not commit a result.
    # Preserve their complete observations for the resumed trial, never their score.
    bank={}
    for path in sorted((BASE/'full').glob('*.json')):
        key=path.stem
        obs=L.load(path)
        p.check_reset(key,obs)
        require(obs['ordinal']==byid[key]['trial'] and obs['initial_obs']==L.digest(obs['fields'])
                and obs['fields']['video.ego_view'][2]==obs['frame_evidence']['latest_rgb']['sha256'],
                'invalid bound scene '+key)
        bank[key]=L.digest(obs)
    require(ids<=bank.keys() and len(bank)==272,'owner scene bank changed')
    require(ids=={f.stem for f in (ROOT/'C').glob('*.json')}
            and all(sha(x['file'])==x['file_sha256'] and sha(x['scene_path'])==x['scene_sha256']
                    and bank[x['id']]==x['scene_digest'] for x in rows),'R13 changed during audit')
    require(check_stopped()==before,'owner state changed during audit')
    immutable(PARTIAL,''.join(p.canonical(item)+'\n' for item in rows).encode())
    first=read(SUSPENSION)['checked_at'] if SUSPENSION.exists() else p.stamp()
    proof=dict(status='PAUSED',closed_by_owner=True,checked_at=first,sig=SID,protocol=ref(HANDOFF),
               partial=ref(PARTIAL),partial_count=len(rows),prefix_counts=counts,prefix_gaps=gaps,
               missing=info['missing'],graph_replays=info['graph_replays'],scene_bank_digest=L.digest(bank),
               bound_without_score=sorted(bank.keys()-ids),owner=before)
    immutable(SUSPENSION,proof)
    info.update(closed_by_owner=True,partial_path=str(PARTIAL),partial_sha256=sha(PARTIAL),
                partial_count=len(rows),prefix_counts=counts,prefix_gaps=gaps,suspension=ref(SUSPENSION))

def verify_frozen(rows,byid,before):
    """CPU-only revalidation of a sealed prefix, including negative admission tests."""
    from unittest.mock import patch
    info=read(HERE/'verified.json')
    proof=read(SUSPENSION)
    require(info['closed_by_owner'] and info['partial_count']==proof['partial_count']==264
            and info['partial_sha256']==sha(PARTIAL) and info['partial_path']==str(PARTIAL)
            and info['suspension']==ref(SUSPENSION) and proof['owner']==before
            and proof['partial']==ref(PARTIAL),'invalid closeout link')
    require([json.loads(line) for line in PARTIAL.read_bytes().splitlines()]==rows,'prefix contents')
    present={x['id'] for x in rows}
    todo=set(byid)-present
    require(len(todo)==936 and sorted(todo)==proof['missing']==info['missing']
            and set(proof['bound_without_score'])<=todo and len(proof['bound_without_score'])==8,
            'uncommitted scene coverage')
    require(task_prefixes(rows)==(info['prefix_counts'],[]) and task_prefixes(rows[1:])[1]==['000-000'],
            'task prefix gap test')
    def must_reject(fn,substring):
        try:
            fn()
        except ValueError as exc:
            require(substring in str(exc),exc)
            return
        raise RuntimeError('negative test failed: '+substring)
    must_reject(lambda: task_prefixes(rows+[rows[0]]),'duplicate')
    with patch(__name__+'.lock_ids',return_value={'test':'FLOCK'}):
        must_reject(check_stopped,'still holds lock')
    with patch(__name__+'.sha',return_value='unknown'):
        must_reject(check_stopped,'changed owner closeout proof')
    require(before==check_stopped(),'owner suspension no longer valid')
    print('PASS: signed prefix, frozen files, 936 remaining, 8 bound-only, gap, duplicate, lock, owner pin')

def publish_data(manifest, byid, cards, noise, incident):
    p.inspect13.validated('gr1')
    p.inspect13.check_wan()
    old=p.D.parent
    orig=L.load(old/'checks/scene_audit/003-001.json')
    diag=orig['diagnostic']
    require(diag['initial_id']==incident['initial_id'] and diag['raw_unique']==65 and diag['policy_unique']==6
            and diag['n_including_initial']==97, 'historical drift')
    for k,digest in diag['source_sha256'].items():
        require(sha(old/k)==digest, 'changed '+k)
    stream_hash='8fe273dd6fffa035189ab1fb3a46a048db2db03d78f85d7d094912002690bc08'
    logs=[old/'logs/scene_audit'/f'multiview{j}.log' for j in ('0','5b')]
    for log in logs:
        require('OUT GL_RGBA32F (GL_RGBA32F) 64 12 bad_raw 0 [] bad_rgb 0 [] series '+stream_hash in log.read_text(),'multiview replay')
    # Preserve only the original, image-independent trial identities. Never reuse RGBA8 pixels.
    initial=[]
    for i,t in sorted(byid.items()):
        legacy=L.load(old/'plans/eval'/OLD/'full'/(i+'.json'))
        p.check_reset(i,legacy)
        a=dict(legacy,fields=dict(legacy['fields']))
        del a['frame_evidence'],a['initial_obs'],a['fields']['video.ego_view']
        initial.append(dict(id=i,cell=t['cell'],trial=t['trial'],task=t['task'],condition=t['condition'],
                    reset_sha256=p.RESET['reset'][i],nonimage=a))
    index=V/'reset_index.json'
    immutable(index, initial)
    meta=p.A/'checks/gr1_runtime.json'
    runtime=read(meta)
    assets=read(V/'verified_assets.json')
    require({k:q['archive_sha256'] for k,q in assets.items()}=={k:q['sha256'] for k,q in runtime['assets'].items()},'assets')
    primary=incident['primary']
    case=L.load(GATES/primary['uuid']/'step0/0.json')['proof']['paths']['C']['evidence']
    require(case['noise']['sha256']==noise,'noise')
    evidence=dict(incident=ref(p.C/'incident_recovery.json'), old_e_diagnostic=ref(old/'checks/scene_audit/003-001.json'),
        original_raw_distinct=65, original_policy_distinct=6, original_redraws=96,
        multiview=[ref(log) for log in logs], multiview_sha256=stream_hash,
        multi_pose_count=64, repetitions=12, unequal_frames=0,
        probe=KEY, cold_redraws_per_session=96, sessions_per_device=2,
        raw_sha256=incident['raw'], policy_sha256=incident['rgb'], initial_id=incident['initial_id'],
        scene=ref(BASE/'full'/f'{KEY}.json'), cold_reset=ref(BASE/'selftest'/f'{KEY}.json'),
        gates=[dict(device=cards[u]['device'],gate=ref(GATES/u/'gate.json'),
                    replays=[ref(GATES/u/f'reset-{kind}.json') for kind in ('step0','cold')])
               for u in sorted(cards)])
    immutable(V/'render_evidence.json',evidence)
    cfg=manifest['protocol']
    renderer={f:ref(p.D/'eval'/f) for f in ('sim_entry.py','precision.py','sim_env.sh','replay_reset.py')}
    result=dict(status='READY',domain='robocasa_gr1',version=VERSION,protocol_version=VERSION,
        compatible_with_r13=False,r13_compatible=False,
        compatible_signatures=[SID],incompatible_signatures=[OLD,'95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4'],
        compatibility='Compatible only with R13B official_e_fp32 after the MSAA correction. Original RGBA8 E and F trials excluded.',
        change='The 4-sample transient color attachment uses GL_RGBA32F in each context. Preserve the R13B ordered box submission, geometry, transparency, native resolve and uint8 readback.',
        renderer=cfg['renderer'],render_code=renderer,renderer_evidence=ref(V/'render_evidence.json'),
        simulator=ref(meta),commits=runtime['commits'],assets=runtime['assets'],asset_verification=ref(V/'verified_assets.json'),
        environment=dict(simulator_python=str(p.A/'env/gr1/bin/python'),policy_python=sys.executable,
            official_repository=str(p.OFF),official_commit=cfg['native']['official'],package_lock=ref(p.A/'review/gr1_env.lock'),
            policy_packages=cfg['native']['versions'],adapter=ref(p.A/'src/gr1_sim.py'),policy_io=ref(p.A/'src/policy13.py'),
            launch=ref(V/'simulator.py'),usage=ref(V/'USAGE.md'),read_only_roots=[str(p.A),str(p.D),str(p.OFF)]),
        model=dict(**manifest['model'],stats=str(p.STATS),revision=cfg['native']['revision'],wan=ref(p.A/'review/wan.sha256')),
        reference_manifest=ref(BASE/'manifest.json'),reference_signature=SID,
        protocol_digest_r13=L.digest(cfg),reference_backend=cfg['acceleration'],approved_devices=[cards[u]['device'] for u in sorted(cards)],
        excluded_devices=[dict(id=2,reason='Unresolved R13A EGL drift, no admission for this runtime.')],
        H=32,E=12,N=2,d=0.5,Kv=4,action_dim=29,batch=1,B=1,env_seed=0,noise_seed=42,
        noise=dict(**case['noise'],generator='Fresh CPU torch.Generator seed 42 on every planning request.'),
        precision=dict(image='BF16 after CHW float32 /255 *2 -1',state='float32',model='BF16 native elastic',
            noise='float32',actions='float32',control='float64',transient_msaa='GL_RGBA32F',readback='uint8'),
        preprocessing=dict(camera='egoview upright uint8 RGB 800x1280',crop='[310:770,110:1130]',
            resize='Native cv2.resize third positional argument as in R13A. Effective INTER_LINEAR at 720x480, pad 120 rows per side then 256x256.',
            opencv=ref(p.A/'checks/gr1_opencv.json'),input='video.ego_view latest frame',
            state=['left_arm:7','right_arm:7','left_hand:6','right_hand:6','waist:3'],
            instruction='annotation.human.coarse_action unchanged, including unlocked_waist prefix',
            normalization='Native GR1 min/max using the official dataset_stats.json'),
        control='Absolute arm and waist joints, continuous Fourier hand targets. Execute the first 12 actions per plan with the native composite controller.',
        max_steps=720,success='At least one native control step with reward > 0. Preserve native termination and truncation.',
        tasks=24,episodes_per_task=50,denominator=1200,mode='tabletop',
        layout=ref(BASE/'layout.json'),scene_manifest=ref(BASE/'layout.json'),initial_states=ref(index),reset_manifest=ref(REG),
        scene_bank=str((BASE/'full').resolve()),
        scene_binding='Sequential seed-0 resets per task. Match all 1200 non-image identities before scoring. Bind current FP32 raw and policy frame hashes. Compare full scene records to the write-once corrected bank as entries become available.',
        pairing_fields=list(m.PAIR_FIELDS),pairing_rule='R13B metrics.collect, full signed scene digest plus listed trial fields.',
        score_dependency='No E score required for protocol use.')
    immutable(V/'robocasa_gr1.protocol.json',result)
    immutable(HANDOFF,result)

def main():
    cmd=sys.argv[1]
    with p.locked(HERE/'run/audit.lock'):
        before=check_stopped()
        manifest,byid,cards,noise,incident=preflight(cmd!='audit' or not SUSPENSION.exists())
        rows=check_rows(byid,cards,noise)
        if cmd=='publish':
            publish_data(manifest,byid,cards,noise,incident)
        if cmd=='check':
            verify_frozen(rows,byid,before)
            print('verified',len(rows),'cards',len(cards),'reference',SID)
            return
        require(HANDOFF.read_bytes()==(V/'robocasa_gr1.protocol.json').read_bytes(),'protocol drift')
        missing=sorted(set(byid)-{r['id'] for r in rows})
        info=dict(verified=len(rows),expected=1200,complete=False,episodes_path=None,episodes_sha256=None,
                  records_digest=None,manifest=ref(BASE/'manifest.json'),protocol=ref(HANDOFF),scene_index=ref(V/'reset_index.json'),
                  rows_dir=str(ROOT/'C'),sig=SID,checked_at=p.stamp(),gate_count=len(cards),missing=missing,
                  graph_replays=sum(r['queries'] for r in rows),source_status=str(p.D/'STATUS.json'))
        freeze_partial(rows,byid,info,before)
        p.write(HERE/'verified.json',info)
        print(p.canonical({k:v for k,v in info.items() if k!='missing'}))

if __name__=='__main__':
    main()
