"""Read-only verification and atomic import of official E A0/A1 closed-loop evidence."""
from r19lib import *
from paths import SUITES, check_plan
from journal import decode, encode, same_outcome, validate_slots, validate_batches, locked_asset
from waves import bit_hash
import importlib.metadata
import subprocess

PROTO_SHA='1d083c61dea6b819eb84771692c8d49887197e12147b297556d16d0ffec27dde'
CODE_SHA='da1a8725df171f32534772f2607090b637917d526044cce3422b21319318604b'
EP_SHA={'A0':'9b5a06c1b61fb3fadc55b0f95508105b5a050431c5f60d5365d02f9da10241f6',
        'A1':'be7c10e99f5672d47bf4de21d54a025ceea2d6f521de35cd5d0d56e3207669ed'}
GATE=A/'checks/libero/gate.json'
CASES=['F60','U36','P42','BS2-42']
PHYS=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
SLOTS={
 'F60':[list(range(30))]*2,
 'U36':[[0,1,2]+list(range(15,30))]*2,
 'P42':[[0,1,2]+list(range(21,30)),list(range(30))],
 'BS2-42':[list(range(6))+list(range(21,30)),[0,1,2]+list(range(6,30))]
}


def trace(case):
    return dict(vision=PHYS,steps=[dict(slots=order,action=[PHYS[i] for i in order],
                  vision=[PHYS[i] for i in order]) for order in SLOTS[case]])


def save(path,x):
    path=Path(path)
    assert path.resolve().is_relative_to(D)
    path.parent.mkdir(exist_ok=True,parents=True)
    data=x if isinstance(x,bytes) else encode(x)
    # Concurrent shards may finish the same all-wave audit. Only identical bytes are idempotent.
    try:
        locked_asset(path,data)
    except FileExistsError:
        assert path.read_bytes()==data,('conflicting concurrent commit',path)


def lines(path):
    return [decode(l) for l in path.read_bytes().splitlines()]


def file_info(p):
    return dict(path=str(p),sha256=digest(p))


def verify_old_code():
    assert digest(OLD/'plans/code.json')==CODE_SHA
    code=read(OLD/'plans/code.json')
    for k,v in code.items():
        assert digest(OLD/k)==v,k
    return code


def verify_assets():
    import torch, vla_eval
    from simulation19 import names,_verify_source,OFFICIAL
    verify_old_code()
    assert digest(OLD/'plans/protocol.json')==PROTO_SHA
    p=read(OLD/'plans/protocol.json')
    env=p['environment']
    spec=p['spec']
    assert (spec['horizon'],spec['execute'],spec['settle_steps'],spec['seed'])==(32,10,30,42)
    assert spec['control_budgets']==[400,400,400,700]
    assert spec['rng']['noise']['shape']==[1,32,7] and spec['rng']['noise']['seed']==42
    assert env['executable']==sys.executable and env['python']==sys.version
    for module,v in env['versions'].items():
        if module=='cuda_build':
            assert torch.version.cuda==v
        elif module=='torch_import':
            assert torch.__version__==v
        elif module=='vla_eval_import':
            assert vla_eval.__version__==v
        elif v is not None:
            assert importlib.metadata.version(module)==v, (module,v)
    _verify_source()
    for path,rev in [(ROOT/'simulator/LIBERO','8f1084e3132a39270c3a13ebe37270a43ece2a01'),
                     (ROOT/'third_git/LoopedWAM',env['upstream']['commit'])]:
        cmd=['git','--no-optional-locks','-C',str(path)]
        assert subprocess.check_output(cmd+['rev-parse','HEAD'],text=True).strip()==rev
        subprocess.run(cmd+['diff','--quiet','HEAD','--','libero/libero' if path.name=='LIBERO' else 'src'],check=True)
    for path,h in env['sources'].items():
        assert digest(path)==h,path
    for info in env['imports'].values():
        assert digest(info['file'])==info['sha256']
    official=names()
    assert len(env['tasks'])==40
    for ix,t in enumerate(env['tasks']):
        assert t['suite']==OFFICIAL[SUITES[ix//10]] and t['task_id']==ix%10
        assert t['name']==official[SUITES[ix//10],ix%10]
        for field in ['init','bddl']:
            assert digest(t[field+'_path'])==t[field+'_sha256']
        assert digest(t['cache']['path'])==t['cache']['sha256']
        assert env['prompt_template'].format(task=t['language'])==read(DATA/'prompts.json')[t['prompt']]
    assert digest(DATA/'prompts.json')==env['prompts']['sha256']
    assert digest(D/'config/config.yaml')==digest(OLD/'runtime/libero_config/config.yaml')
    hashes={f:h for h,f in map(str.split,(ROOT/'Agent/R13A/weights/SHA256SUMS').read_text().splitlines())}
    hf=read(ROOT/'Agent/R13A/review/hf.json')
    assert hf['sha']=='79fd79721b80dead1a38fca88183164d81d02d54'
    assert digest(MODEL)==hashes['libero/LoopedWAM-E/policy.pt']==E_SHA
    assert digest(STATS)==hashes['libero/LoopedWAM-E/dataset_stats.json']==p['constants']['stats']
    assert digest(VAE)==p['constants']['VAE']
    return p


def audit_archive(case,plan,protocol):
    ident=REUSE[case]
    checks=OLD/'checks'/ident
    ck=OLD/'checkpoints'/ident
    episodes=OLD/'results'/ident/'episodes.jsonl'
    weights=read(OLD/f'weights/{ident}.json')
    assert weights['roles']==dict(action='E',proprio='E',step_condition='E',vae='VAE',vision='E')
    assert weights['text_cache_sha256']==protocol['environment']['text_cache_sha256']
    assert weights['sources']['E']['path']==str(MODEL) and weights['sources']['E']['sha256']==E_SHA
    for k in ('VAE','stats','text'):
        assert weights['sources'][k]['sha256']==protocol['constants'][k]
    assert digest(OLD/weights['tables']['E']['path'])==weights['tables']['E']['sha256']
    assert weights['trace']==trace(case)
    spec=weights['spec']
    ka=4 if case=='F60' else 2
    assert spec==dict(vision='E',action='E',kv=4,n=2,id=ident,ka=[ka,ka],d=.5,
        vision_blocks=30,action_blocks=60 if ka==4 else 36,read=[list(range(5-ka,5))]*2)
    assert spec in read(OLD/'plans/matrix.json')['queue']
    sig=dict(id=ident,code=CODE_SHA,weights=canonical(weights),topology=canonical(protocol['devices']),
             config=canonical(spec),plan=canonical(plan),protocol=PROTO_SHA)
    assert read(ck/'signature.json')==sig
    gates=read(checks/'gates.json')
    assert gates['signature']==sig and all(gates['G'+str(i)]=='PASS' for i in range(4))
    det=read(checks/'determinism.json')
    assert det['signature']==sig and det['first']==det['second'] and det['episodes']==112
    assert not det['differences'] and not det['mismatches']
    assert digest(checks/'structure.json')==ARCHIVE_SHAS[ident]
    gate=read(checks/'structure.json')
    assert gate['signature']==sig and gate['observations']==digest(OLD/'checks/b1_inputs.npz')
    assert len(gate['examples'])==3
    hooks=[['v',i,4] for i in PHYS]+[['a',PHYS[i],4] for s in SLOTS[case] for i in s]
    import torch
    for index,x in enumerate(gate['examples']):
        assert x['trace']==trace(case) and x['hook']==hooks
        assert x['time']==[1000,500] and x['dt']==[-.5,-.5] and x['d']==[.5,.5]
        assert x['shapes']==dict(vision=4,action=[4,4])
        assert {'speed0','speed1','updated0','updated1','full','executed','grip'} <= x['reference'].keys()
        for h,ref,err in [*x['reference'].values(),x['repeat'],x['command']]:
            assert h==ref and err==0
        for key,t in zip(('images','state','text','mask','noise'),prepare(reuse_inputs(index)),strict=True):
            t=t.contiguous()
            h=sha(str((str(t.dtype),list(t.shape))).encode()+t.view(torch.uint8).numpy().tobytes())
            assert x['reference'][key][0]==h
    assert digest(episodes)==EP_SHA[ident]
    rows=lines(episodes)
    assert len(rows)==2000 and len(list(ck.glob('wave-*.json')))==500
    commits=[]
    requests=batches=0
    for w in range(500):
        f=ck/f'wave-{w:04d}.json'
        data=decode(f.read_bytes())
        body=data['body']
        assert data['sha256']==canonical(body)
        assert body['signature']==sig and body['wave']==w
        wave=body['results']
        assert list(map(canonical,wave))==body['slot_hashes']
        validate_slots(w,wave,plan)
        validate_batches(wave,body['batches'])
        for i,r in enumerate(wave):
            assert r['protocol_hash']==PROTO_SHA and r['id']==ident
            assert rows[4*w+i]==dict(r,commit_hash=data['sha256'],signature=sig)
            assert read(ck/f'seen-{w:04d}-{i}.json')==same_outcome(r)
            assert len(r['boundary'])+1==r['requests']
            requests+=r['requests']
        for b in body['batches']:
            assert b['trace_hash']==canonical(trace(case)) and b['measured_shapes']==dict(vision=4,action=[4,4])
            batches+=1
        commits.append(data['sha256'])
    print(case,'checked',len(commits),'waves,',requests,'requests')
    return rows,dict(source=ident,signature=sig,commits_sha256=canonical(commits),episodes=file_info(episodes),
                     checks={k:file_info(checks/(k+'.json')) for k in ('gates','structure','determinism','b4')},
                     batches=batches,requests=requests,trace=trace(case),wave_folder=str(ck))


def identity(r):
    return {k:r[k] for k in ('suite','task_id','task_name','init_state','wave','slot',
                              'stabilized_state_hash','first_frame_hash')}


def publish(case,rows,source,protocol):
    assert len(rows)==2000
    scenes=read(D/'scenes.json')
    assert len(scenes)==2000
    folder=D/'results'/case
    output=[]
    for i,(row,scene) in enumerate(zip(rows,scenes,strict=True)):
        assert identity(row)==identity(scene)
        output.append(dict(row,domain='libero',case=case,method='E-'+case,episode=scene['init_state'],
                      instruction=scene['instruction'],scene_sha256=canonical(scene),task=scene['task_name'],
                      group=scene['suite'],noise_sha256=NOISE_SHA,weight_sha256=E_SHA,
                      H=32,E=10,N=2,batch=4,mode='official',initial_state_sha256=scene['stabilized_state_hash']))
    save(folder/'episodes.jsonl',b''.join(encode(x)+b'\n' for x in output))
    result=dict(status='ACCEPTED',case=case,method='E-'+case,domain='libero',valid=2000,denominator=2000,
                successes=sum(r['success'] for r in output),episodes=file_info(folder/'episodes.jsonl'),
                protocol=file_info(protocol),source=source,weight_sha256=E_SHA,noise_sha256=NOISE_SHA,
                reused=2000 if case in REUSE else 0,new=0 if case in REUSE else 2000)
    save(folder/'acceptance.json',dict(result,signature_sha256=canonical(result)))
    return result


def audit():
    configure()
    p=verify_assets()
    plan=lines(OLD/'plans/episodes.jsonl')
    check_plan(plan)
    histories={case:audit_archive(case,plan,p) for case in REUSE}
    scenes=[]
    for i,(a,b) in enumerate(zip(histories['F60'][0],histories['U36'][0],strict=True)):
        task=p['environment']['tasks'][i//50]
        assert identity(a)==identity(b) and task['name']==a['task_name']
        scenes.append(dict(identity(a),instruction=task['language'],bddl_sha256=task['bddl_sha256'],
                      init_file_sha256=task['init_sha256'],prompt_sha256=task['cache']['sha256']))
    save(D/'scenes.json',scenes)
    timing=load_inputs()
    b1=read(INPUT_MANIFEST)['b1']
    tkeys=[{k:x[k] for k in ('round','suite','task_id','episode','slot','wave','first_frame','input_sha256','task')} for x in b1]
    assert len({(x['suite'],x['task_id'],x['episode']) for x in tkeys})==120
    assert {x['task'] for x in tkeys}=={t['language'] for t in p['environment']['tasks']}
    assert sha(prepare([timing[0]])[-1].numpy().tobytes())==NOISE_SHA
    save(D/'b1_inputs.json',dict(source=file_info(INPUT_MANIFEST),inputs=tkeys,noise_sha256=NOISE_SHA))
    protocol=D/'protocol.json'
    save(protocol,dict(status='READY',domain='libero',version='R19A-1',reuses='R08B-1',
            original=file_info(OLD/'plans/protocol.json'),scenes=file_info(D/'scenes.json'),
            b1=file_info(D/'b1_inputs.json'),weight=file_info(MODEL),stats=file_info(STATS),vae=file_info(VAE),
            revision=read(ROOT/'Agent/R13A/review/hf.json')['sha'],simulator_revision='8f1084e3132a39270c3a13ebe37270a43ece2a01',
            config=p['spec'],numeric=p['numeric'],legacy_code_sha256=CODE_SHA,noise_sha256=NOISE_SHA,
            camera=p['simulator'],inputs=p['inputs'],gripper=p['gripper'],reset=p['reset'],
            physical_placement='R19A per shard, UUID locked. Slots and synchronous waves unchanged.',
            paths={c:trace(c) for c in CASES},N=2,d=.5,preprocessing=file_info(D/'r19lib.py'),
            simulator=file_info(D/'simulation19.py'),environment=file_info(D/'env.sh')))
    for case,(rows,source) in histories.items():
        result=publish(case,rows,source,protocol)
        print('ACCEPTED',case,result['successes'],result['episodes'])


if __name__=='__main__':
    audit()
