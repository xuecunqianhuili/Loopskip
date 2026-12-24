"""F5-only eligibility audit. Inspect signatures from other groups, never load their results."""
import csv, datetime, hashlib, importlib.metadata, json, os, subprocess, sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
F = OUT.parent / 'R10F'
ROOT = OUT.parents[1]
sys.path.insert(0,str(F/'src'))
import verifyf as v
from common import read, digest, canonical, STATS, HARNESS, DATA, VAE, save
assert __debug__ and v.OUT == F
DESIGN = OUT/'plans/comparisons.json'
H = 'F5_42'
CASE = F/'results'/H
WEIGHT='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
STATIC=dict(protocol_sha256='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c',
            topology_sha256='ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b')

def inventory():
    fields = ['model_sha256','noise_seed','protocol_sha256','topology_sha256']
    identity = [WEIGHT,42,*STATIC.values()]
    inspected = dict()
    grouped = {}
    for folder in ('Agent','experiments','results','outputs'):
        for here, dirs, files in os.walk(ROOT/folder):
            p = Path(here)
            dirs[:] = [d for d in dirs if d not in ('.git','__pycache__') and p/d != OUT]
            for file in files:
                if file not in ('run.json','spec.json','episodes.jsonl','wave_000.json'): continue
                with (p/file).open('rb') as stream:
                    head = stream.read(4096)
                inspected[file] = inspected.get(file,0)+1
                if WEIGHT.encode() not in head and b'F5_ep5_merged.pt' not in head: continue
                # Inspect metadata only, skip checks and self-tests.
                if any(part in ('checks','transfer','repeat','repeatA','repeatB') for part in p.parts): continue
                if file in ('run.json','spec.json'):
                    raw = read(p/file)
                    if not isinstance(raw,dict): continue
                    z = [raw.get(k) for k in fields]
                    grouped[str(p.relative_to(ROOT))] = dict(signature=dict(zip(fields,z)),base_signature_match=z==identity,route=raw.get('route',raw.get('case')))
                elif file == 'wave_000.json':
                    grouped[str(p.relative_to(ROOT))] = dict(wave_count=sum(f.startswith('wave_') and f.endswith('.json') for f in files))
                else:
                    grouped.setdefault(str(p.relative_to(ROOT)),dict(check='no spec'))
    return dict(files=inspected,candidates=grouped)


def assets():
    plan = read(F/'plans/waves.json')
    v.check_fields(plan,**STATIC)
    protocol=plan['protocol']
    v.check_plan(plan)
    sign=read(F/'plans/evalf.json')
    v.check_fields(sign,**STATIC,raw_plan_sha256=digest(F/'plans/waves.json'),actual_calls=v.TRACE,
                   real_repeat_waves=protocol['repeat'],environment='easywam',adapter_sha256=canonical(sign['code']))
    git=['git',f'--git-dir={HARNESS}/.git',f'--work-tree={HARNESS}']
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==protocol['commit']
    subprocess.run(git+['diff','--quiet','HEAD','--','src'],cwd=HARNESS,check=True)
    import vla_eval
    assert Path(vla_eval.__file__).resolve().is_relative_to(HARNESS/'src')
    versions={k:importlib.metadata.version(k) for k in ['torch','torchvision','numpy','robosuite','mujoco']}
    versions.update(vla_eval=vla_eval.__version__,python=sys.version,executable=sys.executable)
    v.check_fields(protocol['version'],**versions)
    for path,ref in protocol['dependencies'].items():
        code=canonical({str(p.relative_to(path)):digest(p) for p in sorted(Path(path).rglob('*.py'))})
        assert code==ref,path
    assert digest(STATS)==protocol['stats'] and digest(VAE)==protocol['vae']
    assert digest(F/'checks/eval_tasks.json')==protocol['tasks_sha256']
    text=canonical({str(p.relative_to(DATA)):digest(p) for p in sorted((DATA/'text').rglob('*')) if p.is_file()})
    assert text==protocol['text']
    import torch
    noise=torch.randn((1,8,7),dtype=torch.float32,device='cpu',generator=torch.Generator(device='cpu').manual_seed(42))
    noise_sha=hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    spec=read(CASE/'spec.json')
    v.check_fields(spec,**STATIC,case=H,model='F5',model_sha256=WEIGHT,noise_seed=42,env_seed=42,noise_sha256=noise_sha)
    manifest=read(F/'plans/manifest.json')
    train=read(F/'checks/train.json')
    proof=read(F/'checks/engineering.json')
    deployed=read(F/'checks/deploy_F5_matrices.json')
    merge=read(F/'checks/merge_F5.json')
    validated=read(F/'checks/final_validation.json')
    v.check_fields(validated,status='PASS',engineering_sha256=digest(F/'checks/engineering.json'),train_step=10850,**STATIC)
    v.check_fields(manifest,origin=str(F.parent/'R09/checkpoints/F/step_06510.pt'),source_step=6510,end_step=10850,
                   updates=4340,normalization='Min-Max',stats_sha256=digest(STATS),H=8,E=8,Kv=4,Ka=4,head=True)
    v.check_fields(train,status='PASS',mode='formal',step=10850,start=6510,epoch=5,manifest=digest(F/'plans/manifest.json'))
    v.check_fields(proof,status='PASS',source_sha256=manifest['identity']['F3'],train_step=10850,count=4340,
                   stats_sha256=digest(STATS),base_sha256=manifest['base_sha256'],manifest=digest(F/'plans/manifest.json'))
    with (F/'logs/train.csv').open() as fp:
        history=list(csv.DictReader(fp))
    assert [int(r['step']) for r in history]==list(range(6511,10851))
    assert sum(int(r['valid']) for r in history)==proof['valid'] and sum(int(r['valid_aux']) for r in history)==proof['valid_aux']
    weights={path:sha for sha,path in (row.split() for row in (F/'weights.sha256').read_text().splitlines())}
    files=['weights/F5_ep5_merged.pt','checkpoints/step_10850.pt','checkpoints/ep5_ema.pt']
    for name in files:
        assert weights[name]==digest(F/name),name
    assert weights[files[0]]==WEIGHT==validated['weights']['F5']
    assert str(F/files[0])==sign['models']['F5']
    provenance=dict(status='PASS',tag='F5',step=10850,sha256=WEIGHT,source=digest(F/'src/deployf.py'),
                    checkpoint_sha256=weights[files[1]],ema_sha256=train['ema'],online_sha256=train['online'],online_distinct=True)
    v.check_fields(deployed,**provenance,independent_ema_sha256=weights[files[2]],ema_tensors_compared=48,
                   source_arm='F',stats_sha256=digest(STATS),base=manifest['base_sha256'])
    assert len(deployed['matrices'])==24 and len(deployed['aliases'])==338
    v.check_fields(merge,**provenance,changed=24,unchanged=973,aliases=338,base_sha256=manifest['base_sha256'],
                   matrix_audit=digest(F/'checks/deploy_F5_matrices.json'),bitwise=True,clean_native_state_verified=True,
                   weights=sign['models']['F5'],mode='canonical',active=[4,3,1],noise_seed=42)
    source_hashes={**manifest['sources'],**sign['code'],**read(F/'plans/dynamic.json')['code'],
                    **{f'src/{n}.py':h for n,h in protocol['code'].items()}}
    for filename,h in source_hashes.items():
        assert digest(F/filename)==h,filename
    assert digest(F/'src/verifyf.py')==validated['provenance']['src/verifyf.py']
    files=files+['weights.sha256','plans/waves.json','plans/evalf.json','plans/manifest.json','checks/train.json',
                'checks/merge_F5.json','checks/deploy_F5_matrices.json','checks/engineering.json','logs/train.csv',
                'checks/final_validation.json','src/verifyf.py','src/statsf.py',f'results/{H}/spec.json',f'results/{H}/run.json']
    return dict(spec=spec,training_source=manifest['origin'],source_sha256=manifest['identity']['F3'],
                start=train['start'],step=train['step'],ema=train['ema'],aliases=merge['aliases'],changed=merge['changed'],
                training_mask='all four rounds full for velocities (30 slots), auxiliary h4 stops before tail after slot 26',
                training_d=dict(FM=0,SC=[1/8,1/5,1/4,1/2],SC_targets=[1/16,1/10,1/8,1/4],auxiliary=1/5),
                current_versions=versions,commit=protocol['commit'],stats=digest(STATS),sdpa=protocol['sdpa'],text=text,vae=protocol['vae'],
                dependencies=protocol['dependencies'],source_hashes=source_hashes,paths={n:digest(F/n) for n in files},
                R11_code_only=digest(OUT.parent/'R11/src/paths11.py'),audit_script=digest(__file__))


def archived_transport(root,g,cache):
    # Historical worker admission provenance only. Other policies' raw trajectories are excluded.
    path=root/f'checks/transfer_gpu{g}.json'
    gate=read(path)
    v.check_fields(gate,status='PASS',gpu=g,waves=[0,62],dynamic_sha256=cache['dynamic']['dynamic_sha256'],**STATIC)
    return digest(path),datetime.datetime.fromisoformat(gate['utc'])


def audit():
    inventory_result=inventory()
    print('F5 scan',inventory_result,flush=True)
    inventory_path=OUT/'checks/rev_inventory.json'
    if inventory_path.exists():
        assert read(inventory_path)['candidates']==inventory_result['candidates']
    else: save(inventory_path,inventory_result)
    a=assets()
    assets_path=OUT/'checks/rev_assets.json'
    if assets_path.exists():
        sealed=read(assets_path)
        assert {k:v for k,v in sealed.items() if k!='audit_script'}=={k:v for k,v in a.items() if k!='audit_script'}
    else: save(assets_path,a)
    v.check_transfer=archived_transport
    plan=read(F/'plans/waves.json')
    sealed=read(F/'checks/final_validation.json')
    signatures=dict(**STATIC,model_sha256=WEIGHT,noise_sha256=a['spec']['noise_sha256'])
    records,_,latency=v.check_case(F,H,{},v.check_plan(plan),signatures,None,True)
    sha=digest(CASE/'episodes.jsonl')
    gate=read(F/f'checks/G4_{H}.json')
    v.check_fields(gate,status='PASS',real_selfcheck_per_seed=64,excluded_from_formal=64,**STATIC)
    v.check_fields(gate['cases'][H],episodes_sha256=sha,run_sha256=digest(CASE/'run.json'),
                   repeat_sha256=digest(F/f'checks/repeat_{H}.json'),restart_sha256=digest(F/f'checks/restart_{H}.json'))
    assert sha==sealed['episodes_sha256'][H]
    count=sum(row[0] for row in records.values())
    long_count=sum(row[0] for key,row in records.items() if key[0]==v.SUITES[-1])
    assert len(records)==2000
    wave_sha={f.name:digest(f) for f in sorted((F/'recordings'/H).glob('wave_*.json'))}
    assert len(wave_sha)==500
    out=dict(status='PASS',eligibility='historical audit only, new representative replay required before pairing',
             waves=len(wave_sha),episodes=len(records),success=count,long_success=long_count,episodes_sha256=sha,
             raw_waves=wave_sha,archived_acceptance='R10F transfer receipt metadata only, no other model traces',
             missing=['input_sha256 (combined model input)', 'steps_slots (explicit KV slot trace)'],
             assets_sha256=digest(OUT/'checks/rev_assets.json'),inventory_sha256=digest(OUT/'checks/rev_inventory.json'),
             requests=latency['requests'],dispatches=latency['batches'])
    receipt=OUT/'checks/rev_history.json'
    if receipt.exists(): assert read(receipt)==out
    else: save(receipt,out)
    save(OUT/'checks/rev_rechecked.json',dict(status='PASS',history_sha256=digest(receipt),source=digest(__file__)))
    print('Audited F5',len(records),count,long_count,flush=True)


if __name__=='__main__':
    audit()
