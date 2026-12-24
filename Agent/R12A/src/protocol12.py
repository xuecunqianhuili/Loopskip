from base12 import *
MAN=R11/'plans/manifest.json'
SEL=R11/'plans/selection_42.json'
DEC=R11/'plans/decision_42.json'
HAND=R11/'results/R12_handoff.json'
def state11():
    st=read(R11/'STATUS.json',{})
    stage=str(st.get('stage',''))
    result=dict(stage=stage,model='C3',routes='SAB',handoff=False,decision='unlocked')
    if stage.upper() in ('FAILED','ABORTED','TERMINATED','CANCELLED','STOPPED','NO_QUALIFIED_PAIR','NO_QUALIFIED_COMBINATION'):
        return dict(result,stop=stage)
    if SEL.with_suffix('.sha256').exists():
        sel=locked(SEL)
        assert sel['manifest_sha256']==digest(MAN) and sel['seed']==42 and sel['decision_sha256']==digest(DEC)
        if sel.get('status')=='NO_QUALIFIED_PAIR':return dict(result,stop='NO_QUALIFIED_PAIR')
        assert sel['status']=='QUALIFIED_42' and sel['model'] in ('C3','M1') and sel['fast'] in ('A','B') and sel['slow']=='S'
        model=sel['model']
        assert sel['evidence'][model]['fast']==sel['fast'] and sel['evidence'][model]['guard']
        result.update(model=model,routes='S'+sel['fast'],selection_sha256=digest(SEL),decision='locked42',handoff=HAND.is_file())
    elif DEC.with_suffix('.sha256').exists() and locked(DEC).get('trigger') and ('M1' in stage or str(st.get('group')).startswith('M1') or (R11/'logs/train_live.json').exists() or (R11/'weights/M1_merged.pt').exists()):
        result.update(model='M1',decision='repair')
    if result['model']=='M1':
        g=read(R11/'checks/gates_M1.json',{})
        if not ((R11/'weights/M1_merged.pt').exists() and g.get('status')==g.get('G1')==g.get('G2')=='PASS'):result.update(pending=True)
    return result
def model_meta(model):
    assert model in ('C3','M1')
    g=read(R11/f'checks/gates_{model}.json')
    assert g['status']==g['G1']==g['G2']==g['G0']['status']=='PASS' and g['bitwise']
    assert g['G0']['stats_sha256']==STAT_SHA and g['G0']['ema'] and g['G0']['merged_only']
    path=C3 if model=='C3' else R11/'weights/M1_merged.pt'
    assert Path(g['path'])==path and g['G0']['step']==(6510 if model=='C3' else 2170)
    if model=='C3':assert g['sha256']==C3_SHA==read(path.with_suffix('.json'))['sha256']
    else:assert g['sha256']==read(R11/'checks/merge_M1.json')['sha256']==read(path.with_suffix('.json'))['sha256']
    return path,g['sha256']
def model_h(model):
    import torch
    path,h=model_meta(model)
    assert h==digest(path) and STAT_SHA==digest(STATS)
    meta=path.stat()
    ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert ck['training_state']==dict(ema=True,update=ck['step']) and ck['step']==(6510 if model=='C3' else 2170)
    assert ck['stats_sha256']==STAT_SHA and ck['horizon']==8
    assert all(ck['mot']['mixtures.action.'+k].data_ptr()==a.data_ptr() for k,a in ck['student_action'].items())
    assert not any('lora' in k.lower() for k in [*ck,*ck['mot']])
    def sub(d,prefix=''):
        hs=[]
        for k,t in sorted(d.items()):
            if k.startswith(prefix):hs.append([k,list(t.shape),str(t.dtype),sha(t.contiguous().view(torch.uint8).numpy().tobytes())])
        assert hs
        return sig(hs)
    return dict(model=model,path=str(path),stat=[meta.st_size,meta.st_mtime_ns],sha256=h,step=ck['step'],
         video_sha256=sub(ck['mot'],'mixtures.video.'),proprio_encoder_sha256=sub(ck['proprio_encoder']),student_action_sha256=sub(ck['student_action']),step_condition_sha256=sub(ck['step_condition']))
def version(model):
    m=locked(MAN);p=m['protocol']
    assert m['C3_sha256']==C3_SHA and m['C3']==str(C3)
    assert m['protocol_sha256']==canon_r11(p) and p['stats']==STAT_SHA and p['vae']==digest(VAE)
    assert p['H']==p['E']==8 and p['Kv']==p['batch']==4 and p['amp']=='bf16' and not p['gpu_graph']
    entry={f'src/{name}.py':digest(R11/f'src/{name}.py') for name in ('paths11','inference','gates11','adapter/eval_libero')}
    for k,h in entry.items():assert p['code'][k]==h
    assert read(R11/f'checks/gates_{model}.json')['paths_sha256']==entry['src/paths11.py']
    cache={str(f.relative_to(DATA)):digest(f) for f in sorted((DATA/'text').rglob('*')) if f.is_file()}
    assert canon_r11(cache)==p['text']
    model_data=model_h(model)
    index=plan_hashes()
    core={x:digest(OUT/x) for x in ['src/pair12.py','src/index12.py','src/views12.py','src/base12.py','env.sh']}
    spec=dict(**model_data,index=index['index_signature'],index_sha256=digest('plans/index.json'),views_sha256=digest('cache/views/ready.json'),
        G0_sha256=digest('checks/G0.json'),R11_manifest_sha256=digest(MAN),R11_gate_sha256=digest(R11/f'checks/gates_{model}.json'),
        entry=entry,src=core,normalization='native min/max',stats_sha256=STAT_SHA,vae=p['vae'],text_cache_sha256=p['text'],
        text_weights_sha256=read(R08/'checks/cache_hashes.json')[str(WAN/'models_t5_umt5-xxl-enc-bf16.pth')],
        paths={r:m['paths'][r] for r in 'SAB'},H=8,E=8,Kv=4,visual=30,physical_schedule=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11],
        X=['pool(V4)','pool(V4-V3)','masked_mean(text)','normalized_state'],dimensions=[1536,1536,4096,8],taps=[20,26],
        masks=dict(video='all 392 current frame tokens',text='plans/text.json 128 bool excluding padding and before proprio'),
        observation=read('checks/G0.json')['preprocessing'],noise=['R12A-v1/main','flat canonical window key','SHA256 high 8 bytes big endian & (2**63-1)','CPU Generator FP32 [1,8,7]'],
        dev_noise_42=m['noise']['42'],errors=['mean normalized abs 8x6',0.1,'mean sign(1-2*g) mismatch 8','y=E(fast)-E(S)'],
        backend=p['sdpa'],torch=p['version']['torch'],precision=['fp32','bf16','eval','inference_mode','no graph','B4'],devices=p['topology'])
    assert read('checks/G0.json')['status']=='PASS'
    # All signature inputs are ordered arrays. Bind the exact source and external manifests by their bytes.
    uid=sig(['R12A-v1',model,spec['sha256'],spec['index'],spec['views_sha256'],spec['G0_sha256'],spec['R11_manifest_sha256'],
             [[k,v] for k,v in sorted(entry.items())],[[k,v] for k,v in sorted(core.items())],spec['noise'],spec['errors'],spec['dimensions'],spec['taps']])
    spec.update(version=model+'-'+uid[:20],signature=uid)
    save(OUT/'plans'/spec['version']/'manifest.json',spec)
    return spec
def get_spec(version):
    spec=read(OUT/f'plans/{version}/manifest.json')
    assert spec['version']==version
    for f,h in spec['src'].items():assert digest(OUT/f)==h,f
    assert digest(MAN)==spec['R11_manifest_sha256']
    return spec
def select_batches():
    import pyarrow.parquet as pq
    import numpy as np
    w=pq.read_table('plans/windows.parquet',columns=['suite','task_id','split','batch','slot','row']).to_pylist()
    groups={}
    for r in w:
        k=(r['suite'],r['task_id'],r['split'])
        if k not in groups and r['slot']==0:groups[k]=(r['split'],r['batch'],4)
    assert len(groups)==80
    b=unpack('plans/batches.npz')
    plan=[list(v) for k,v in sorted(groups.items())]
    assert all(np.all(b[s][i]>=0) for s,i,n in plan)
    plan.extend([['train',0,3],['dev',0,1]])
    return plan
if __name__=='__main__':
    s=state11()
    print(s)
    if 'stop' not in s and 'pending' not in s:
        v=version(s['model'])
        save('plans/gate_batches.json',select_batches())
        print(v['version'])
