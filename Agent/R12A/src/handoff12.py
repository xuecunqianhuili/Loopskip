"""Validate R11's signed lock and accepted interface. No read of rollout results."""
from base12 import *
from protocol12 import MAN,SEL,DEC,HAND,model_meta,state11
def accepted(spec):
    s=state11()
    val=R11/'checks/final_validation.json'
    if not s['handoff'] or not val.is_file() or s['stage'] not in ('COMPLETE','REVIEW_REQUIRED'):return None
    sel=locked(SEL);manifest=locked(MAN);dec=locked(DEC)
    check=read(val);h=read(HAND);model=s['model'];fast=s['routes'][1]
    assert check['status']=='PASS' and check['protocol_sha256']==manifest['protocol_sha256']
    for p in (MAN,SEL,DEC,HAND,R11/'src/paths11.py',R11/'src/inference.py',R11/'src/gates11.py',R11/'src/adapter/eval_libero.py'):
        assert digest(p)==check['provenance'][str(p.relative_to(R11))],p
    assert digest(MAN)==spec['R11_manifest_sha256']==sel['manifest_sha256']
    assert sel['decision_sha256']==digest(DEC) and dec['trigger']==sel['training'] and sel['seed']==42
    assert h['status']==sel['status']=='QUALIFIED_42'
    assert h['model']==sel['model']==spec['model']==model and h['fast']==fast==sel['fast'] and sel['slow']=='S'
    assert h['selection']==str(SEL) and h['selection_sha256']==digest(SEL)
    assert h['evidence_42']==sel['evidence']
    assert h['H']==h['E']==8 and h['Kv']==4 and h['normalization']=='native min/max'
    assert h['stats']==str(STATS) and h['stats_sha256']==digest(STATS)==STAT_SHA
    path,weight=model_meta(model)
    assert h['weight_path']==str(path)==spec['path']
    assert h['weight_sha256']==digest(path)==weight==sel['evidence'][model]['sha256']==check['weights'][model]==spec['sha256']
    assert set(h['paths'])=={'S',fast}
    for r in h['paths']:
        plan=manifest['paths'][r]
        assert h['paths'][r]==dict(**plan,path_sha256=manifest['path_sha256'][r])
        assert plan==spec['paths'][r]
    assert h['input']==dict(images=['B',3,224,448],proprio=['B',8],action=['B',8,7],camera=manifest['protocol']['camera'])
    entry=h['entry']
    assert entry['source']==str(R11/'src/paths11.py') and entry['module']=='paths11.Resident'
    assert entry['source_sha256']==digest(entry['source'])==spec['entry']['src/paths11.py']
    assert entry['slow']=="policy.act(frame, 'S')" and entry['fast']==f"policy.act(frame, '{fast}')"
    assert entry['prompts']=='DEFAULT_PROMPT.format(task=instruction)' and 'prefill' in entry['same_observation']
    assert h['feature_test']==str(R11/f'checks/gates_{model}.json')
    assert digest(h['feature_test'])==h['feature_test_sha256']==spec['R11_gate_sha256']
    assert h['feature_access']=='frame.features' and set(h['same_frame_bitwise'])>={'S',fast}
    assert h['feature_positions']==dict(video_loop_3='slot 20 after _post',video_loop_4='slot 26 after _post',
          text='ctx before proprio',text_mask='mask',proprio='context[:, -1:]')
    for k,info in read(h['feature_test'])['features'].items():
        assert h['features'][k]==dict(dtype=info['dtype'],shape=['B']+info['shape'][1:])
    assert all(f'{model}_{r}{n}' in h['performance'] for r in ['S',fast] for n in (42,43))
    assert all(Path(v).is_file() for v in h['evidence'].values())
    review=h['validation_43']['status']
    assert review in ('MISMATCH','REPRODUCED')
    return dict(status='REVIEW_REQUIRED' if review=='MISMATCH' or s['stage']=='REVIEW_REQUIRED' else 'READY',
        model=model,fast=fast,slow='S',weight_sha256=weight,entry_sha256=entry['source_sha256'],handoff=str(HAND),
        handoff_sha256=digest(HAND),selection_sha256=digest(SEL),validation_sha256=digest(val),validation_43=review,
        protocol_sha256=check['protocol_sha256'],R11_per_task_time=h['evidence']['per_task_time'])
class Drift(ValueError):
    def __init__(self,split,batch,item):
        super().__init__(f'Candidate drift at {split} {batch} {item}')
        self.split,self.batch,self.item=split,batch,item
def compare_gate(spec,routes,phase,markers,allow_partial=False):
    # Compare the on-disk candidate slices to the fresh trace from the actual locked entry.
    import numpy as np
    d=OUT/'checks'/spec['version']/phase/routes
    locations={}
    for path in markers:
        m=read(path)
        for j in range(m['first'],m['end']):locations[m['split'],j]=m
    report=[]
    for p in sorted(d.glob('g1-*.json')):
        g=read(p);s=g['split'];j=g['batch']
        if g['active']!=4:continue
        if allow_partial and (s,j) not in locations:continue
        m=locations[s,j];offset=sum(len(a['rows']) for a in m['batches'] if a['batch']<j)
        assert g['rows']==m['batches'][j-m['first']]['rows']
        buffers={};checked=0
        for item,kind,shape,digest_expected in g['data']:
            parts=item.strip('/').split('/')
            tag=parts[0]
            if tag.startswith('audit_') and s=='train':continue
            if tag in ('meta','features'):name=tag
            else:name=('audit_' if tag.startswith('audit_') else '')+('y' if tag.endswith('labels') else '')+parts[1]
            if name not in buffers:buffers[name]=unpack(OUT/m['files'][name]['path'])
            a=buffers[name][parts[-1]][offset:offset+4]
            if str(a.dtype)!=kind or list(a.shape)!=shape or sha(a.tobytes())!=digest_expected:
                raise Drift(s,j,item)
            checked+=1
        report.append(dict(split=s,batch=j,checked=checked,gate_sha256=digest(p),candidate_gpu=m['gpu'],recheck_gpu=g['gpu']))
    assert (0<len(report)<=80) if allow_partial else len(report)==80
    return report
