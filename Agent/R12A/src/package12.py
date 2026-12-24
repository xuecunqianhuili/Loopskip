from base12 import *
from router_data import smoke,X_FIELDS,WIDTHS
from statistics12 import collect,write_csv
from independent12 import verify
from shards12 import records
from handoff12 import compare_gate,accepted
import csv
def file_info(p):
    p=Path(p).resolve()
    return dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=digest(p))
def package_base(spec,fast,markers,check):
    version=spec['version']
    splits={'train':[],'dev':[]}
    rows=[]
    for p in markers:
        m=read(p);s=m['split'];f=m['files']
        assert fast in m['routes'] and m['version']==version
        x=f['features'];y=f['y'+fast]
        splits[s].append(dict(first=m['first'],end=m['end'],count=m['count'],features=x,labels=y))
        rows.append(dict(split=s,first=m['first'],end=m['end'],uuid=m['uuid'],gpu=m['gpu'],count=m['count'],
                         slow=f['S'],fast=f[fast],features=x,labels=y,noise=f['meta']))
    counts=read('plans/index.json')['counts']
    assert all(sum(t['count'] for t in splits[s])==counts[s] for s in splits)
    details={k:spec[k] for k in ('version','model','sha256','step','path','video_sha256','proprio_encoder_sha256',
        'student_action_sha256','step_condition_sha256','H','E','Kv','visual','physical_schedule','taps','masks','entry','vae',
        'text_weights_sha256','text_cache_sha256','precision','backend','torch','normalization','stats_sha256','noise','errors',
        'observation','R11_manifest_sha256','index','index_sha256','views_sha256','G0_sha256','src','signature')}
    return dict(**details,paths={r:spec['paths'][r] for r in ('S',fast)},fields=list(X_FIELDS),widths=list(WIDTHS),
            slow='S',fast=fast,label='E('+fast+')-E(S)',counts=counts,splits=splits,standardization=None,
            index_files={x:file_info(OUT/'plans'/x) for x in ['episodes.parquet','windows.parquet','ground_truth.npz','split.json','batches.npz','text.json','key_vectors.json','index.json']},
            device_map=spec['devices'],action_artifacts=rows,verified_max_abs_y=check['max_y_abs'],loader=file_info(OUT/'src/router_data.py'))
def source_list():
    return {str(p.relative_to(OUT)):digest(p) for p in sorted([*(OUT/'src').glob('*.py'),OUT/'env.sh',OUT/'reproduce_commands.sh'])}
def check_replays(spec,markers):
    validated={}
    for f in markers:
        m=read(f)
        path=OUT/'checks'/spec['version']/'initial'/m['routes']
        k=f"{m['routes']}/{m['gpu']}"
        if k in validated:continue
        p=path/f"replay-{m['gpu']}.json"
        r=read(p)
        for g in ('G1','G2','G3'):assert read(path/f'{g}.json')['status']=='PASS'
        assert r['status']=='PASS' and r['reference_sha256']==digest(path/'G3.json') and r['backend']==spec['backend'] and r['uuid']==m['uuid']
        validated[k]=dict(replay=digest(p),gates=[digest(path/f'{g}.json') for g in ('G1','G2','G3')])
    return validated
def build(spec,routes):
    markers=records(spec['version'])
    verified=verify(spec,routes,True,markers)
    replays=check_replays(spec,markers)
    src=source_list()
    tag=sig([spec['signature'],routes,verified['evidence'],[[k,v] for k,v in sorted(src.items())]])[:16]
    base=OUT/'results/candidates'/spec['version']/tag
    gate=OUT/'checks'/spec['version']/'initial'/routes/'G1.json'
    if gate.exists():
        save(base/'g1_replay.json',compare_gate(spec,routes,'initial',markers))
    timing,per=collect(spec,routes,markers)
    save(base/'independent.json',verified)
    save(base/'sources.json',src)
    index={}
    for r in routes[1:]:
        d=base/r
        rows,metrics=per[r]
        write_csv(d/'results/per_task.csv',rows)
        save(d/'results/metrics.json',metrics)
        save(d/'results/timing.json',timing)
        audits=[]
        for path in markers:
            m=read(path)
            if m['split']=='dev':
                audits.append(dict(first=m['first'],end=m['end'],gpu=m['gpu'],files={k:m['files'][k] for k in ('audit_S','audit_'+r,'audit_y'+r)}))
        save(d/'audit42/manifest.json',dict(seed=42,noise_sha256=spec['dev_noise_42'],shards=audits,records=verified['counts']['audit42']))
        m=package_base(spec,r,markers,verified)
        m.update(status='CANDIDATE',per_task=file_info(d/'results/per_task.csv'),statistics=file_info(d/'results/metrics.json'),
                 timing=file_info(d/'results/timing.json'),replays=replays,source_code=file_info(base/'sources.json'))
        save(d/'manifest.json',m)
        from resultscheck12 import reconcile
        save(d/'results/table_check.json',reconcile(d/'manifest.json'))
        result=smoke(d/'manifest.json')
        save(d/'results/loader_check.json',result)
        index[r]=dict(manifest=file_info(d/'manifest.json'),audit=file_info(d/'audit42/manifest.json'),table_check=file_info(d/'results/table_check.json'),loader=file_info(d/'results/loader_check.json'))
    summary=dict(status='CANDIDATES_VERIFIED',version=spec['version'],model=spec['model'],weight_sha256=spec['sha256'],
                 cases=index,validation=file_info(base/'independent.json'),timing=timing)
    save(base/'index.json',summary)
    return base/'index.json'
def release(spec,summary,lock_record,phase):
    fast=lock_record['fast'];routes='S'+fast
    d=OUT/'results/locked'/lock_record['handoff_sha256']
    markers=records(spec['version'])
    fresh=accepted(spec)
    assert fresh==lock_record
    info=read(summary)['cases'][fast]
    candidate=read(OUT/info['manifest']['path'])
    assert digest(OUT/info['manifest']['path'])==info['manifest']['sha256']
    compare=compare_gate(spec,routes,phase,markers)
    save(d/'final_replay.json',compare)
    result=verify(spec,routes,True,markers)
    save(d/'independent.json',result)
    # Only one policy and one Fast path are referenced by the release.
    m=package_base(spec,fast,markers,result)
    for k in ('per_task','statistics','timing'):
        source=OUT/candidate[k]['path']
        assert digest(source)==candidate[k]['sha256']
        dest=d/'results'/source.name
        if k=='timing':
            timing=read(source)
            timing['batch_ms']={q:v for q,v in timing['batch_ms'].items() if q in ('main_s','input_s','visual_s','request_s','S_s',fast+'_s')}
            save(dest,timing)
        else:put(dest,source.read_bytes())
        m[k]=file_info(dest)
    out=lock_record['status']
    m.update(status=out,lock=lock_record,final_replay=file_info(d/'final_replay.json'),independent=file_info(d/'independent.json'),source_code=source_list())
    assert set(m['paths'])=={'S',fast}
    save(d/'manifest.json',m)
    staged=smoke(staged=m)
    assert staged==read(OUT/info['loader']['path'])
    save(d/'loader_check.json',staged)
    index=dict(status=out,version=m['version'],model=spec['model'],fast=fast,slow='S',weight_sha256=spec['sha256'],
               fields=list(X_FIELDS),widths=list(WIDTHS),counts=m['counts'],manifest=file_info(d/'manifest.json'),
               splits=m['splits'],label=m['label'],per_task=m['per_task'],statistics=m['statistics'],loader=m['loader'])
    if out=='READY':
        assert accepted(spec)==lock_record
        put(OUT/'results/per_task.csv',(d/'results/per_task.csv').read_bytes())
        save(OUT/'results/router_dataset.json',index)
        assert smoke()==staged
    else:
        save(OUT/'results/review_required.json',index)
    return d/'manifest.json'
