"""Independent CLI audit and candidate-only smoke tests without any GPU use."""
from base12 import *
from router_data import smoke,_load,X_FIELDS,WIDTHS
def active():
    from protocol12 import get_spec
    s=read('STATUS.json')
    return get_spec(s['current_version']),s.get('routes','SAB')
def summary_from_status():
    s=read('STATUS.json')
    ref=s.get('summary')
    if ref:
        p=OUT/ref['path']
        assert digest(p)==ref['sha256']
        return read(p)
def selftest(snapshot=None):
    if (OUT/'results/router_dataset.json').exists():return dict(status='READY',loader=smoke())
    summary=summary_from_status()
    if summary:
        result={}
        for r,case in summary['cases'].items():
            p=OUT/case['manifest']['path']
            assert digest(p)==case['manifest']['sha256']
            result[r]=smoke(p)
            assert result[r]==read(OUT/case['loader']['path'])
        return dict(status=read('STATUS.json')['stage'],candidate_loaders=result)
    from shards12 import records
    spec,routes=active()
    blobs=[read(p) for p in (snapshot if snapshot is not None else records(spec['version']))]
    result={}
    for r in routes[1:]:
        splits={s:[dict(first=m['first'],end=m['end'],features=m['files']['features'],labels=m['files']['y'+r],count=m['count']) for m in blobs if m['split']==s and r in m['routes']] for s in ('train','dev')}
        counts={s:sum(b['count'] for b in v) for s,v in splits.items()}
        data=dict(fields=X_FIELDS,widths=WIDTHS,slow='S',fast=r,version=spec['version'],counts=counts,splits=splits)
        result[r]={s:sum(len(y) for X,y in _load(s,data)) for s in splits}
    return dict(status='PARTIAL_ONLY',loaded=result,columns=sum(WIDTHS))
def independent():
    from protocol12 import get_spec
    from independent12 import verify,critical_index
    from handoff12 import accepted,compare_gate
    from package12 import check_replays
    from shards12 import records
    summary=summary_from_status()
    release=read(OUT/'results/router_dataset.json',{})
    if release:routes='S'+release['fast'];spec=get_spec(release['version'])
    elif summary:routes='S'+''.join(sorted(summary['cases']));spec=get_spec(summary['version'])
    else:spec,routes=active()
    markers=records(spec['version'])
    assert digest(spec['path'])==spec['sha256'] and digest(VAE)==spec['vae']
    assert digest('checks/G0.json')==spec['G0_sha256'] and digest('cache/views/ready.json')==spec['views_sha256']
    for p,h in spec['entry'].items():assert digest(R11/p)==h,p
    assert markers
    complete=sum(read(p)['count'] for p in markers)==read('plans/index.json')['windows']
    result=verify(spec,routes,complete,markers)
    replay=check_replays(spec,markers)
    if summary:
        check=summary['validation']
        assert digest(OUT/check['path'])==check['sha256']
        assert result['evidence']==read(OUT/check['path'])['evidence']
        for r,case in summary['cases'].items():
            for ref in case.values():assert digest(OUT/ref['path'])==ref['sha256']
            m=read(OUT/case['manifest']['path'])
            for k in ['per_task','statistics','timing','loader','source_code']:assert digest(OUT/m[k]['path'])==m[k]['sha256']
            assert set(m['paths'])=={'S',r}
    if release:
        final=read(OUT/release['manifest']['path'])
        evidence=accepted(spec)
        assert final['lock']==evidence and evidence['status']=='READY'
        assert set(final['paths'])=={'S',final['fast']} and final['fast']==evidence['fast']
        assert release['splits']==final['splits']
        assert compare_gate(spec,routes,'locked-'+evidence['handoff_sha256'][:16],markers)==read(OUT/final['final_replay']['path'])
        for k in ('per_task','statistics','timing','loader','independent','final_replay'):assert digest(OUT/final[k]['path'])==final[k]['sha256']
    result.update(loader_check=selftest(markers),replays=replay)
    target=OUT/'checks'/spec['version']/'verification'/f"{routes}-{result['keys']}-{sig([result['source_sha256'],result['evidence'],result['loader_check']['status']])[:16]}.json"
    save(target,result)
    print('PASS' if complete else 'PARTIAL PASS',target)
    return result['loader_check']
if __name__=='__main__':
    import sys
    print(json.dumps(independent() if sys.argv[1]=='verify' else selftest(),indent=2))
