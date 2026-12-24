"""Content-addressed archive, training summaries and independent timer validation."""
from common import *
from evidence import file_text,record_json
import math,subprocess,csv,statistics
import numpy as np

def archives(final,verify):
    hashes={str(path):sha for path,sha in [(OFFICIAL_MODEL,OFFICIAL_SHA),(STATS,OFFICIAL_STATS_SHA)]}
    hashes.update(read(C/'cache_hashes.json'))
    cfg=read(R05/'results/C/libero_10/task00.json')['run_config']
    for name in ['checkpoint','router','dataset_stats','vae']:
        p=Path(cfg[name][0])
        if p.exists(): hashes[str(p)]=digest(p)
    for p in STORE.glob('*.pt'):
        if p.stem.endswith('_ema'): h=read(p.with_suffix('.json'))
        else:
            matches=[x for x in [read(t) for t in C.glob('*_export.json')] if x['path']==str(p)]
            if not matches and not final: continue
            h,=matches
        assert h['path']==str(p)
        hashes[str(p)]=h['sha256']
    if final:
        assert {p.name for p in STORE.glob('*.pt')}=={'P0_untied.pt','P1_ep3_ema.pt','P1_ep6_ema.pt','P2_ep3_ema.pt','P2_ep6_ema.pt','P1_ep3_merged.pt','P1_ep6_merged.pt','P2_merged.pt'}
        for p in (OUT/'training').glob('P?/restart.pt'): hashes[str(p)]=digest(p)
        for p,h in hashes.items(): assert digest(p)==h,p
    files=[OUT/'env.sh',OUT/'reproduce_commands.sh',*sorted((OUT/'src').rglob('*.py'))]
    if not final: files=[p for p in files if p.exists()]
    code={str(f.relative_to(OUT)):digest(f) for f in files}
    patches=[]
    for p in files:
        r=subprocess.run(['git','diff','--no-index','--no-ext-diff','--','/dev/null',str(p.relative_to(ROOT))],
                         capture_output=True,cwd=ROOT)
        assert r.returncode==1 and b'diff --git' in r.stdout
        patches.append(r.stdout.decode())
    file_text(OUT/'code_diff.patch',''.join(patches),verify)
    info=dict(start=read(C/'gate0.json')['repo'],code=code,assets=hashes,patch_sha256=digest(OUT/'code_diff.patch'),
              harness=COMMIT,initial_inventory='raw/before.log',artifacts_root=str(OUT))
    record_json(OUT/'manifest.json',info,verify)
    file_text(OUT/'weights.sha256',''.join(f'{h}  {p}\n' for p,h in sorted(hashes.items())),verify)
    return info

def cost(stage,final):
    here=OUT/'training'/stage
    if not (here/'model.json').exists(): assert not final;return {}
    model=read(here/'model.json')
    dry=read(C/f'{stage}_dry.json')
    curve=OUT/f'train_metrics_{stage.lower()}.csv'
    hist=list(csv.DictReader(curve.open()))
    last=hist[-1]; seen=[int(r['step']) for r in hist]
    assert seen==sorted(set(seen))
    assert all(math.isfinite(float(r['grad_norm'])) and math.isfinite(float(r['loss_fm' if stage=='P1' else 'loss_k2'])) for r in hist)
    check=read(here/'checks.json')
    assert not check['find_unused_parameters'] and check['gradient_as_bucket_view'] and check['adamw_fused'] and check['tf32']
    assert check['no_sync_microbatches']==model['config']['accum']-1
    assert dry['step']==50 and dry['minimum_free_gib']>=4 and dry['max_data_wait']<.05
    by_epoch=[]
    for epoch in range(6):
        group=[r for r in hist if epoch*PER_EPOCH<int(r['step'])<=(epoch+1)*PER_EPOCH]
        if not group: break
        avgs={k:statistics.fmean(float(r[k]) for r in group) for k in ['grad_norm','loss_fm','loss_k2','delta2_batch','beta2_mean','beta2_std','norm_B_re','norm_e2','norm_loop_lora'] if k in last}
        by_epoch.append(dict(epoch=epoch+1,logged=len(group),through_step=int(group[-1]['step']),**avgs))
    duration=read(here/'done.json') if (here/'done.json').exists() else None
    if final:
        assert duration and duration['step']==int(last['step'])==STEPS
        assert all(e*PER_EPOCH in seen for e in range(1,7)) and len(by_epoch)==6
        assert len(check['zero_B'])==(8 if stage=='P1' else 0)
        assert math.isclose(float(last['lr']),1e-6 if stage=='P1' else 2e-6)
    elapsed=duration['elapsed'] if duration else float(last['seconds'])
    return dict(stage=stage,params=model['params'],config=model['config'],started_utc=model['utc'],ended_utc=duration['ended'] if duration else None,
          through_step=int(last['step']),elapsed=elapsed,hours=elapsed/3600,gpu_hours=8*elapsed/3600,dry=dry,
          avg_sec_step=elapsed/int(last['step']),time_per_step=float(last['sec_step']),last_record_utc=last['utc'],
          logged_epoch_means=by_epoch,metrics_path=str(curve),metrics_sha256=digest(curve),completed=bool(duration),
          runtime=duration)

def timing(final):
    f=OUT/'latency_benchmark.json'
    if not f.exists():
        assert not final
        return {}
    x=read(f)
    p=x['protocol']
    assert p['warmup']==25 and p['iterations']==100 and p['cuda_graph']==False and p['amp']=='bf16' and p['weights']=='fp32'
    assert p['uuid']==read(C/'health_0.json')['visible'] and x['normalization']==OFFICIAL_STATS_SHA
    assert x['weight_sha256']=={OFFICIAL:OFFICIAL_SHA,base():read(C/'base.json')['sha256'],'P2':read(C/'P2_export.json')['sha256']}
    for batch in (1,4):
        assert set(x[f'batch{batch}'])=={'B0_N2','B0_N5','P1_N2','P1_N5','P1_N6','P2_N2','P2_N4','P2_N5'}
        for case,r in x[f'batch{batch}'].items():
            a=np.array(read(LOG/f'timing_{batch}_{case}.json'))
            assert a.shape==(100,5) and (a>0).all()
            assert abs(r['requests_per_s']-100*batch/r['wall_seconds'])<1.e-9
            assert (r['K'],r['N'])==TIMING_CASES[case][1:]
            for key,values in zip(('vae','prefill','vis','act','total','act_per_step'),list(a.T)+[a[:,3]/r['N']]):
                for name,v in zip(['mean','p50','p95','max'],[values.mean(),np.median(values),np.percentile(values,95),values.max()]):
                    assert abs(r[key+'_ms'][name]-v)<1.e-8
    return x

