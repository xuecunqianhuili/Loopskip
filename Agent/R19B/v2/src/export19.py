"""One endpoint per domain. CPU FP32 merge and independent offline action readback."""
import os
if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
if not __debug__:
    raise RuntimeError('offline verification requires assertions')

from state19 import *
import gates13
import shlex

w=D/'weights'
out=w/'F3ep_merged.pt'
stats=w/'dataset_stats.json'
config=w/'config.json'
manifest=w/'manifest.json'
reference=C/'canonical_trace.pt'
vae=e.WAN/'Wan2.1_VAE.pth'
dev=torch.device('cpu')


def verify_snapshot(p,target):
    assert p['step']==target and p['file']==f'update_{target:06}.pt'
    ema_path=CK/f'ema_{target:06}.pt'
    snap=load_pointer(p)
    from flex19 import validate_layout
    validate_layout(snap)
    ema=checked(ema_path,True)
    assert ema['step']==target and hashstate(ema['ema'])==hashstate(snap['ema'])
    assert ema['signature']==sig(snap['contract']) and ema['sha256']==p['sha256']
    if 'ema_sha256' in p:
        assert p['ema']==ema_path.name and sha(ema_path)==p['ema_sha256']
    return ema


def milestones(n):
    """Verify the original, immutable checkpoint and EMA at every reached milestone."""
    assert MILESTONES==[(k*CFG['windows']+GB-1)//GB for k in (1,2,3)] and GB==128
    assert MILESTONES[-1]==END and SWITCH<=n<=END
    saved=[]
    for i,target in enumerate(MILESTONES,1):
        if target>n:
            break
        p=read(CK/f'epoch_{i}.json')
        assert p['ema_sha256'] and p['ema']==f'ema_{target:06}.pt'
        ema=verify_snapshot(p,target)
        probe=read(C/f'probe_{target:06}.json')
        assert probe['training_only'] and probe['step']==target and probe['batch']==PROBE
        assert probe['n']==GB and probe['n_future']==int(pk.windows()[pk.packet_positions(PROBE)]['future'].sum())
        assert all(math.isfinite(v) for v in probe.values() if isinstance(v,float))
        assert min(probe[k] for k in ('g_main','g_future','g_head'))>0
        saved.append((p,ema))
    return saved


def endpoint():
    assert done()==END and read(C/'contract.json')==contract()
    saved=milestones(END)
    assert len(saved)==3
    p,ema=saved[-1]
    assert read(CK/'latest.json')=={k:p[k] for k in ('file','sha256','step','state')}
    return ema


def training_config():
    cfg=read(D/'config.json')
    assert cfg['contract']==contract() and cfg['permanent']==MILESTONES
    assert cfg['base']['sha256']==SW['policy'] and cfg['stats']['sha256']==SW['stats']
    assert cfg['domain']==BENCH and cfg['batch']==GB
    assert (cfg['H'],cfg['E'],cfg['Kv'],cfg['Ka'])==(32,CFG['E'],4,4)
    assert cfg['rank']==cfg['alpha']==32 and len(set(cfg['trainable_matrices']))==24
    return cfg


def merge():
    verify_source()
    ema=endpoint()
    assert out.resolve().parent==stats.resolve().parent==config.resolve().parent==w==w.resolve() and w.is_relative_to(B)
    w.mkdir(exist_ok=True)
    write(config,training_config(),True)
    assert sha(config)==sha(D/'config.json')
    # Scope the legacy publisher's location guard to this one v2 domain.
    old_root=e.policy.SHARED
    try:
        e.policy.SHARED=D/'src'
        report=e.policy.merge(BENCH,ema['ema'],out)
    finally:
        e.policy.SHARED=old_root
    assert report['source_sha256']==SW['policy'] and report['sha256']!=SW['F10850']
    assert report['status']=='PASS' and len(report['changed'])==24
    if not stats.exists():
        tmp=w/f'.stats.{os.getpid()}.{time.time_ns()}'
        with tmp.open('xb') as fh:
            fh.write((e.WEIGHTS/'dataset_stats.json').read_bytes())
            fh.flush()
            os.fsync(fh.fileno())
        assert sha(tmp)==SW['stats']
        os.replace(tmp,stats)
        flushdir(w)
    assert sha(stats)==SW['stats']==report['stats_sha256']
    write(C/'matrices.json',report,True)
    print(BENCH,'merged',out,report['sha256'],flush=True)


def offline_inputs():
    # The signed calibration packet is part of the retained R13B prefix. Never load future labels into the model.
    path=SOURCE/'cache/visual'/SW['signature']/f'{PROBE:06}.pt'
    old=checked(path)
    pos=pk.packet_positions(PROBE)
    assert PROBE<SWITCH and old['signature']==SW['signature'] and np.array_equal(old['positions'].numpy(),pos)
    assert old['control_key']==sig([BENCH,SW['signature'],PROBE,pos.tolist(),__import__('frames13').REGIONS])
    ids=pk.promptmap()[pos]
    assert np.array_equal(ids,old['prompt_id'])
    windows=pk.windows()[pos]
    selected=gates13.sample_sub(dict(index=torch.arange(GB),sc=torch.tensor(windows['sc'].copy()),
                                    future_mask=torch.tensor(windows['future'].copy())))['index']
    ctx,mask=text.features(ids[selected.numpy()])
    norm=e.policy.load_normalizers(stats,e.policy.MODES[BENCH])
    batch=dict(context=ctx,context_mask=mask,proprio=norm['state'].forward(old['state'][selected]),
               first_frame_latents=old['first_frame_latents'][selected])
    assert len(ctx)==4 and all(torch.isfinite(v).all() for v in batch.values())
    return batch,dict(batch_zero_based=PROBE,positions=pos[selected.numpy()].tolist(),visual_sha256=sha(path),
                      windows_sha256=CFG['sha256']['windows.npy'],input_sha=hashstate(batch))


def identity():
    assert done()==END and read(C/'contract.json')==contract()
    assert read(config)==training_config() and sha(config)==sha(D/'config.json')
    report=read(C/'matrices.json')
    assert report['status']=='PASS' and report['bench']==BENCH and report['source_sha256']==SW['policy']
    assert sha(stats)==sha(e.WEIGHTS/'dataset_stats.json')==report['stats_sha256']==SW['stats']
    assert sha(out)==report['sha256'] and len(report['changed'])==24
    assert sha(vae)==(e.A/'review/wan.sha256').read_text().split()[0]
    return dict(bench=BENCH,step=END,sha256=report['sha256'],stats_sha256=SW['stats'],dtype='FP32 CPU',
        checkpoint=read(CK/'latest.json')['sha256'],ema_sha256=read(CK/'epoch_3.json')['ema_sha256'],
        matrices=sha(C/'matrices.json'),config_sha256=sha(config),N=2,K=4,H=32,E=CFG['E'],seed=42,
        model_code_sha256=sha(e.policy.__file__),export_code_sha256=sha(__file__),
        official=SW['contract']['contract']['official'],vae_sha256=(e.A/'review/wan.sha256').read_text().split()[0])


def compare():
    meta=identity()
    ema=endpoint()
    assert e.policy.verify_merge(BENCH,ema['ema'],out)==read(C/'matrices.json')
    batch,inp=offline_inputs()
    # The verified payload is the canonical FP32 E + EMA(B) @ EMA(A) for each physical matrix.
    state=torch.load(out,map_location='cpu',mmap=True,weights_only=False)
    model=e.policy.Native(BENCH,state).eval()
    values=e.policy.deployment(model,batch,2)
    digest=e.policy.hashes(values)
    assert digest['noise']==read(C/'switch_action.json')['noise_sha']
    rec=publish(reference,values)
    write(C/'comparison.json',dict(**meta,**inp,status='PASS',pid=os.getpid(),reference_sha256=rec['sha256'],
          deployment={'2':dict(merged=digest)}))
    print(BENCH,'canonical forward',digest['physical'],flush=True)


def load_command():
    return shlex.join(['bash','-c',f'source {shlex.quote(str(B/"env.sh"))} {BENCH} && "$PY" -B src/export19.py load'])


def load_native(save):
    meta=identity()
    cmp=read(C/'comparison.json')
    assert cmp['status']=='PASS' and all(cmp[k]==v for k,v in meta.items())
    if save:
        assert cmp['pid']!=os.getpid()
    batch,inp=offline_inputs()
    assert all(cmp[k]==v for k,v in inp.items()) and cmp['reference_sha256']==sha(reference)
    ref=checked(reference,True)
    assert e.policy.hashes(ref)==cmp['deployment']['2']['merged']
    model,_=e.policy.elastic.load_elastic(out,vae,device=dev)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not any(isinstance(m,e.policy.LoRA) for m in model.modules())
    values=e.policy.deployment(model,batch,2)
    got=e.policy.hashes(values)
    assert values.keys()==ref.keys()
    errors={k:(v.double()-ref[k].double()).abs().max().item() for k,v in values.items()}
    # Check the upstream rollout itself and the packaged statistics in addition to the per-step trace.
    action=model.rollout(e.policy.observations(batch,BENCH),(4,4),values['noise'])
    norm=e.policy.load_normalizers(stats,e.policy.MODES[BENCH])
    physical=norm['action'].backward(action.float())
    errors['native_action']=(action.double()-ref['action_1'].double()).abs().max().item()
    errors['native_physical']=(physical.double()-ref['physical'].double()).abs().max().item()
    print(BENCH,'offline max absolute errors',canonical(errors),flush=True)
    assert got==cmp['deployment']['2']['merged'] and max(errors.values())==0
    for name,value in values.items():
        e.policy.exact(value,ref[name],name)
    e.policy.exact(action,ref['action_1'],'official rollout')
    e.policy.exact(physical,ref['physical'],'exported normalizer')
    if save:
        record=dict(**meta,**inp,status='PASS',pid=os.getpid(),comparison_pid=cmp['pid'],
            comparison=sha(C/'comparison.json'),reference_sha256=sha(reference),traces={'2':got},
            threshold=0,max_abs_error=max(errors.values()),action_max_abs_error=errors['native_physical'],
            errors=errors,criterion='All finite. Every intermediate and final action tensor byte-equal to canonical FP32.',
            load_command=load_command(),time=stamp())
        write(C/'merge.json',record,True)
    return got


def package(record):
    return dict(status='PASS',bench=BENCH,step=END,weights=out.name,sha256=record['sha256'],
        config=config.name,config_sha256=record['config_sha256'],Kv=4,Ka=4,rank=32,alpha=32,seed=42,merged_physical_matrices=24,
        stats=stats.name,stats_sha256=record['stats_sha256'],ema_sha256=record['ema_sha256'],
        base_sha256=SW['policy'],checkpoint=record['checkpoint'],official=record['official'],
        loader='loopedwam.models.elastic.load_elastic',vae_path=str(vae),vae_sha256=record['vae_sha256'],
        load_command=load_command(),verification_sha256=sha(C/'merge.json'),offline_verification=True,
        N=2,K=4,H=32,E=CFG['E'],dtype=record['dtype'],max_abs_error=record['max_abs_error'])


def validate_export():
    m=read(C/'merge.json')
    assert m['status']=='PASS' and all(m[k]==v for k,v in identity().items())
    assert m['threshold']==m['max_abs_error']==m['action_max_abs_error']==max(m['errors'].values())==0
    assert m['comparison']==sha(C/'comparison.json') and m['reference_sha256']==sha(reference)
    cmp=read(C/'comparison.json')
    assert m['comparison_pid']==cmp['pid']!=m['pid'] and m['input_sha']==cmp['input_sha']
    assert m['traces']['2']==cmp['deployment']['2']['merged']==e.policy.hashes(checked(reference,True))
    assert m['traces']['2']['noise']==read(C/'switch_action.json')['noise_sha']
    assert e.policy.verify_merge(BENCH,endpoint()['ema'],out)==read(C/'matrices.json')
    assert read(manifest)==package(m)
    return m


def main(mode):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    if mode=='load':
        assert load_native(False)==read(C/'merge.json')['traces']['2']
    elif mode=='compare':
        assert not (C/'merge.json').exists()
        compare()
    elif mode=='clean':
        load_native(True)
    elif mode in ('merge','reload'):
        with locked(R/'export.lock',False):
            if mode=='merge':
                merge()
            else:
                if not (C/'merge.json').exists():
                    for stage in ('compare','clean'):
                        subprocess.run([sys.executable,'-B',__file__,stage],check=True)
                write(manifest,package(read(C/'merge.json')),True)
                validate_export()
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1])
