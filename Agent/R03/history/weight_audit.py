"""Check the archived EMA against its epoch-2 resume tensors, then verify saved Stage-2 rows.
Only numeric archive inspection. Does not instantiate a policy or evaluate any model.
"""
from hashlib import sha256
import json

import numpy as np
from archive import (HERE,ROOT,DATA,FIVE,LOOP,EMA,RESUME,REF,ROUTER,DEPTH,
                     Archive,read_json,filehash,rel)


def verify_weights():
    with Archive(EMA) as a, Archive(RESUME) as b, Archive(ROUTER) as c, Archive(REF) as d:
        ema,res,joint,official=a.meta,b.meta,c.meta,d.meta
        stage1=dict(ema['loopskip_config'])
        assert stage1.pop('identity')==ema['identity']
        assert len(stage1.pop('schedules'))==21
        assert (ema['step'],res['epoch'],res['next_micro'],res['update'])==(4340,2,0,4340)
        assert (stage1['action_horizon'],stage1['end_prefix'])==(res['action_horizon'],res['end_prefix'])==(32,10)
        assert ema['interim'] and ema['source_identity']==res['identity']
        assert ema['identity']==joint['backbone_identity']==read_json(ROUTER.parent/'labels_manifest.json')['backbone_identity']
        assert ema['action_gear_depths']==c.arr(joint['state_dict']['depths']).tolist()==DEPTH
        assert c.arr(joint['state_dict']['gears']).tolist()==list(range(7))
        assert ema['action_gear_slots'][0]==[0,2,27,29] and ema['action_gear_slots'][1]==[0,2,23,26,27,29]
        assert set(ema['action_gear_slots'][1])<=set(ema['video_fast_slots'])
        assert joint['spec']==dict(input_dim=2571,family='joint',width=256)
        assert joint['video_gate_spec']==dict(input_dim=73,width=128)
        assert (official['step'],official['action_loops'],official['video_loops'])==(21700,4,4)
        assert read_json(DATA/'dataset_stats.json')==read_json(REF.parent/'dataset_stats.json')
        dig=sha256(json.dumps([res['identity'],res['update'],stage1],sort_keys=True).encode())
        modules={}
        for group in sorted(res['ema_trainable']):
            modules[group]=len(res['ema_trainable'][group])
            assert res['ema_trainable'][group].keys()==ema['ema_trainable'][group].keys()
            for k,entry in res['ema_trainable'][group].items():
                x,y=a.arr(ema['ema_trainable'][group][k]),b.arr(entry)
                assert x.dtype==y.dtype==np.float32 and x.shape==y.shape
                assert np.array_equal(x,y) and np.isfinite(x).all()
                dig.update(x.tobytes())
        assert len(modules)==5 and dig.hexdigest()[:32]==ema['identity']
        cfg=joint['config']
        assert (cfg['checkpoint'],cfg['action_horizon'],cfg['exec_prefix'])==(str(EMA),32,10)
        assert (cfg['epsilon'],cfg['calibrated_epsilon'])==([.08,.16],[.096641,.193283])
        training=list(map(json.loads,(ROUTER.parent/'joint_train.jsonl').read_text().splitlines()))
        best=min(training,key=lambda m:m['valid']['reg_loss']+0.5*m['valid']['ce_loss'])
        assert best==joint['metrics'] and best['epoch']==10
        return dict(ema_identity=ema['identity'],source_identity=ema['source_identity'],
                    digest_full=dig.hexdigest(),ema_modules_verified=modules,
                    training_state=ema['training_state'],stage1=stage1,action_slots=ema['action_gear_slots'],
                    video_fast_slots=ema['video_fast_slots'],joint_config=cfg,joint_saved_epoch=best,
                    official_step=official['step'], normalization_stats_value_equal=True)


def check_rows(stats):
    cfg=stats['joint_config']
    labels=read_json(ROUTER.parent/'labels_manifest.json')
    with np.load(DATA/'windows.npz') as f:
        start=f['episode_starts']
        leng=f['episode_lengths']
        states=f['states']
        prompts=f['prompt_id'][start]
    rng=np.random.default_rng(cfg['seed'])
    v=[]
    for name in np.unique(prompts):
        group=np.flatnonzero(prompts==name)
        if len(group)>=2:
            v.extend(rng.choice(group,size=max(1,len(group)//10),replace=False).tolist())
    assert sorted(v)==labels['validation_episodes']
    is_val=np.repeat(np.isin(np.arange(len(start)),v),leng)
    split_ids=[rng.choice(np.flatnonzero(is_val==is_valid),size=n,replace=False)
               for is_valid,n in ((False,24000),(True,3000))]
    stats_state=read_json(DATA/'dataset_stats.json')['state']['default']
    lower,upper=[np.asarray(stats_state['global_'+s],dtype='f4') for s in ('min','max')]
    scale=2./(upper-lower)
    offset=-1.-scale*lower
    norm=np.clip(states*scale+offset,-5,5)
    grip=states[:,-2:]
    prev=np.maximum(np.arange(len(grip))-1,np.repeat(start,leng))
    contact=np.sqrt(np.sum((grip-grip[prev])**2,axis=1))
    summary={}
    for split,idx in zip(('train','valid'),split_ids):
        parts=[]
        for i in range(0,len(idx),32):
            chunk=idx[i:i+32]
            n=cfg['steps_list'][(i//32)%3]
            parts.extend([np.column_stack((chunk,np.full(len(chunk),1-j/n),np.full(len(chunk),1/n))) for j in range(n)])
        anchors=np.concatenate(parts,axis=0)
        sums=dict(shards=len(labels['files'][split]),windows=len(idx),n_episodes=len(np.unique(np.searchsorted(start,idx,'right')-1)),
                  rows=len(anchors),max_tau_abs=0.,max_d_abs=0.,max_norm_abs=0.,max_contact_abs=0.)
        off=0
        results=[]
        for name in labels['files'][split]:
            with Archive(ROUTER.parent/'shards'/name) as z:
                joint=z.arr('joint')
                st=z.arr('state')
                vg=z.arr('video_gate')
                tau=z.arr('tau')
                steps=z.arr('step_d')
                contacts=z.arr('contact')
                errors=z.arr('errors')
                assert all(np.isfinite(x).all() for x in (joint,st,vg,tau,steps,contacts,errors))
                assert np.all(errors>=0) and np.all(errors[:,-1]==0)
                assert np.all(joint[:,1024:-3]==st[:,:-1])
                assert np.all(joint[:,-11:-3]==vg[:,-9:-1])
                assert np.all(joint[:,-3:]==np.column_stack((tau,steps,contacts)))
                assert np.all(st[:,-1]==contacts) and np.all(vg[:,-1]==contacts)
                target=anchors[off:off+len(tau)]
                rows=target[:,0].astype(int)
                for key, x, y in [('tau',tau,target[:,1]),('d',steps,target[:,2]),
                                  ('norm',joint[:,-11:-3],norm[rows]),('contact',contacts,contact[rows])]:
                    err=float(np.max(np.abs(x-y)))
                    sums['max_'+key+'_abs']=max(sums['max_'+key+'_abs'],err)
                off+=len(tau)
                penalized=errors*(1+cfg['contact_weight']*contacts[:,None])
                def gears(eps):
                    return (penalized<=(eps[0]+tau*(eps[1]-eps[0]))[:,None]).argmax(1)
                results.append(np.column_stack((tau,steps,contacts,gears(cfg['epsilon']),gears(cfg['calibrated_epsilon']),penalized[:,0])))
        assert off==len(anchors)==stats['joint_saved_epoch'][split]['samples']
        assert max(sums[k] for k in sums if k.startswith('max_'))<1e-6
        tau,d,contact_value,balanced,calibrated,g0=np.concatenate(results).T
        def hist(x):
            return np.bincount(x.astype(int),minlength=7).tolist()
        assert hist(calibrated)==stats['joint_saved_epoch'][split]['oracle_gear_histogram']
        sums.update(calibrated_oracle_hist=hist(calibrated),balanced_oracle_hist=hist(balanced),
                    n2={str(t):dict(n=int(np.sum((tau==t)&(d==.5))),balanced_oracle_hist=hist(balanced[(tau==t)&(d==.5)]),
                                    calibrated_oracle_hist=hist(calibrated[(tau==t)&(d==.5)]),
                                    g0_penalized_error_median=float(np.median(g0[(tau==t)&(d==.5)])))
                        for t in (1,.5)})
        summary[split]=sums
    return summary


def verify_sources():
    src=FIVE/'source/wam'
    info={p.name:filehash(p)==filehash(ROOT/'loopskip/wam'/p.name) for p in sorted(src.glob('*.py'))}
    paths=[*sorted((FIVE/'source').rglob('*.py')),*sorted((FIVE/'source').glob('*.sh')),
           *sorted((FIVE/'config').glob('*')),LOOP/'models/scheduler.py',LOOP/'models/elastic.py',
           LOOP/'data/normalizer.py',LOOP/'data/windows.py',LOOP/'policy.py',
           ROOT/'loopskip/upstream.py',ROOT/'scripts/wam_libero/harness_env.sh',
           FIVE/'runs/export.log',FIVE/'runs/evaluation.log',FIVE/'runs/joint.log',
           FIVE/'runs/controller.log',ROUTER.parent/'labels_manifest.json',ROUTER.parent/'joint_train.jsonl',
           FIVE/'outputs/joint_n2/summary.json',REF.parent/'dataset_stats.json',DATA/'dataset_stats.json',
           DATA/'windows.npz',EMA,RESUME,ROUTER,REF,Path(read_json(FIVE/'outputs/joint_n2/libero_10/task00.json')['run_config']['vae'][0])]
    hashes={rel(p):filehash(p) for p in paths}
    expected={p:sha for sha,p in (ln.split() for ln in (ROOT/'Agent/R02/raw/original05_weights.sha256').read_text().splitlines())}
    assert all(hashes[p]==v for p,v in expected.items())
    return dict(source_matches_parent=info,hashes=hashes)


def main():
    stats=verify_weights()
    stats['stage2_checked']=check_rows(stats)
    print(json.dumps(stats['stage2_checked'],indent=2))
    stats.update(verify_sources())
    return stats


if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(),indent=2))
