"""Verify the actual frame prompts, target coordinates and masks against LoopedWAM's Windows.fields."""
from __future__ import annotations
import collections,hashlib,json,sys,subprocess
import numpy as np
from twin_index import OUT,SRC,REPO,REV,OFF,INFO,SIM,TASKS,sha,put
from domain_data import Dataset
sys.path.insert(0,str(OFF/'src'))
import torch
from loopedwam.data.windows import Windows,VIDEO_OFFSETS
from loopedwam.data.normalizer import MODES,load_normalizers
from loopedwam.data.text import DEFAULT_PROMPT

REF_STATS=REPO/'Agent/R13A/weights/robotwin50/LoopedWAM-E/dataset_stats.json'
TRAIN_STATS=SRC.parent/'dataset_stats.json'

def code(path):
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def full_prompts(ds):
    ep_count=0;frames=0;total=0
    for line in (SRC/'meta/episodes.jsonl').open():
        row=json.loads(line);e=row['episode_index'];n=row['length'];start=int(ds.starts[e])
        assert e==ep_count and n==ds.lengths[e]
        allowed={DEFAULT_PROMPT.format(task=s) for s in row['tasks']}
        actual={ds.prompts[i] for i in np.unique(ds.prompt_id[start:start+n])}
        assert actual<=allowed,(e,len(actual-allowed))
        ep_count+=1;frames+=n;total+=len(actual)
    assert ep_count==len(ds.lengths) and frames==len(ds)
    return dict(episodes=ep_count,frames=frames,unique_per_episode_summed=total)
def fields(ds,normalizers):
    # Read-only private mappings. Only the original text embedding lookup is replaced by identity.
    ref=Windows.__new__(Windows)
    ref.actions=torch.from_numpy(np.load(OUT/'data/action.npy',mmap_mode='c'))
    ref.states=torch.from_numpy(np.load(OUT/'data/state.npy',mmap_mode='c'))
    ref.prompt_id=ds.prompt_id;ref.prompts=ds.prompts
    ref.ep_start=np.repeat(ds.starts,ds.lengths)
    ref.ep_end=np.repeat(ds.starts+ds.lengths,ds.lengths)
    ref.normalizer=load_normalizers(TRAIN_STATS,MODES['robotwin']);ref.benchmark='robotwin'
    ref.text=lambda prompt:(prompt,None)
    h=hashlib.sha256(); count=0;valid=0;tail=0
    for p in sorted((OUT/'checks/g0_cells').glob('*.json')):
        row=json.loads(p.read_text())
        for r in row['tested']:
            e=r['ep'];t=r['t'];length=int(ds.lengths[e]);i=int(ds.starts[e]+t)
            assert i==r['index']
            actual=ref.fields(i)
            a=ds.actions[np.minimum(i+np.arange(32),int(ds.starts[e])+length-1)]
            s=ds.states[i].copy()
            assert digest(a)==r['action'] and digest(s)==r['state']
            assert torch.equal(actual['action'],normalizers['action'].forward(torch.from_numpy(a)))
            assert torch.equal(actual['proprio'],normalizers['state'].forward(torch.from_numpy(s)))
            assert actual['context']==ds.prompts[r['prompt']]
            assert np.array_equal(actual['action_is_pad'].numpy(),np.arange(32)>=r['command_valid'])
            assert bool(actual['image_is_pad'][VIDEO_OFFSETS.index(24)])==(r['future_t'] is None)
            assert (r['future_t']==t+24)==(t+24<length)
            for k in ['action','proprio','action_is_pad','image_is_pad']:h.update(actual[k].numpy())
            count+=1;valid+=int(r['future_t'] is not None);tail+=int(r['command_valid']<32)
    assert count==1500 and valid==900
    return dict(windows=count,padded_action_windows=tail,valid_future=valid,sha256=h.hexdigest())
def measure(ds,kind,norm):
    a=ds.states if kind=='state' else ds.actions
    counts=torch.zeros(14,dtype=torch.int64); interior=np.zeros(2,np.int64);max_delta=0.
    for pos in range(0,len(a),65536):
        x=torch.from_numpy(a[pos:pos+65536].copy())
        linear=x*norm.scale+norm.offset
        clamped=norm.forward(x)
        assert torch.equal(linear.clamp(-5,5),clamped) and torch.isfinite(clamped).all()
        clipped=(linear!=clamped)
        counts+=clipped.sum(dim=0)
        err=(norm.backward(clamped)-x).abs().masked_fill(clipped,0)
        max_delta=max(max_delta,float(err.max()))
        g=a[pos:pos+65536,[6,13]]
        assert np.min(g)>=0.0 and np.max(g)<=1.0
        interior+=((g>0)&(g<1)).sum(0)
    return dict(clip_count_by_dimension=counts.tolist(),unclipped_roundtrip_max_abs=max_delta,
                gripper_continuous_interior=interior.tolist(),scale=norm.scale.tolist(),offset=norm.offset.tolist())
def main():
    torch.set_num_threads(1)
    paths=[TRAIN_STATS,REF_STATS,SRC.parent/'README.md',SIM/'envs/_base_task.py',SIM/'envs/robot/robot.py',
           OFF/'scripts/prepare_data.py',OFF/'scripts/precompute_latents.py',OFF/'src/loopedwam/policy.py',
           OFF/'src/loopedwam/data/windows.py',OFF/'src/loopedwam/data/normalizer.py',OFF/'src/loopedwam/data/text.py',
           OFF/'experiments/robotwin/loopedwam_policy/deploy_policy.py',OUT/'checks/g0_data.json',OUT/'src/twin_coordinates.py']
    commits={'loopedwam':code(OFF),'robotwin':code(SIM),'fastwam':code(REPO.parent/'FastWAM')}
    assert commits['loopedwam']=='51aac2536c4857275a66f0229ad02a1351a5c341'
    assert commits['robotwin']=='bf44be51cf5717a5595ce59447f2cf5263d2aa95'
    signature=dict(files={str(p):sha(p) for p in paths},commits=commits,data=REV)
    result=OUT/'checks/g0_coordinates.json'
    if result.exists():
        old=json.loads(result.read_text());assert old['passed'] and signature==old['signature']
        print('verified',result,sha(result));return
    assert sha(TRAIN_STATS)==sha(REF_STATS)=='7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095'
    ds=Dataset()
    prompts=full_prompts(ds);print('episode prompts',prompts,flush=True)
    normalizers=load_normalizers(REF_STATS,'z-score')
    validation=fields(ds,normalizers);print('official fields',validation,flush=True)
    coordinates={k:measure(ds,k,normalizers[k]) for k in ('action','state')}
    mode=[]
    for name in ('clean','randomized'):
        counts=[int(l) for l,s in zip(ds.lengths,ds.strata) if s.endswith('/'+name)]
        mode.append(dict(mode=name,episodes=len(counts),windows=sum(counts),valid_future=sum(max(n-24,0) for n in counts),full_H32=sum(max(n-31,0) for n in counts)))
    data=dict(passed=True,signature=signature,stats_sha256=sha(TRAIN_STATS),order=INFO['features']['action']['names'][0],
              fields=validation,prompt_mapping=prompts,normalizers=coordinates,mode_counts=mode)
    put(result,data)
    print('verified',result,sha(result),mode,flush=True)
if __name__=='__main__':main()
