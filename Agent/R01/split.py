"""Rebuild a trajectory-disjoint, switch-stratified diagnostic sample. No model calls.

From the repository: source Agent/R01/env.sh && python ../split.py
Existing records are verified, never overwritten.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from loopskip.wam.train import Windows, LatentCache, make_batch
from loopedwam.data.plans import elastic_batches

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIST = ROOT / 'experiments/2026-12-15/03-layer-skip'
DATA = ROOT / 'data/prepared/libero'
ST2 = ROOT / 'outputs/wam_libero/h8_e8_stage2_routers'
SEED = 151201

def load(p):
    return json.loads(p.read_text())

def write_once(p, text):
    if p.exists():
        assert text == p.read_text(), f'{p} already exists and differs'
    else:
        with p.open('x') as f:
            f.write(text)

def stage1(w):
    cfg = yaml.safe_load((ROOT / 'results/libero/training_logs/h8_e8_stage1_wam_skip.yaml').read_text())
    end = json.loads((ROOT / cfg['output'] / 'metrics.jsonl').read_text().splitlines()[-1])
    assert end['update'] == end['of'] == cfg['epochs']*((len(w)+cfg['global_batch']-1)//cfg['global_batch'])
    assert cfg['seed']==42 and cfg['epochs']==end['epoch']==10 and cfg['action_horizon']==8
    # Each epoch uses a single global permutation. world=1 reconstructs its union across ranks.
    for epoch in range(cfg['epochs']):
        order = np.concatenate(list(elastic_batches(len(w),cfg['microbatch'],1,0,cfg['seed'],epoch)))
        assert np.all(np.bincount(order[order >= 0],minlength=len(w))==1)
    return end['update']

def stage2(w):
    m = load(ST2 / 'labels_manifest.json')
    cfg = m['extract_config']
    assert m == load(ROOT / 'results/libero/oracle_and_router_fit/h8_e8_labels_manifest.json')
    assert cfg['action_horizon']==cfg['exec_prefix']==8
    rng = np.random.default_rng(cfg['seed'])
    pid = w.prompt_id[w.episode_starts]
    val = set()
    for t in np.unique(pid):
        group = np.flatnonzero(pid==t)
        val.update(rng.choice(group,max(1,len(group)//10),replace=False).tolist())
    assert sorted(val)==m['validation_episodes']
    is_val = np.isin(w.episode_of,list(val))
    idx = {}
    state = w.normalizer['state'].forward(w.states)
    n,s = cfg['batch_size'],cfg['shard_batches']
    for key,pool,nmax in [('train',~is_val,cfg['max_train_windows']),('valid',is_val,cfg['max_val_windows'])]:
        ids = rng.choice(np.flatnonzero(pool), nmax, replace=False)
        idx[key]=ids
        # Verify every reconstructed position on disk: shards store no source indices,
        # but repeat normalized proprio per denoising step, in minibatch order.
        rows = []
        for j,f in enumerate(m['files'][key]):
            d = torch.load(ST2/'shards'/f, map_location='cpu', weights_only=True, mmap=True)
            for i in range(j*s,(j+1)*s):
                block = ids[i*n:(i+1)*n]
                k = cfg['steps_list'][i%len(cfg['steps_list'])]
                rows.append(state[block].repeat(k,1))
            assert torch.equal(torch.cat(rows),d['state'][:,-9:-1]), f
            rows.clear()
        assert len(m['files'][key]) == (nmax+n*s-1)//(n*s)
    return idx

def blocked(w,ids):
    # An 8-action sample interval can intersect another only within seven frames in the same demonstration.
    bad = np.zeros(len(w),bool)
    for off in range(-7,8):
        near = np.clip(ids+off,0,len(w)-1)
        bad[near[w.episode_of[near]==w.episode_of[ids]]]=True
    return bad

def select(w,exclude,idx):
    rng=np.random.default_rng(SEED)
    bad=blocked(w,np.concatenate(list(idx.values())))
    episodes=load(DATA/'episodes.json')
    tasks=w.prompt_id[w.episode_starts]
    sign=(w.normalizer['action'].forward(w.actions)[:,6].numpy()>0).astype(int)
    change=np.ptp(np.lib.stride_tricks.sliding_window_view(sign,8),axis=1)>0
    out={'dev':[], 'test':[]}
    for task in range(len(w.prompts)):
        candidates={}
        has_switch=np.unique(sign[w.prompt_id==task]).size>1
        for ep in sorted(set(np.flatnonzero(tasks==task))-exclude):
            start=w.episode_starts[ep]
            ok=start+np.flatnonzero(~bad[start:start+w.episode_lengths[ep]-7])
            first,second=ok[change[ok]==has_switch],ok[~change[ok]]
            first=first[(np.abs(first[:,None]-second)>=8).any(axis=1)]
            if first.size: candidates[int(ep)]=(first,second)
        assert len(candidates)>=2, task
        for split,ep in zip(out,rng.choice(list(candidates),size=2,replace=False)):
            ep=int(ep)
            first,second=candidates[ep]
            i=int(rng.choice(first))
            j=int(rng.choice(second[np.abs(second-i)>=8]))
            for x in (i,j):
                assert not bad[x] and w.episode_of[x]==w.episode_of[x+7]==ep
                out[split].append(dict(task=task,ep=ep,idx=x,switch=bool(change[x]),
                                       suite=episodes[ep]['suite'],local_ep=episodes[ep]['episode_index'],
                                       frame=x-int(w.episode_starts[ep])))
    assert len({r['ep'] for rows in out.values() for r in rows})==80
    return out

def get_batch(w,cache,rows):
    sample=make_batch(w,cache,[r['idx'] for r in rows])
    sample['context']=sample['context'].float()
    assert not sample['action_is_pad'][:,:8].any()
    g=sample['action'][:,:8,6]>0
    assert (g[:,1:]!=g[:,:-1]).any(dim=1).tolist()==[r['switch'] for r in rows]
    return sample

def main():
    w=Windows(DATA)
    cache=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    assert cache.complete()
    u=stage1(w)
    idx=stage2(w)
    earlier=set(load(HIST/'excluded.json'))
    old={r['ep'] for rows in load(HIST/'split.json').values() for r in rows}
    out=select(w,earlier|old,idx)
    note=f"""# R01 8/8 诊断样本

种子 {SEED}，每条指令从合格轨迹无放回等概率抽两条，开发、留出各一条。轨迹内均匀抽一个含切换的可用锚点，再均匀抽一个与之不相交的非切换锚点。任务 20 和 22 的示范夹爪标签始终为 1，各抽两个不相交的非切换窗。切换定义为同一目标 8 步内归一化夹爪动作 >0 的布尔值发生变化。筛选基于示范，不可向选择器提供该标签。样本富集切换，均值不能代表自然帧分布。

排除 03 split.json 的 {len(old)} 条轨迹和 03 excluded.json 的 {len(earlier)} 条早期轨迹。开发与新留出共享 40 条指令，轨迹交集为 0。Stage 1 最终日志 {u} 次更新，按训练配置和 elastic_batches 重建全局排列，{len(w)} 个锚点在 10 个 epoch 各出现一次，均属学生训练内。按 8/8 Stage 2 manifest 配置重建训练 {len(idx['train'])} 和验证 {len(idx['valid'])} 个抽取锚点，每个分片逐行核对归一化 proprio 与去噪重复顺序。表中重叠为轨迹数、精确锚点数、目标 8 步区间有交集的 R01 窗数。Stage 2 只用示范状态和模型生成的动作分支标签。相邻帧与同轨迹相关性仍在。

|集|窗|轨迹|切换窗|03 轨迹|Stage 1|Stage 2 train|Stage 2 valid|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for key,rows in out.items():
        assert len(rows)==80
        ep={r['ep'] for r in rows}
        assert not ep & (earlier|old)
        frames=[r['idx'] for r in rows]
        digest=sha256()
        for i in range(0,len(rows),4):
            batch=get_batch(w,cache,rows[i:i+4])
            for k in ('context','context_mask','proprio','first_frame_latents','action'):
                assert torch.isfinite(batch[k]).all()
                digest.update(batch[k].contiguous().numpy().tobytes())
        print(key, 'B=4 inputs sha256', digest.hexdigest())
        note+=f"|{key}|{len(rows)}|{len(ep)}|{sum(r['switch'] for r in rows)}|{len(ep&old)}|40/80/80|"
        for ids in idx.values():
            note+=f"{len(ep&set(w.episode_of[ids]))}/{len(set(frames)&set(ids))}/{blocked(w,ids)[frames].sum()}|"
        note+='\n'
    note+='\n样本编号 idx 是 prepared/libero 中的全局帧号，ep 是全局示范号，task 是 prompt_id，local_ep 是原套件内示范号。首帧来自预计算 BF16 潜变量，加载为 FP32。\n'
    print(note)
    write_once(HERE/'split.json', json.dumps(out,indent=1)+'\n')
    write_once(HERE/'split.md',note)

if __name__=='__main__':
    main()
