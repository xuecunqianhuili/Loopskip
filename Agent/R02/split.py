"""R02 trajectories and nonoverlapping natural anchors, with no inference or fitting.

From LooSkip: source Agent/R02/env.sh && python ../split.py
Never changes a previous sample. Repeated use checks all saved bytes.
"""
import argparse
from collections import Counter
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
R01 = HERE.parent / 'R01'
DATA = ROOT / 'data/prepared/libero'
ST2 = ROOT / 'outputs/wam_libero/h8_e8_stage2_routers'
OLD5 = HIST.parent / '05-ten-hour'
SEED = 161202
HORIZON = 8
N_WINDOWS = 4
QUOTA = {'train': 8, 'dev': 4, 'test': 4}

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

def stage2(w,source=ST2):
    m = load(source / 'labels_manifest.json')
    cfg = m['extract_config']
    if source==ST2:
        assert m == load(ROOT / 'results/libero/oracle_and_router_fit/h8_e8_labels_manifest.json')
        assert cfg['action_horizon']==cfg['exec_prefix']==8
    else:
        assert cfg['action_horizon']==32 and cfg['exec_prefix']==10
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
            d = torch.load(source/'shards'/f, map_location='cpu', weights_only=True, mmap=True)
            for i in range(j*s,(j+1)*s):
                block = ids[i*n:(i+1)*n]
                k = cfg['steps_list'][i%len(cfg['steps_list'])]
                rows.append(state[block].repeat(k,1))
            assert torch.equal(torch.cat(rows),d['state'][:,-9:-1]), f
            rows.clear()
        assert len(m['files'][key]) == (nmax+n*s-1)//(n*s)
    return idx

def blocked(w,ids,reference_horizon=8):
    # Current 8-step anchor intersects a reference if offset is -7 to reference_horizon-1.
    bad = np.zeros(len(w),bool)
    for off in range(1-HORIZON,reference_horizon):
        near = np.clip(ids+off,0,len(w)-1)
        bad[near[w.episode_of[near]==w.episode_of[ids]]]=True
    return bad

def exclusions():
    def demos(path):
        return {r['ep'] for rows in load(path).values() for r in rows}
    return {'01-02':set(load(HIST/'excluded.json')),
            '03':demos(HIST/'split.json'),
            'R01':demos(R01/'split.json')}

def eligible(w, excludes):
    label=w.prompt_id[w.episode_starts]
    assert np.array_equal(label[w.episode_of],w.prompt_id)
    ok=(w.episode_lengths >= HORIZON*N_WINDOWS) & ~np.isin(
        np.arange(len(label)),list(set.union(*excludes.values())))
    return {task:np.flatnonzero(ok & (label==task)).tolist()
            for task in range(len(w.prompts))}

def select(w, candidates):
    """Sample using only task ids, episode membership and lengths.

    For length L, ordered disjoint anchors a[i] are in bijection with ordinary
    subsets b[i]=a[i]-7*i, 0 <= b[0] < ... < b[3] < L-28. The final index
    never exceeds L-8. This avoids a fixed temporal stride or switch filtering.
    """
    rng=np.random.default_rng(SEED)
    assignments={key:[] for key in QUOTA}
    # Assign all trajectories before choosing any anchor.
    for task,pool in candidates.items():
        n_eval=QUOTA['dev']+QUOTA['test']
        assert len(pool)>=n_eval, f'Task {task}: fewer than {n_eval} eligible demonstrations'
        count=min(len(pool),sum(QUOTA.values()))
        ids=rng.choice(pool,count,replace=False)
        cursor=0
        for key in QUOTA:
            n=count-n_eval if key=='train' else QUOTA[key]
            assignments[key].extend((task,int(ep)) for ep in ids[cursor:cursor+n])
            cursor+=n
        assert cursor==count
    samples={key:[] for key in QUOTA}
    for key,assigned in assignments.items():
        for task,ep in assigned:
            n=int(w.episode_lengths[ep])-(HORIZON-1)*N_WINDOWS
            b=np.sort(rng.choice(n,N_WINDOWS,replace=False))
            for rank,frame in enumerate(b+(HORIZON-1)*np.arange(N_WINDOWS)):
                i=int(w.episode_starts[ep]+frame)
                samples[key].append((task,ep,i,int(frame),rank))
    return samples

def annotate(w, samples):
    # Only after sampling, attach task metadata and a switch flag for reporting.
    episodes=load(DATA/'episodes.json')
    sign=w.normalizer['action'].forward(w.actions)[:,6].numpy()>0
    out={key:[] for key in QUOTA}
    for key,group in samples.items():
        for task,ep,i,frame,rank in group:
            sw=bool(np.any(sign[i:i+HORIZON]!=sign[i]))
            out[key].append(dict(task=task,ep=ep,idx=i,switch=sw,
                                 suite=episodes[ep]['suite'],local_ep=episodes[ep]['episode_index'],
                                 frame=frame,rank=rank))
    return out

def verify(w,out,excludes,candidates):
    seen=set.union(*excludes.values())
    for key,rows in out.items():
        assert len(rows)%N_WINDOWS==0
        by_task=Counter()
        for start in range(0,len(rows),N_WINDOWS):
            group=rows[start:start+N_WINDOWS]
            ep,task=group[0]['ep'],group[0]['task']
            assert ep not in seen and ep in candidates[task]
            seen.add(ep)
            by_task[task]+=1
            assert [r['rank'] for r in group]==list(range(N_WINDOWS))
            assert np.all(np.diff([r['idx'] for r in group])>=HORIZON)
            for r in group:
                i=r['idx']
                assert w.episode_of[i]==w.episode_of[i+HORIZON-1]==ep==r['ep']
                assert int(w.prompt_id[i])==task==r['task']
                assert i-int(w.episode_starts[ep])==r['frame']
        for task,pool in candidates.items():
            quota=QUOTA[key]
            if key=='train':
                quota=min(quota,len(pool)-QUOTA['dev']-QUOTA['test'])
            assert by_task[task]==quota

def get_batch(w,cache,rows):
    sample=make_batch(w,cache,[r['idx'] for r in rows])
    sample['context']=sample['context'].float()
    assert not sample['action_is_pad'][:,:HORIZON].any()
    g=sample['action'][:,:HORIZON,6]>0
    assert (g[:,1:]!=g[:,:-1]).any(dim=1).tolist()==[r['switch'] for r in rows]
    return sample

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts-only',action='store_true',
                        help='Print candidate counts without selecting or writing samples')
    args=parser.parse_args()
    w=Windows(DATA)
    excludes=exclusions()
    pools=eligible(w,excludes)
    counts=[len(pool) for pool in pools.values()]
    print('eligible',counts,'n',sum(counts),'min',min(counts),'max',max(counts))
    if args.counts_only: return
    assert (HERE/'PLAN.md').is_file(), 'R02 plan must exist before selection'
    out=annotate(w,select(w,pools))
    verify(w,out,excludes,pools)
    u=stage1(w)
    idx=stage2(w)
    archived=stage2(w,OLD5/'outputs/router')
    assert all(np.array_equal(ids,archived[k]) for k,ids in idx.items())
    progress=load(OLD5/'status.json')['training']
    assert (progress['epoch'],progress['update'])==(2,4340)
    overlap05={k:blocked(w,ids,32) for k,ids in archived.items()}
    cache=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    assert cache.complete()
    sw_masks={k:blocked(w,v) for k,v in idx.items()}
    note=f"""# R02 数据划分

固定种子 {SEED}。从 {len(w.episode_starts)} 条示范按整轨排除 01–02 的 {len(excludes['01-02'])} 条、03 的 {len(excludes['03'])} 条和 R01 的 {len(excludes['R01'])} 条，余 {sum(counts)} 条可用轨迹，40 个任务各 {min(counts)} 至 {max(counts)} 条。每任务等概率无放回抽取训练 8、开发 4、留出 4 条，三集之间无示范交集，任务指令共享。

每条示范抽 4 个互不重叠、无填充的 8 步窗。对长度 L，先从 0 至 L−29 无放回均匀抽 4 个整数，排序后依次加 0、7、14、21。这是合法四窗组合的一一映射。轨迹等权，无固定重规划相位，未按全库帧数加权。选取时只看任务、轨迹归属及长度，未按 Stage 2、夹爪或误差过滤。选完才标注窗口内目标夹爪是否发生方向切换（归一化 >0 的真假值改变），只用于分析。

8/8 Stage 1 最终日志记录 {u} 次更新，按配置重建 elastic_batches，{len(w)} 个锚点在 10 个 epoch 各出现一次。沿 8/8 Stage 2 清单重建训练 {len(idx['train'])}、验证 {len(idx['valid'])} 个抽取锚点，逐分片核对归一化本体状态与去噪步重复顺序。下表中 Stage 列依次报告同轨迹条数、精确锚点重叠数、目标 8 步区间相交的 R02 窗数。仅就本轮路径选择训练而言，留出轨迹未见。所有锚点都参加过学生训练。

另核对历史 05 的 32/10 配置。Stage 1 跑完 2 个全量 epoch（4340 更新），R02 所有锚点与之重叠。重建 Stage 2 的 53 个分片，按归一化本体状态逐行核实，其训练及验证抽取锚点均与 8/8 完全相同。末列单列与 05 Stage 2 的 32 步区间相交的 R02 窗数，按训练/验证排列。

|集|轨迹|窗|切换窗|01–03、R01 重叠轨迹|Stage 1|Stage 2 训练|Stage 2 验证|05 相交窗|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    audit={'seed':SEED,'exclusions':{k:len(v) for k,v in excludes.items()},
           'eligible_by_task':counts,'sets':{},'stage1_updates':u}
    for key,rows in out.items():
        eps={r['ep'] for r in rows}
        anchors=[r['idx'] for r in rows]
        overlap={}
        nswitch=sum(r['switch'] for r in rows)
        note+=f"|{key}|{len(eps)}|{len(rows)}|{nswitch}|0|{len(eps)}/{len(rows)}/{len(rows)}|"
        for name,ids in idx.items():
            triplet=[len(eps&set(w.episode_of[ids])),len(set(anchors)&set(ids)),int(sw_masks[name][anchors].sum())]
            overlap[name]=triplet
            note+='/'.join(map(str,triplet))+'|'
        count05={k:int(mask[anchors].sum()) for k,mask in overlap05.items()}
        note+=f"{count05['train']}/{count05['valid']}|\n"
        audit['sets'][key]={'episodes':len(eps),'windows':len(rows),'switches':nswitch,
                            'stage2_overlap':overlap,'stage2_05_overlapping_windows':count05,
                            'windows_by_task':dict(Counter(r['task'] for r in rows))}
        assert np.all(cache.valid[anchors]==1)
    note+='\nidx 为全局帧号，ep 为全局示范号，task 为 prompt_id，local_ep 为套件内示范号，frame 为轨迹内帧号，rank 为所抽四窗按时间排列的序号 0–3。\n'
    text=json.dumps(out,indent=1)+'\n'
    audit['split_sha256']=sha256(text.encode()).hexdigest()
    for rel,s in [('split.json',text),('split.md',note),
                  ('raw/split_audit.json',json.dumps(audit,indent=2)+'\n')]:
        write_once(HERE/rel,s)
    print(note,'split.json sha256',audit['split_sha256'])

if __name__=='__main__':
    main()
