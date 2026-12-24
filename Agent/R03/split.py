"""R03 CPU-only window roster, independent from any new model outputs.

In easywam run python -B Agent/R03/split.py --preview for a dry run.
A normal run creates or verifies the exact split, never overwriting a record.
"""
from collections import Counter
from hashlib import sha256
import csv, json, os, argparse, sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import torch
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'data/prepared/libero'
HIST=ROOT/'experiments/2026-12-15'
OLD=HIST/'05-ten-hour'
SEED=161203
H=32
E=10
sys.path.insert(0,str(ROOT/'third_git/LoopedWAM/src'))
from loopedwam.data.windows import Windows
from loopedwam.data.plans import elastic_batches
from loopedwam.data.latents import LatentCache

def load(path):
    return json.loads(path.read_text())

def save(path,content):
    if path.exists():
        if path.read_text()!=content:
            raise FileExistsError(f'Existing record differs: {path}')
    else:
        with path.open('x') as f: f.write(content)

def old_anchors(w):
    def rows(path):
        return [r for group in load(path).values() for r in group]
    def pairs(rr,e='ep',i='idx'):
        items={(int(r[e]),int(r[i])) for r in rr}
        assert all(w.episode_of[ix]==ep for ep,ix in items)
        return items
    with open(HIST/'02-gear-comparison/reports/windows.csv',encoding='utf-8-sig') as f:
        g2=pairs(csv.DictReader(f),'episode','index')
    old={'01':pairs(rows(HIST/'01-layer-skip/split.json'),'episode','frame'),
         '02':g2,'03':pairs(rows(HIST/'03-layer-skip/split.json')),
         'R01':pairs(rows(HERE.parent/'R01/split.json')),
         'R02':pairs(rows(HERE.parent/'R02/split.json'))}
    assert {e for e,i in (old['01']|old['02'])}==set(load(HIST/'03-layer-skip/excluded.json'))
    return {k:np.asarray(sorted(i for e,i in pairs_),int) for k,pairs_ in old.items()}

def choose(w,excluded,cap,ntrain):
    # All randomness is fixed before switching, contact or model labels enter.
    rng=np.random.default_rng(SEED)
    tasks=w.prompt_id[w.episode_starts]
    assert np.array_equal(w.prompt_id,tasks[w.episode_of])
    clean=(~np.isin(np.arange(len(tasks)),list(excluded)))
    available=(w.episode_lengths>=H)
    assignment={'train':[],'dev':[],'test':[]}
    audit=[]
    for task in range(len(w.prompts)):
        ok=(tasks==task)&available
        new=rng.permutation(np.flatnonzero(ok&clean)).tolist()
        seen=rng.permutation(np.flatnonzero(ok&~clean)).tolist()
        # Scarce new demos go to test first, then dev. Backfill only dev and train.
        test=new[:4]
        left=new[4:]+seen
        assert test and len(left)>=12
        audit.append(dict(task=task,fresh=len(new),held_out=len(test)))
        for group,ids in [('test',test),('dev',left[:4]),('train',left[4:12])]:
            assignment[group].extend((task,e) for e in ids)
    # If the pilot requires a reduction, keep the same trajectories and thin a
    # uniformly chosen subset of their original windows using independent RNG.
    thinner=np.random.default_rng(np.random.SeedSequence([SEED,1]))
    result={g:[] for g in assignment}
    for group,items in assignment.items():
        order=Counter()
        for task,ep in items:
            order[task]+=1
            L=int(w.episode_lengths[ep])
            k=min(4,L//H)
            starts=np.sort(rng.choice(L-(H-1)*k,k,replace=False))+(H-1)*np.arange(k)
            if k>cap:
                starts=np.sort(thinner.choice(starts,cap,replace=False))
            if group=='train' and order[task]>ntrain: continue
            for rank,a in enumerate(starts):
                result[group].append((task,ep,int(w.episode_starts[ep]+a),rank))
    return result,audit

def preview(w,excluded,chosen):
    for group,items in chosen.items():
        ep=Counter(e for task,e,i,rank in items)
        print(group,'n_ep',len(ep),'n_old',len(set(ep)&excluded),'n_windows',len(items),
              'windows_per_ep',dict(sorted(Counter(ep.values()).items())),
              'max_full_anchors',sum(int(w.episode_lengths[e])+1-H for e in ep))

def contacts(w,ids):
    # Same unnormalized FP32 gripper qpos and episode-boundary clamp as 05.
    prev=np.maximum(ids-1,w.ep_start[ids])
    return torch.linalg.vector_norm(w.states[ids,-2:]-w.states[prev,-2:],dim=1)

def annotate(w,chosen):
    episodes=load(DATA/'episodes.json')
    sign=w.normalizer['action'].forward(w.actions)[:,6]>0
    out={key:[] for key in chosen}
    seen=set()
    for group,items in chosen.items():
        ix=np.asarray([i for t,e,i,r in items])
        delta=contacts(w,ix)
        for (t,e,i,r),d in zip(items,delta):
            left=int(w.ep_start[i])
            remaining=int(w.ep_end[i])-i
            assert w.episode_of[i]==e==w.episode_of[i+H-1] and remaining>=H
            assert t==w.prompt_id[i] and torch.isfinite(d)
            if r==0:
                assert e not in seen
                seen.add(e)
            else:
                last=out[group][-1]
                assert e==last['ep'] and last['rank']+1==r and i-last['idx']>=H
            prev=max(left,i-1)
            assert d==torch.linalg.vector_norm(w.states[i,-2:]-w.states[prev,-2:])
            sw=bool((sign[i:i+E]!=sign[i]).any())
            out[group].append(dict(task=t,ep=e,idx=i,switch=sw,suite=episodes[e]['suite'],
                local_ep=episodes[e]['episode_index'],frame=i-left,rank=r,
                valid_steps=H,available_steps=remaining,switch10=sw,switch32=bool((sign[i:i+H]!=sign[i]).any()),
                grip_prev2=w.states[max(left,i-2),-2:].tolist(),grip_prev=w.states[prev,-2:].tolist(),
                grip_now=w.states[i,-2:].tolist(),contact=float(d)))
    return out

def stage1(w):
    cfg=yaml.safe_load((OLD/'config/stage1.yaml').read_text())
    trained=load(OLD/'status.json')['training']
    assert (cfg['action_horizon'],cfg['end_prefix'])==(32,10)
    assert trained['epoch']==2 and trained['update']==4340
    assert trained['update']==trained['epoch']*((len(w)+cfg['global_batch']-1)//cfg['global_batch'])
    for e in range(trained['epoch']):
        ids=np.concatenate(list(elastic_batches(len(w),cfg['microbatch'],1,0,cfg['seed'],e)))
        assert np.all(np.bincount(ids[ids>=0],minlength=len(w))==1)
    return trained['update']

def stage2(w):
    root=OLD/'outputs/router'
    manifest=load(root/'labels_manifest.json')
    cfg=manifest['extract_config']
    assert (cfg['action_horizon'],cfg['exec_prefix'])==(32,10)
    exported=json.loads((OLD/'runs/export.log').read_text().splitlines()[-1])
    assert exported['source_identity']==load(OLD/'config/iteration.json')['identity']
    assert (exported['identity'],exported['out'],exported['update'])==(manifest['backbone_identity'],manifest['checkpoint'],4340)
    rng=np.random.default_rng(cfg['seed'])
    tasks=w.prompt_id[w.episode_starts]
    held=set()
    for t in np.unique(tasks):
        group=np.flatnonzero(tasks==t)
        held.update(rng.choice(group,max(1,len(group)//10),replace=False).tolist())
    assert sorted(held)==manifest['validation_episodes']
    valid=np.isin(w.episode_of,list(held))
    idx={}
    n,s=cfg['batch_size'],cfg['shard_batches']
    normalized=w.normalizer['state'].forward(w.states)
    repeats=cfg['steps_list']
    verified={}
    for k,pool,count in [('train',~valid,cfg['max_train_windows']),('valid',valid,cfg['max_val_windows'])]:
        ids=rng.choice(np.flatnonzero(pool),count,replace=False)
        idx[k]=ids
        rows=0
        assert len(manifest['files'][k])==(len(ids)+n*s-1)//(n*s)
        delta=contacts(w,ids)
        for j,f in enumerate(manifest['files'][k]):
            d=torch.load(root/'shards'/f,weights_only=True,map_location='cpu',mmap=True)
            order=np.concatenate([np.tile(np.arange(i*n,min((i+1)*n,len(ids))), repeats[i%len(repeats)])
                                  for i in range(j*s,(j+1)*s)])
            assert torch.equal(normalized[ids[order]],d['state'][:,-9:-1]),f
            assert torch.equal(delta[order],d['state'][:,-1]),f
            assert torch.equal(delta[order],d['contact'].reshape(-1)),f
            rows+=len(order)
        verified[k]=dict(windows=len(ids),shards=len(manifest['files'][k]),rows=rows)
    return idx,verified

def overlap(w,frames,ids,horizon):
    # A valid R03 interval [i,i+length) shares an action with [j,j+horizon)
    # exactly for j-length+1 <= i <= j+horizon-1 in a common episode.
    result=dict(same_episode=len(set(w.episode_of[frames])&set(w.episode_of[ids])),
                same_anchor=len(set(frames)&set(ids)))
    for length in [E,H]:
        nearby=np.zeros(len(w),bool)
        for d in range(1-length,horizon):
            i=np.clip(ids+d,0,len(w)-1)
            nearby[i[w.episode_of[i]==w.episode_of[ids]]]=True
        result[f'intersect_{length}']=int(nearby[frames].sum())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--max-windows',type=int,choices=[2,4],default=4)
    p.add_argument('--fit-per-task',type=int,choices=range(1,9),default=8)
    a=p.parse_args()
    assert a.fit_per_task==8 or a.max_windows==2
    assert (HERE/'PLAN.md').exists()
    w=Windows(DATA)
    old=old_anchors(w)
    all_old=np.unique(np.concatenate(list(old.values())))
    excluded=set(w.episode_of[all_old])
    assert len(excluded)==1238
    sample,per_task=choose(w,excluded,a.max_windows,a.fit_per_task)
    preview(w,excluded,sample)
    out=annotate(w,sample)
    assert all(r['ep'] not in excluded for r in out['test'])
    assert {t['task']:t['held_out'] for t in per_task if t['held_out']<4}=={21:3,32:2,33:2}
    update=stage1(w)
    idx,verified=stage2(w)
    cache=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    assert cache.complete()
    audit={'seed':SEED,'max_windows':a.max_windows,'fit_per_task':a.fit_per_task,
           'available_by_task':per_task,'excluded_history':len(excluded),
           'history':{k:dict(anchors=len(ids),episodes=len(set(w.episode_of[ids]))) for k,ids in old.items()},
           'stage1_updates':update,'stage2_verified':verified,'sets':{}}
    table=[]
    def cell(r):return '/'.join(str(r[k]) for k in ['same_episode','same_anchor','intersect_10','intersect_32'])
    for group,rows in out.items():
        frames=np.asarray([r['idx'] for r in rows])
        task_counts=Counter(r['task'] for r in rows)
        episodes=Counter(r['ep'] for r in rows)
        assert len(task_counts)==40 and len(frames)==len(set(frames))
        assert np.all(cache.valid[frames]==1)
        assert not ((frames[:,None]+np.arange(H))>=w.ep_end[frames,None]).any()
        for t in range(40):
            count=len({r['ep'] for r in rows if r['task']==t})
            assert count==dict(train=a.fit_per_task,dev=4,test=per_task[t]['held_out'])[group]
        seen={k:overlap(w,frames,ids,8) for k,ids in old.items()}
        seen['union']=overlap(w,frames,all_old,8)
        s2={k:overlap(w,frames,ids,H) for k,ids in idx.items()}
        info=dict(episodes=len(episodes),windows=len(rows),by_task=dict(sorted(task_counts.items())),
                  possible_anchors=sum(int(w.episode_lengths[e])-H+1 for e in episodes),
                  windows_per_episode=dict(sorted(Counter(episodes.values()).items())),
                  prefix_switches=sum(r['switch10'] for r in rows),window_switches=sum(r['switch32'] for r in rows),
                  starts=sum(r['frame']==0 for r in rows),
                  history=seen,stage1_anchors=len(rows),stage2=s2)
        audit['sets'][group]=info
        table.append(f"|{group}|{len(episodes)}|{len(rows)}|{info['possible_anchors']}|{info['prefix_switches']}/{info['window_switches']}|{cell(seen['union'])}|{cell(s2['train'])}|{cell(s2['valid'])}|")
    text=json.dumps(out,indent=1,allow_nan=False)+'\n'
    audit['split_sha256']=sha256(text.encode()).hexdigest()
    note=f"""# R03 示范抽样与重叠

种子 {SEED}。40 个任务，每任务拟合 {a.fit_per_task} 条、开发 4 条、留出至多 4 条。历史 01–03、R01、R02 共涉及 {len(excluded)} 条，余 {len(w.episode_lengths)-len(excluded)} 条。逐任务先无放回打乱未用轨迹，依次分配给留出、开发、拟合。缺额从打乱的旧轨中补给拟合和开发。为使留出与历史分析的轨迹完全互斥，任务 21、32、33 仅留出 3、2、2 条，其他各 4 条。三集按整条示范互斥，指令共享。

长度 L 的轨迹最多取 min(4,⌊L/32⌋) 窗。先在 0 至 L−31k−1 等概率无放回抽 k 个整数，排序后依次加 31×rank，对应所有合法、不相交的 k 窗组合。当前上限 {a.max_windows} 窗。若先导要求缩减，先在原样本内用独立随机流均匀保留两窗，仍超时才进一步缩减拟合轨迹。锚点 i 必须满足 i+31 小于示范末尾开区间上界，完整 32 步动作均无填充，仅取首帧潜变量。每窗主指标是前 10×7 归一化示范动作 MSE。后 22 步及整窗另报。每任务内按窗平均，40 任务等权，置信区间按任务内整轨配对重抽。短轨窗数和留出轨数均不恒定，禁止直接汇总所有窗的均值充当主结果。

05 的 32/10 学生完成 {update} 次更新。按 elastic_batches 重建 2 个整轮，全部 {len(w)} 个锚点都参加过 Stage 1。按 05 labels_manifest.json 重建 Stage 2 的 24000/3000 锚点，对 53 个旧分片逐行校验归一化本体、原始夹爪位移与重复次序。留出仅针对本轮干预的开发选择。表中可用锚点含彼此重叠的所有候选。重叠各格依次为同轨条数、同锚窗数、前 10 步相交窗数、整 32 步相交窗数，历史区间取分析所用前 8 步，Stage 2 区间按 32 步。分来源与分任务计数见 raw/split_audit.json。

|集|轨迹|实抽窗|可用锚点|切换窗 10/32|历史 01–03、R01、R02|05 Stage 2 训练|05 Stage 2 验证|
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

idx 为全局锚点，ep 为全局轨迹，frame 为轨内位置，rank 为所取窗的轨内时间序号，valid_steps 为 32，available_steps 为到示范末尾的实际剩余帧数。switch 等于 switch10；switch10、switch32 为相应区间内目标夹爪方向变化，仅作诊断。grip_now、grip_prev、grip_prev2 为当前和前两帧原始双指关节位置，越过轨首则使用首帧。contact 取 grip_now 与 grip_prev 之差的 FP32 二范数。05 stage2.py 第 135 行与 harness.py 第 94、107、117 行一致，均比较相邻观测，轨首置零。闭环每个物理步更新前一状态，重规划时也用上一物理步。离线示范已去掉空动作，不能据此宣称时间间隔或数值精度完全相同。
"""
    print(note,'split.json sha256',audit['split_sha256'],flush=True)
    if a.preview: return
    prefix='split' if a.max_windows==4 else f'raw/split_w{a.max_windows}_n{a.fit_per_task}'
    audit_name='raw/split_audit.json' if a.max_windows==4 else f'{prefix}_audit.json'
    for name,content in [(prefix+'.json',text),(prefix+'.md',note),(audit_name,json.dumps(audit,indent=1)+'\n')]:
        save(HERE/name,content)

if __name__=='__main__':main()
