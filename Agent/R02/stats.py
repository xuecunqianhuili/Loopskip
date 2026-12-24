"""R02 read-only inference inputs, trajectory bootstrap, gate and result tables.

Use in the isolated work directory: python ../stats.py dev, then after
freeze.json has been written by the owner, python ../stats.py test.
No prediction, fitting, or candidate freezing takes place in this module.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED, DRAWS = 161202, 10000
FIXED = ('A','G6','P00','P10','P01','P11')
CANDIDATES = {
    'three': ('P00','P10','P01'),
    'four': ('P00','P10','P01','P11'),
    'X0': ('P00','P01'),
    'X1': ('P10','P11'),
}
PHASES = ('train','dev','test')
READOUT = ('mse','xyz','rotation','gripper','magnitude','direction','toG6')
SUITE_LABEL = {'libero_spatial':'Spatial','libero_goal':'Goal',
               'libero_object':'Object','libero_10':'Long','libero_long':'Long'}

def check(cond,msg):
    if not cond:
        raise ValueError(msg)

def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def print_json(x):
    return json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False)+'\n'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_once(path,content,append=False):
    """The only allowed update is an exact prefix extension of paired_windows.csv."""
    data=content.encode('utf-8')
    if path.exists():
        previous=path.read_bytes()
        if data==previous or (append and previous.startswith(data)): return
        check(append and data.startswith(previous),f'existing record differs: {path}')
        with path.open('ab') as fp: fp.write(data[len(previous):])
    else:
        with path.open('xb') as fp: fp.write(data)

def validate_meta(meta):
    first=['45/234/0134/035','04/0234/034/035']
    second=['35/2345/135/345','35/2345/1345/35']
    identity=meta['identity']
    check(identity['step']==21700 and len(identity['ema'])==5,'unexpected checkpoint metadata')
    for path in FIXED:
        if path.startswith('P'):
            code=[first[int(path[1])],second[int(path[2])]]
        else:
            code=['/'.join(['012345']*(2 if path=='A' else 4))]*2
        plan=meta['plans'][path]
        check(plan==['|'.join(code),6 if path=='G6' else 4],f'unexpected plan {path}')
        expected=[]
        for part in code:
            loops=part.split('/')
            core=[[27-6*(len(loops)-r)+int(offset),3+int(offset)]
                  for r,mask in enumerate(loops) for offset in mask]
            expected.append([[0,0],[1,1],[2,2]]+core+[[27,9],[28,10],[29,11]])
        check(expected==meta['trace'][path],f'actual trace differs from expected path {path}')
    return identity['implementation'],identity['identity']

def load_group(base,split,roster):
    if split=='test':
        key=base/'freeze.json'
        check(key.exists() and bool(load_json(key)), 'missing or empty freeze.json')
    expected=[f'{i:04d}.npz' for i in range(0,len(roster),4)]
    folder=base/'raw'/split
    check(sorted(p.name for p in folder.glob('*.npz'))==expected,f'incomplete file set: {split}')
    arrays={k:[] for k in ('target',)+FIXED}
    source=hashlib.sha256()
    identities=set()
    for j,name in enumerate(expected):
        path=folder/name
        blob=path.read_bytes()
        source.update(blob)
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            ix=[r['idx'] for r in roster[j*4:j*4+4]]
            check(z['ix'].tolist()==ix,f'wrong anchors in {path}')
            for key in arrays:
                x=z[key]
                check(x.shape==(len(ix),8,7) and np.isfinite(x).all(),f'invalid {key} in {path}')
                arrays[key].append(x.astype(np.float64))
            for key in ['feat0','feat1']:
                x=z[key]
                check(len(x)==len(ix) and np.isfinite(x).all(),f'invalid {key} in {path}')
            field='metadata' if 'metadata' in z else 'meta'
            meta=json.loads(z[field].item())
            check(isinstance(meta,dict),f'bad metadata in {path}')
            identities.add(validate_meta(meta))
            if j==0:
                errors=meta['parity']
                check(all(0<=errors[k]<1e-5 for k in FIXED+('native_A','native_G6')),f'parity failure in {path}')
    check(len(identities)==1,'mixed checkpoint or source')
    return {k:np.concatenate(x) for k,x in arrays.items()},source.hexdigest(),next(iter(identities))

def first_change(sign):
    """First within-window transition position, 1..7 zero-based index, 0 if none."""
    transitions=np.diff(sign.astype(np.int8),axis=1)
    first=np.argmax(transitions!=0,axis=1)
    direction=transitions[np.arange(len(sign)),first]
    return np.where(direction==0,0,first+1),direction,transitions

def vector_metrics(y,t,g6):
    sq=np.square(y-t)
    grip=y[:,:,6]
    goal=t[:,:,6]
    true_at,true_dir,_=first_change(goal>0)
    pred_at,pred_dir,trans=first_change(grip>0)
    match=(trans==true_dir[:,None]) & (true_dir!=0)[:,None]
    found=match.any(axis=1)
    paired_at=np.where(found,np.argmax(match,axis=1)+1,0)
    delay=np.where(found,paired_at-true_at,np.nan)
    return dict(mse=sq.mean((1,2)),xyz=sq[:,:,:3].mean((1,2)),rotation=sq[:,:,3:6].mean((1,2)),
                gripper=sq[:,:,6].mean(1),magnitude=np.square(abs(grip)-abs(goal)).mean(1),
                direction=((grip>0)!=(goal>0)).mean(1),toG6=np.square(y-g6).mean((1,2)),
                first=pred_at,first_direction=pred_dir,matched_at=paired_at,offset=delay,
                missed=(true_dir!=0)&~found,spurious=(true_dir==0)&(pred_dir!=0))

def vector_mean(v,task):
    """Equal weight per represented task, equal weight per included window within task."""
    if not len(v): return None
    _,idx,n=np.unique(task,return_inverse=True,return_counts=True)
    return float((np.bincount(idx,weights=v)/n).mean())

def aggregate(metrics,mask,task):
    local=task[mask]
    out={k:vector_mean(metrics[k][mask],local) for k in READOUT}
    v=metrics['offset'][mask]
    matched=np.isfinite(v)
    delay=v[matched]
    out.update(missed=int(np.sum(metrics['missed'][mask])),spurious=int(np.sum(metrics['spurious'][mask])),
               matched=len(delay),early=int(sum(delay<0)),exact=int(sum(delay==0)),late=int(sum(delay>0)),
               offset=vector_mean(delay,local[matched]),abs_offset=vector_mean(abs(delay),local[matched]),
               median_steps=float(np.median(delay)) if len(delay) else None)
    return out

def oracles(arr):
    metrics={k:vector_metrics(arr[k],arr['target'],arr['G6']) for k in FIXED}
    choices={}
    for name,paths in CANDIDATES.items():
        winner=np.argmin([metrics[k]['mse'] for k in paths],axis=0)
        choices[name]=np.asarray(paths)[winner]
        y=np.stack([arr[p][i] for i,p in enumerate(choices[name])])
        metrics['min_'+name]=vector_metrics(y,arr['target'],arr['G6'])
    return metrics,choices

def identify_best(metrics,task,mask):
    return {k:min(paths,key=lambda p:vector_mean(metrics[p]['mse'][mask],task[mask]))
            for k,paths in CANDIDATES.items()}

def effects(dev_best):
    """Contrast vectors, negative values favor the first term."""
    terms={}
    for k in ('G6','P00','P10','P01','P11'):
        terms[k+'-A']=[(k,1),('A',-1)]
    for key,first,second in [('Y_X0','P01','P00'),('Y_X1','P11','P10'),
                             ('X_Y0','P10','P00'),('X_Y1','P11','P01')]:
        terms[key]=[(first,1),(second,-1)]
    terms['interaction']=[('P11',1),('P10',-1),('P01',-1),('P00',1)]
    for key in CANDIDATES:
        u='min_'+key
        for ref,p in [('A','A'),('dev_same',dev_best[key]),('dev_all',dev_best['four'])]:
            terms[u+'-'+ref]=[(u,1),(p,-1)]
    return terms

def stratified_ci(x,task,ep,draws=DRAWS):
    """All columns use the identical task-stratified episode resamples.

    Whole demonstrations move together. A subset with variable window counts
    uses a ratio of sums per task before averaging represented tasks.
    """
    rng=np.random.default_rng(SEED)
    levels=np.unique(task)
    boot=np.zeros((draws,x.shape[1]),np.float64)
    for t in levels:
        selected=task==t
        _,index,n=np.unique(ep[selected],return_inverse=True,return_counts=True)
        totals=np.zeros((len(n),x.shape[1]),dtype=float)
        np.add.at(totals,index,x[selected])
        picks=rng.integers(len(n),size=(draws,len(n)))
        counts=np.zeros((draws,len(n)))
        np.add.at(counts,(np.arange(draws)[:,None],picks),1.)
        boot+=(counts@totals)/(counts@n)[:,None]
    return np.percentile(boot/len(levels),[2.5,97.5],axis=0)

def demo_rows(v,task,ep,ix):
    """Signed contributions sum to the task-weighted delta before removal."""
    totals=np.bincount(task)
    n_tasks=np.count_nonzero(totals)
    ret=[]
    for e in np.unique(ep):
        m=ep==e
        t=int(task[m][0])
        vals=v[m]
        ret.append(dict(task=t,ep=int(e),n=len(vals),delta=float(vals.mean()),
                        contribution=float(vals.sum()/totals[t]/n_tasks),
                        idx=int(ix[m][np.argmax(abs(vals))])))
    return sorted(ret,key=lambda r:(-abs(r['contribution']),r['ep']))

def influence(v,task,ep,ix):
    by_demo=demo_rows(v,task,ep,ix)
    top=by_demo[:3]
    keep=~np.isin(ep,[r['ep'] for r in top])
    trimmed=vector_mean(v[keep],task[keep])
    return dict(top3_abs=top,trimmed=trimmed,remaining_tasks=len(set(task[keep])),
                median=float(np.median(v)),max_abs=float(np.max(abs(v))),
                win_episodes=sum(r['delta']<0 for r in by_demo),
                loss_episodes=sum(r['delta']>0 for r in by_demo),
                tie_episodes=sum(r['delta']==0 for r in by_demo))

def contrasts(metrics,terms,mask,task,ep,ix,report_details,draws):
    t,e,i=task[mask],ep[mask],ix[mask]
    def combine(name,target):
        return sum(w*metrics[p][target][mask] for p,w in terms[name])
    d=np.column_stack([combine(name,'mse') for name in terms])
    intervals=stratified_ci(d,t,e,draws)
    results={}
    for j,name in enumerate(terms):
        v=d[:,j]
        delta=vector_mean(v,t)
        rec=dict(delta=delta,lo=float(intervals[0,j]),hi=float(intervals[1,j]),
                 wins=int(sum(v<0)),ties=int(sum(v==0)),losses=int(sum(v>0)),
                 win_rate=vector_mean((v<0).astype(float),t))
        if report_details:
            rec.update(influence(v,t,e,i))
            components={k:vector_mean(combine(name,k),t) for k in READOUT[1:]}
            rec.update(components)
            rec['pose_part']=3*(components['xyz']+components['rotation'])/7
            rec['grip_part']=components['gripper']/7
            check(abs(delta-rec['pose_part']-rec['grip_part'])<1e-9,'decomposition mismatch')
        results[name]=rec
    return results

def concentration(gain,task,ep,ix):
    by_demo=demo_rows(gain,task,ep,ix)
    helpful=[r for r in by_demo if r['contribution']>0]
    total=sum(r['contribution'] for r in helpful)
    return dict(n_gain=len(helpful),top=helpful[:3],
                top3_share=(sum(r['contribution'] for r in helpful[:3])/total if total>0 else None))

def subgroup(metrics,choices,terms,dev_best,mask,task,ep,ix,sw,details,draws):
    check(mask.any(),'empty subgroup')
    t,e,i=task[mask],ep[mask],ix[mask]
    scores={k:aggregate(m,mask,task) for k,m in metrics.items()}
    best=identify_best(metrics,task,mask)
    room={}
    for name,paths in CANDIDATES.items():
        b=best[name]
        ref=dev_best[name]
        opt='min_'+name
        winner=choices[name][mask]
        room[name]=dict(best=b,fixed=scores[b]['mse'],dev_best=ref,dev_fixed=scores[ref]['mse'],
                        oracle=scores[opt]['mse'],gap=scores[b]['mse']-scores[opt]['mse'],
                        gap_dev=scores[ref]['mse']-scores[opt]['mse'],
                        freq={p:int(sum(winner==p)) for p in paths})
        if details:
            gain=metrics[b]['mse'][mask]-metrics[opt]['mse'][mask]
            room[name].update(concentration(gain,t,e,i))
            if name in ('X0','X1'):
                room[name]['benefit_by_Y']={}
                for y,p in enumerate(paths):
                    alt=paths[1-y]
                    dv=metrics[alt]['mse'][mask]-metrics[p]['mse'][mask]
                    pos=np.maximum(dv,0.)
                    room[name]['benefit_by_Y'][p]=dict(
                        wins=int(sum(dv>0)),positive_mean=vector_mean(pos,t),
                        **concentration(pos,t,e,i))
    return dict(n=len(t),episodes=len(np.unique(e)),tasks=len(np.unique(t)),switch=int(sw[mask].sum()),
                scores=scores,room=room,
                effects=contrasts(metrics,terms,mask,task,ep,ix,details,draws))

def decide(summary,dev_best):
    """Only called for development. No routing model is created or trained."""
    ctrl=summary['all']['effects']
    gates={}
    passed=[]
    for j,family in enumerate(('three','four')):
        x='X'+str(j)
        upper=ctrl['min_'+family+'-A']['hi']
        checks={}
        for ref in ['A','dev_all','dev_same']:
            term=ctrl['min_'+x+'-'+ref]
            checks[ref]=dict(delta=term['delta'],hi=term['hi'],trimmed=term['trimmed'],
                             passed=bool(term['hi']<0 and term['trimmed'] is not None and term['trimmed']<0))
        ok=bool(upper<0 and all(rec['passed'] for rec in checks.values()))
        gates[x]=dict(family=family,family_upper=upper,family_pass=upper<0,
                      tests=checks,eligible=ok,extension=bool(j))
        if ok: passed.append(j)
    selected=min(passed,key=lambda j:gates[f'X{j}']['tests']['A']['delta']) if passed else None
    return dict(dev_best=dev_best,gates=gates,selected_x=selected,
                action='stop' if selected is None else 'eligible_for_training')

def summarize_group(split,roster,arr,dev_best,draws=DRAWS):
    task=np.asarray([r['task'] for r in roster])
    ep=np.asarray([r['ep'] for r in roster])
    ix=np.asarray([r['idx'] for r in roster])
    suite=np.asarray([r['suite'] for r in roster])
    true_at,true_dir,_=first_change(arr['target'][:,:,6]>0)
    sw=true_at>0
    check(len(np.unique(ix))==len(ix),f'duplicate anchors {split}')
    check(sw.tolist()==[r['switch'] for r in roster],f'switch labels inconsistent {split}')
    for e in np.unique(ep):
        mask=ep==e
        check(len(set(task[mask]))==1 and np.all(np.diff(ix[mask])>=8),f'invalid episode {e}')
    metrics,choices=oracles(arr)
    terms=effects(dev_best)
    masks={'all':np.ones(len(roster),dtype=bool),'switch':sw,'stable':~sw}
    masks.update({k:suite==k for k in np.unique(suite)})
    masks.update({f'task{t}':task==t for t in np.unique(task)})
    reports={}
    for k,mask in masks.items():
        if mask.any():
            reports[str(k)]=subgroup(metrics,choices,terms,dev_best,mask,task,ep,ix,sw,
                                     not k.startswith('task'),draws)
    result={'split':split,'draws':draws,'seed':SEED,'dev_best':dev_best,'terms':terms,**reports}
    if split=='dev':
        result['decision']=decide(reports,dev_best)
    packed=[]
    for j,row in enumerate(roster):
        d=dict(split=split,**row,target_first=int(true_at[j]),target_first_direction=int(true_dir[j]))
        d.update({'oracle_'+name:labels[j] for name,labels in choices.items()})
        for name,values in metrics.items():
            for k,a in values.items():
                d[name+'_'+k]=a[j].item() if np.isfinite(a[j]) else ''
        for name,parts in terms.items():
            d['delta_'+name]=sum(weight*metrics[policy]['mse'][j] for policy,weight in parts)
        packed.append(d)
    return result,packed

def fmt(x):
    return '—' if x is None else f'{x:.7f}'

def top_text(top):
    return '、'.join('T{task}/E{ep} {contribution:+.7f}'.format(**r) for r in top) or '—'

def markdown(res):
    group=res['split']
    report=res['all']
    text=[f'# R02 {group} 配对统计','',
          f"共 {report['n']} 窗，{report['episodes']} 条示范，{report['tasks']} 个任务，切换 {report['switch']} 窗。",
          f"每任务等权。每任务内按整条示范有放回重采样 {res['draws']} 次，种子 {res['seed']}。区间为边际双侧 95% 百分位，条件子组只纳入有相应窗口的任务与示范。每任务内按相应窗口等权。按窗胜负平为原始计数。",
          '夹爪按 >0 判定，方向错误是 8 步错向比例，幅值是绝对值之间的 MSE。目标首次变化发生在第 1–7 号动作（从 0 起）。预测窗口中首次同向变化减去目标时刻，正为晚。无匹配记漏切，不填补偏移。稳定窗出现切换按窗计误切。偏移按有匹配的任务等权。', 
          'min 为事后逐窗最低 MSE，必须知道目标动作。固定指本组误差最低的 P 表。开发固定在所有组使用整套开发样本选出的同集合最佳 P 表。开发全表固定由四张 P 表选出。A、G6 独立列报。', 
          'Y_X0=P01−P00，Y_X1=P11−P10，交互为 Y_X1−Y_X0。负值表示前者误差低，交互的胜负平表示负、正、零。贡献按整条轨迹对任务等权均值的有符号贡献计算。去三轨列在每项对比中单独删去绝对贡献最大的三条示范后，按剩余样本重算任务均值，主分析保留全部数据。','']
    if group=='dev':
        dec=res['decision']
        text+=['## 开发决策','',
               '未通过，无训练资格。' if dec['selected_x'] is None else f"仅 X{dec['selected_x']} 获得训练资格。",
               '', '|X|前置集合|其相对 A 上界|固定 X 对照|均值差|上界|去三轨差|本项通过|X 获准|',
               '|---|---|---:|---|---:|---:|---:|---|---|']
        for x,gate in dec['gates'].items():
            for ref,q in gate['tests'].items():
                text.append(f"|{x}|{gate['family']}|{fmt(gate['family_upper'])}|{ref}|{fmt(q['delta'])}|{fmt(q['hi'])}|{fmt(q['trimmed'])}|{q['passed']}|{gate['eligible']}|")
        text+=['']
    key_terms=('min_three-A','min_four-A','min_X0-A','min_X1-A','Y_X0','Y_X1','interaction')
    for subset,rec in res.items():
        if not isinstance(rec,dict) or 'scores' not in rec or subset.startswith('task'): continue
        text+=[f"## {SUITE_LABEL.get(subset,subset)}，{rec['n']} 窗，{rec['episodes']} 条示范，{rec['tasks']} 个任务",'',
               '|路径|动作 MSE|平移|旋转|夹爪|幅值|符号错率|对 G6|匹配/漏切/误切|早/准/晚|步差|绝对步差|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|']
        for k,s in rec['scores'].items():
            cells=[fmt(s[field]) for field in READOUT]
            cells.extend([f"{s['matched']}/{s['missed']}/{s['spurious']}",f"{s['early']}/{s['exact']}/{s['late']}",fmt(s['offset']),fmt(s['abs_offset'])])
            text.append('|'+k+'|'+'|'.join(cells)+'|')
        text+=['','|候选|组内最佳|固定|开发最佳|开发固定|事后|固定−事后|开发固定−事后|逐窗胜出|获益示范|前3示范占比|',
               '|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|']
        for k,r in rec['room'].items():
            freq=' '.join(f'{p}×{n}' for p,n in r['freq'].items())
            text.append(f"|{k}|{r['best']}|{fmt(r['fixed'])}|{r['dev_best']}|{fmt(r['dev_fixed'])}|{fmt(r['oracle'])}|{fmt(r['gap'])}|{fmt(r['gap_dev'])}|{freq}|{r['n_gain']}|{fmt(r['top3_share'])}|")
        text+=['','|差值|均值|95% 区间|窗胜/负/平|轨胜/负/平|位姿贡献|夹爪贡献|方向错率差|去三轨|',
               '|---|---:|---|---|---|---:|---:|---:|---:|']
        for k,s in rec['effects'].items():
            if subset!='all' and k not in key_terms: continue
            text.append(f"|{k}|{fmt(s['delta'])}|[{fmt(s['lo'])}, {fmt(s['hi'])}]|{s['wins']}/{s['losses']}/{s['ties']}|{s['win_episodes']}/{s['loss_episodes']}/{s['tie_episodes']}|{fmt(s['pose_part'])}|{fmt(s['grip_part'])}|{fmt(s['direction'])}|{fmt(s['trimmed'])}|")
        text+=['','|同 X 优势路径|胜窗|获益轨|正收益均值（含零）|前三轨占比|前三轨及贡献|',
               '|---|---:|---:|---:|---:|---|']
        for x in ['X0','X1']:
            for p,q in rec['room'][x]['benefit_by_Y'].items():
                text.append(f"|{p}|{q['wins']}|{q['n_gain']}|{fmt(q['positive_mean'])}|{fmt(q['top3_share'])}|{top_text(q['top'])}|")
        text+=['']
    text+=['## 绝对贡献最大的三条示范','','|全组对比|任务/示范及有符号贡献|','|---|---|']
    for k,s in report['effects'].items():
        text.append(f"|{k}|{top_text(s['top3_abs'])}|")
    text+=['','## 按任务','',
           '|任务|窗/切换|'+ '|'.join(report['scores'])+'|Y_X0|Y_X1|交互|',
           '|---|---|'+'---:|'*(len(report['scores'])+3)]
    for k,r in res.items():
        if k.startswith('task'):
            values=[fmt(s['mse']) for s in r['scores'].values()]+[fmt(r['effects'][p]['delta']) for p in ('Y_X0','Y_X1','interaction')]
            text.append(f"|{k}|{r['n']}/{r['switch']}|"+'|'.join(values)+'|')
    return '\n'.join(text)+'\n'

def run(base,mode):
    phases=PHASES[:PHASES.index(mode)+1]
    if mode=='test':
        lock=load_json(base/'freeze.json')
        check(lock['split_sha256']==sha(base/'split.json'),'split hash differs from freeze.json')
        check((base/'raw/stats/dev.json').exists(),'development analysis must precede holdout')
    roster=load_json(base/'split.json')
    seen=set()
    inputs={}
    for split in phases:
        eps={r['ep'] for r in roster[split]}
        check(not seen.intersection(eps),'trajectories not disjoint')
        check(len(set(r['task'] for r in roster[split]))==40,'incomplete task coverage')
        seen.update(eps)
        if split=='test': continue
        inputs[split]=load_group(base,split,roster[split])
    dev=inputs['dev'][0]
    t=np.asarray([r['task'] for r in roster['dev']])
    metrics={k:vector_metrics(dev[k],dev['target'],dev['G6']) for k in FIXED}
    best=identify_best(metrics,t,np.ones(len(t),bool))
    directory=base/'raw/stats'
    directory.mkdir(exist_ok=True)
    packed=[]
    for split in phases:
        if split=='test': inputs[split]=load_group(base,split,roster[split])
        arr,digest,identity=inputs[split]
        check(identity==inputs['dev'][2], 'mixed checkpoint or source across splits')
        res,samples=summarize_group(split,roster[split],arr,best)
        res.update(source_sha256=identity[0],student_identity=identity[1],npz_sha256=digest,split_sha256=sha(base/'split.json'))
        if split=='test': res['freeze_sha256']=sha(base/'freeze.json')
        packed.extend(samples)
        save_once(directory/f'{split}.md',markdown(res))
        save_once(directory/f'{split}.json',print_json(res))
        print(split,'n',len(samples),'best',best,'MSE',{k:x['mse'] for k,x in res['all']['scores'].items()})
        if split=='dev': print(print_json(res['decision']))
    csvdata=io.StringIO(newline='')
    writer=csv.DictWriter(csvdata,fieldnames=list(packed[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(packed)
    save_once(base/'paired_windows.csv',csvdata.getvalue(),append=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('dev','test'))
    args=parser.parse_args()
    run(ROOT,args.mode)
