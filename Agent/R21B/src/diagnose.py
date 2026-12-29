"""Read-only R17/R21 train/dev evidence audit and grouped diagnostics.
No official trajectories. No candidate comparison or deployed parameters.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HOME = Path(__file__).resolve().parents[1]
BASE = Path('../R21')
EARLY = Path('../R17')
ARCHIVE = {'R17':'2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77',
           'R21':'1d1aff65ce9c86cc80a7ac949c35e440a093c4672f43adbd0b2550a718981127'}
OLD = ('old21.py', 'labels21.py', 'control_audit21.py')
K = 6
sys.path.insert(0, str(BASE.resolve()/'src'))


def read(p):
    return json.loads(Path(p).read_bytes())


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def canon(x):
    return sha256(encode(x)).hexdigest()


def signed(p):
    obj = read(p)
    exclude = ['signature','router_sha256'] if p.name=='deployment.json' else ['signature']
    assert obj.get('status','PASS')=='PASS' and obj['signature']==canon({k:v for k,v in obj.items() if k not in exclude}),p
    return obj


def verify(root, files):
    for k,v in files.items():
        assert digest(root/k)==v, (root,k)


def save(path, data, readonly):
    p=Path(path).resolve()
    assert p.is_relative_to(HOME)
    if not readonly and not p.exists():
        with tempfile.NamedTemporaryFile(prefix='.diagnosis.',dir=p.parent,delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(f.name,p)
        except FileExistsError:
            pass
        finally:
            os.unlink(f.name)
    assert p.read_bytes()==data,('immutable output changed',path)
    return digest(p)


def tab(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def replay():
    # The historical verifiers require cwd=R21. Each is strictly --readonly.
    # The isolation check uses pre-existing quarantine fingerprints only.
    env=dict(os.environ, PYTHONPATH=':'.join(str((HOME.parent/x/'src')) for x in ('R21','R17','R16')),
             PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(HOME/'tmp'))
    for f in OLD:
        subprocess.run([sys.executable,'-u','-B','src/'+f,'--readonly'],env=env,cwd=BASE,check=True)


def arrays(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def evidence(recompute):
    print('R21B data diagnosis pid',os.getpid(),flush=True)
    if recompute:
        replay()
    else:
        lines=Path('logs/diagnosis.raw.log').read_text().splitlines()
        assert lines[-1]=='PASS' and all('begin '+f in lines for f in OLD)
        assert all(any(line.startswith(marker) for line in lines) for marker in (
            'old PASS ', 'labels PASS ', 'checks/control_audit.json PASS '))
    old=signed(BASE/'checks/old.json')
    labels=signed(BASE/'checks/labels.json')
    r17=signed(EARLY/'checks/labels.json')
    audit=signed(BASE/'checks/control_audit.json')
    dep=signed(BASE/'plans/deployment.json')
    fit=signed(BASE/'checks/fit.json')
    assert audit['mismatches']==0 and audit['pairs']==141
    assert labels['old']==old['signature'] and canon(r17['raw'])==old['raw_manifest_sha256']
    assert old['disjoint']['collisions']==0 and old['disjoint']['official']==2000
    assert old['numerical']['decision_mismatches']==0 and old['numerical']['cpu_recomputed']==7680
    assert old['router_sha256']==dep['parent_sha256']==ARCHIVE['R17']
    assert dep['router_sha256']==ARCHIVE['R21'] and dep['fit_signature']==fit['signature']
    for r,v in ARCHIVE.items():
        assert digest(HOME.parent/r/'weights/router.pt')==v
    verify(HOME.parent,old['source'])
    for root,obj in [(EARLY,r17),(BASE,old),(BASE,labels),(BASE,dep),(BASE,audit)]:
        for field in (['files','raw'] if obj is old else ['source','files','raw']):
            verify(root,obj.get(field,{}))
    assert labels['anchors']==7680 and labels['branches']==15360
    print('Source and intervention hashes PASS',len(r17['raw']),len(labels['raw']),flush=True)
    d=arrays(BASE/'results/labels.npz')
    p=arrays(BASE/'results/fit_predictions.npz')
    z=arrays(EARLY/'results/labels.npz')
    for k in ('branch_key','split','u','g','plans'):
        assert np.array_equal(p[k],d[k]),k
    for k in ('root_key','slot','wave','j','step','u','suite','split','q','h','branch_key'):
        assert np.array_equal(d[k],z[k]),k
    assert np.array_equal(z['task_id'],d['task']) and np.array_equal(z['R0'],d['R_A'])
    assert np.array_equal(z['R'],d['R_B']) and np.array_equal(z['R0']+z['y'],d['R_B'])
    assert np.array_equal(np.where(d['g']>0,d['R_B'],d['R_A']),d['R_42'])
    assert np.array_equal(np.maximum(d['g'],0),p['q42'])
    assert np.array_equal(d['g']>0,p['proposal_accepted'])
    assert all(np.isin(d[k],[0,1]).all() for k in ('R_A','R_B','R_F','R_S','R_42'))
    assert len(set(zip(d['root_key'],d['step'])))==len(d['g'])==7680
    assert len(set(d['branch_key'])|set(d['key_F'])|set(d['key_S']))==3*7680
    assert not set(d['root_key'][d['split']=='train']).intersection(d['root_key'][d['split']=='dev'])
    for name in ('F','S'):
        assert np.array_equal(d['R_'+name]-d['R_A'],d['y_'+name])
        assert np.array_equal(d['R_'+name]-d['R_42'],d['d_'+name])
    roots=[json.loads(line) for line in (EARLY/'plans/roots.jsonl').read_bytes().splitlines()]
    assert len(roots)==len(set(d['root_key']))==2560
    bykey={r['root_key']:r for r in roots}
    assert len(bykey)==2560
    for i,key in enumerate(d['root_key']):
        r=bykey[key]
        assert r==roots[4*d['wave'][i]+d['slot'][i]]
        assert all(r[k]==d[k][i] for k in ('suite','slot','split','root_index','limit'))
        assert r['task_id']==d['task'][i] and d['k'][i]==3
        a,b,t=int(d['j'][i]),int(d['step'][i])//8,int(d['T'][i])
        lo,hi=a*t//3,(a+1)*t//3
        assert d['plans'][i]==hi-lo and b==lo+int(canon([17043,key,a]),16)%(hi-lo)
        assert d['remaining'][i]==d['limit'][i]-8*b
        for k,offset in [('branch_key',0),('key_F',20),('key_S',40)]:
            sig=r17['collection_signature'] if offset==0 else labels['collection_signature']
            assert d[k][i]==canon([key,8*b,int(d['u'][i])+offset,'P42',sig])
    dev_by_key={r['root_key']:r for r in roots if r['split']=='dev'}
    waves=read('plans/dev.json')['waves']
    assert len(waves)==160 and len(dev_by_key)==640
    for wave in waves:
        assert len(wave['slots'])==4
        for s,x in enumerate(wave['slots']):
            assert x['slot']==s and x['split']=='dev'
            assert x['native_root']==dev_by_key.pop(x['root_key'])==roots[4*x['source_wave']+s]
    assert not dev_by_key
    assert np.array_equal(np.where(d['g']>0,d['R_B'],d['R_A']),d['R_42'])
    from fit21 import predict
    assert np.array_equal(predict(p['q39'],p['q42'],p['q45'],dep['eta']),p['choice'])
    files=['src/diagnose.py','plans/dev.json']+[str(BASE/f) for f in (
         'checks/old.json','checks/labels.json','checks/control_audit.json',
         'plans/deployment.json','checks/fit.json','weights/router.pt','results/labels.npz',
         'results/labels.csv','results/fit_predictions.npz','results/offline.csv')]+[
         str(EARLY/f) for f in ('checks/labels.json','weights/router.pt','plans/roots.jsonl',
                               'plans/anchors.jsonl','plans/branches.jsonl','results/labels.npz')]
    proof=dict(anchors=7680,roots=2560,branches=15360,source={f:digest(f) for f in files},
               old_router=ARCHIVE,disjoint=old['disjoint'],gate=old['numerical'],
               R17_files=len(r17['raw']),R21_files=len(labels['raw']),R17_manifest=canon(r17['raw']),
               R21_manifest=canon(labels['raw']),R21_control_pairs=audit['pairs'],dev_waves=len(waves),
               R21_signature=dep['signature'],R21_labels=labels['signature'],R17_labels=r17['signature'])
    return d,p,proof


def describe(d,split):
    a,b,c=d['R_F'],d['R_42'],d['R_S']
    root=d['root_key']
    def event(m):
        return dict(anchors=int(m.sum()),roots=len(set(root[m])),represented_plans=int(d['plans'][m].sum()))
    n=len(root)
    quota={'train':48,'dev':16}[split]
    assert n==120*quota and len(set(root))==40*quota and np.all(d['q']==1./n)
    assert np.all(root.reshape(-1,3)==root[::3,None]) and np.array_equal(d['T'][::3],d['plans'].reshape(-1,3).sum(1))
    out=dict(anchors=n,roots=len(set(root)),represented_plans=int(d['plans'].sum()),
             any_new_vs_42=event((a!=b)|(c!=b)),fast_harms=event(a<b),fast_rescues=event(a>b),
             fast_safe_success=event((a==b)&(b==1)),fast_tied_failure=event((a==b)&(b==0)),
             fast_no_harm=event(a>=b),slow_rescues=event(c>b),slow_harms=event(c<b),
             slow_tied_success=event((c==b)&(b==1)),slow_tied_failure=event((c==b)&(b==0)),
             shared_rescues=event((c>b)&(a>b)),only_slow=event((c>b)&(a==b)),
             ties=event((a==b)&(b==c)),joint={})
    for x,y,z in itertools.product([0,1],repeat=3):
        out['joint'][f'{x}{y}{z}']=event((a==x)&(b==y)&(c==z))
    assert sum(v['anchors'] for v in out['joint'].values())==n
    return out


def fold_ids(d):
    # Six equal folds by immutable root, blocked by original task and slot.
    groups=defaultdict(set)
    for suite,task,slot,key in zip(d['suite'],d['task'],d['slot'],d['root_key']):
        groups[suite,task,slot].add(key)
    assert len(groups)==160 and all(len(v)==12 for v in groups.values())
    fold={key:j%K for v in groups.values()
          for j,key in enumerate(sorted(v,key=lambda q:canon(['R21B-diagnostic',q])))}
    assert len(fold)==1920
    return np.array([fold[k] for k in d['root_key']])


def ridge(d,mask):
    # One solver with independent response columns for the archived heads and
    # a diagnostic of generic P42 failure risk. No candidate is created.
    h=d['h'].astype(np.float64)
    x=h[mask]
    mu=x.mean(0)
    z=(h-mu)/np.maximum(np.sqrt(((x-mu)**2).mean(0)),1e-6)
    z=np.column_stack((z,np.ones(len(h))))
    y=np.column_stack((d['R_B']-d['R_A'],d['y_F'],d['y_S'],1-d['R_A'])).astype(np.float64)
    X=z[mask]
    mat=X.T@X/len(x)+np.diag([1.]*64+[0.])
    rhs=X.T@y[mask]/len(x)
    theta=np.linalg.solve(mat,rhs)
    assert np.max(np.abs(mat@theta-rhs))<1e-10
    return (z@theta).astype(np.float32)


def auc(score,label):
    positive,negative=score[label],np.sort(score[~label])
    assert positive.size and negative.size
    return float((np.searchsorted(negative,positive,'left')+np.searchsorted(negative,positive,'right')).mean()/(2*len(negative)))


def outcomes(d,choice,gate):
    ref=np.where(gate>0,d['R_B'],d['R_A'])
    actual=np.where(choice==39,d['R_F'],np.where(choice==45,d['R_S'],ref))
    return actual-ref


def evaluate(d,choice,gate):
    delta=outcomes(d,choice,gate)
    mass=d['plans']
    return dict(wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                win_roots=len(set(d['root_key'][delta>0])),loss_roots=len(set(d['root_key'][delta<0])),
                win_mass=int(mass[delta>0].sum()),loss_mass=int(mass[delta<0].sum()),
                root_pp=float(100*delta.mean()),request_pp=float(100*(delta@mass)/mass.sum()),
                root_length_pp=float(100*(delta@d['T'])/(3*mass.sum())),
                budget=float((choice@mass)/mass.sum()),tiers=[int((choice==b).sum()) for b in (39,42,45)])


def metrics(d,pred,choice):
    g,f,s,risk=pred.T
    ref=np.where(g>0,d['R_B'],d['R_A'])
    out=evaluate(d,choice,g)
    out['failure_auc']=auc(risk,d['R_A']==0)
    for name,q in [('F',f),('S',s)]:
        target=d['R_'+name]-ref
        diff=q-np.maximum(0,g)
        nz=target!=0
        fail=ref==0
        out[name]=dict(
            harm_auc_given_42_success=auc(-diff[~fail],target[~fail]<0),
            rescue_auc_given_42_failure=auc(diff[fail],target[fail]>0),
            harm_auc=auc(-diff,target<0),rescue_auc=auc(diff,target>0),
            sign_auc_nonties=auc(diff[nz],target[nz]>0),nonzero=int(nz.sum()),
            zero_relative_mse_skill=float(1-np.sum((diff-target)**2)/np.sum(target**2)))
    return out


def grouped(d,p):
    from fit21 import calibrate,predict
    folds=fold_ids(d)
    full=ridge(d,np.ones(len(folds),bool))
    archive=np.column_stack((d['g'],p['q39'],p['q45'],full[:,3]))
    max_error=np.max(abs(full-archive),axis=0)
    assert np.all(max_error<1e-7)
    oof=np.zeros_like(full)
    choices={name:np.zeros(len(folds),dtype=int) for name in ('frozen_g','held_out_g')}
    stats=[]
    for k in range(K):
        test=folds==k
        fit=~test
        assert int(test.sum())==960 and not set(d['root_key'][test])&set(d['root_key'][fit])
        r=ridge(d,fit)
        oof[test]=r[test]
        for name,g in [('frozen_g',d['g']),('held_out_g',r[:,0])]:
            scores=(r[:,1],np.maximum(g,0),r[:,2])
            # In-fold predicted request counts only. No new dev calibration.
            cal=calibrate(*(a[fit] for a in scores),d['plans'][fit])
            choice=predict(*(a[test] for a in scores),cal['eta'])
            choices[name][test]=choice
            stats.append(dict(fold=k,diagnostic=name,roots=len(set(d['root_key'][test])),
                              train_predicted_mean=cal['dev_mean'],eta=cal['eta'],
                              **evaluate({k:v[test] for k,v in d.items()},choice,g[test])))
    fixed=oof.copy()
    fixed[:,0]=d['g']
    result=dict(folds=K,method='6 folds stratified by task and physical slot, ordered by sha256(["R21B-diagnostic",root_key]); train only',
                columns=['R_B-R_A','R_F-R_A','R_S-R_A','1-R_A'],folds_detail=stats,
                full_cpu_vs_archived_max_abs=max_error.tolist(),
                in_sample=metrics(d,archive,p['choice']),frozen_g=metrics(d,fixed,choices['frozen_g']),
                held_out_g=metrics(d,oof,choices['held_out_g']))
    rows=[]
    for i in range(len(folds)):
        rows.append(dict(root_key=str(d['root_key'][i]),branch_key=str(d['branch_key'][i]),fold=int(folds[i]),
                         g=float(d['g'][i]),g_oof=float(oof[i,0]),F_oof=float(oof[i,1]),S_oof=float(oof[i,2]),
                         failure_oof=float(oof[i,3]),d_F=int(d['d_F'][i]),d_S=int(d['d_S'][i]),
                         frozen_g_tier=int(choices['frozen_g'][i]),held_out_g_tier=int(choices['held_out_g'][i])))
    return result,rows


def contributions(d,p,split):
    delta=outcomes(d,p['choice'],d['g'])
    n=len(delta)
    total=int(d['plans'].sum())
    data=evaluate(d,p['choice'],d['g'])
    data['length_effect_pp']=data['root_length_pp']-data['root_pp']
    data['segment_rounding_pp']=data['request_pp']-data['root_length_pp']
    rows=[]
    for i in range(n):
        rows.append(dict(split=split,root_key=d['root_key'][i],branch_key=d['branch_key'][i],
                         suite=d['suite'][i],task=d['task'][i],slot=d['slot'][i],j=d['j'][i],
                         step=d['step'][i],mother_plans=d['T'][i],segment_plans=d['plans'][i],
                         F=d['R_F'][i],R42=d['R_42'][i],S=d['R_S'][i],
                         old_tier=p['choice'][i],difference=delta[i],
                         root_pp=float(100*delta[i]/n),request_pp=float(100*delta[i]*d['plans'][i]/total)))
    with (BASE/'results/offline.csv').open() as f:
        for row in csv.DictReader(f):
            if row['split']==split and row['method']=='Adaptive':
                assert abs(float(row['gain_42'])*100-data[row['weighting']+'_pp'])<1.e-10
    return data,rows


def markdown(res):
    t,v=res['train'],res['dev']
    z=res['representation']
    m=res['attribution']['dev']
    lines=[
        '# R21B · 旧标签与监督信号诊断',
        '',
        '训练集中仅 3 个锚点出现 Slow 独有挽回。门隐层可以识别部分 P42 失败风险，'
        '原线性头在未参与本折拟合的根上没有呈现稳定的相对收益排序。'
        '旧开发集的请求加权正收益集中在一条长母轨迹上。',
        '',
        '## 1　标签与预算价值',
        '',
        '重放 R17、R21 原始记录的只读核验程序，并复核原生初始化哈希隔离、根、锚点、原槽、起始状态、'
        '输入、初噪、首块路径、命令、P42 后缀和终局。R17 与 R21 的 7,680 个锚点逐条对应。'
        '训练有 1,920 根，开发有 640 根。全部根与 2,000 个官方初态的隔离指纹均无碰撞。'
        '诊断未读取正式评测的逐局结果、请求或轨迹。R21B 开发计划的 160 波逐槽核对原生开发根。',
        '',
        'F、42、S 依次表示在母轨迹的同一观测上只干预一次的终局成功位。'
        '42 档按封版 R17 的原始线性输出严格大于零采用 B，否则采用 A。'
        '各分支之后均按自身观测恢复 P42。每个事件按根取并集，各事件可以共享根。',
        '',
        '| F / 42 / S | 解释 | 训练锚点 / 根 | 开发锚点 / 根 |',
        '|---|---|---:|---:|']
    meanings=['三档均失败','只有 S 挽回','只有 42 成功','少算失败，增算持平',
              '只有 F 挽回','F 和 S 均可挽回','少算保持成功，增算失败','三档均成功']
    for i,note in enumerate(meanings):
        k=f'{i:03b}'
        x,y=t['joint'][k],v['joint'][k]
        lines.append(f"| {' / '.join(k)} | {note} | {x['anchors']} / {x['roots']} | {y['anchors']} / {y['roots']} |")
    lines.extend(['',
        f"5,760 个训练锚点中，F 或 S 与 42 的结果出现差异的有 {t['any_new_vs_42']['anchors']} 个，"
        f"来自 {t['any_new_vs_42']['roots']} 根。F 导致 {t['fast_harms']['anchors']} 次损失，"
        f"保住 {t['fast_safe_success']['anchors']} 次成功，另挽回 {t['fast_rescues']['anchors']} 次失败。"
        f"S 能挽回 {t['slow_rescues']['anchors']} 次，其中 {t['shared_rescues']['anchors']} 次 F 也能挽回。"
        f"S 还使 {t['slow_harms']['anchors']} 次成功转为失败。",
        '',
        f"三档同胜 {t['joint']['111']['anchors']} 次，这些样本支持学习在哪些情况下少算仍能成功。"
        f"三档同败 {t['joint']['000']['anchors']} 次，这些样本提示困难状态中额外三块可能仍不足以改变结局。"
        '同一锚点只有一次共同初噪和一次终局观测，不能将平局解释为该状态下的确定性保证。',
        '',
        '## 2　门隐层能否判断相对价值',
        '',
        '仅使用训练根。按任务与原槽分层，每层 12 根，按固定哈希排序后均分六折，每折留出 320 根。'
        '每根的三个锚点进入同一折。冻结 64 维门隐层，用折内数据做加权标准化并按原系数 1.0 解带截距的岭回归。'
        'F、S 的目标仍是各自相对 A 的终局差。另以 1−A 为诊断目标检验一般失败风险。'
        '所有诊断均使用固定配置，不导出候选权重。',
        '',
        '先固定原 g，以对应真实的 42 档标签。原 g 拟合过这些训练根，故另作一次同折重算 g 的敏感性检查。'
        '后者的 42 参考也随折变化。折外诊断仅用各折训练部分的预测与请求数校准预算，'
        '拟合内报告沿用旧 R21 封版 η。档位比例和实际均算可以不同。'
        '分数诊断使用未经 η 调整的 F、S 预测值各自减去 max(0,g)。',
        '',
        '| 诊断 | P42 失败 AUC | F / S 非平局方向 AUC | 42 成功时 F / S 损失 AUC | 42 失败时 F / S 挽回 AUC |',
        '|---|---:|---:|---:|---:|'])
    modes=[('in_sample','训练拟合内'),('frozen_g','按根折外，固定 g'),('held_out_g','按根折外，连同 g 重算')]
    for key,title in modes:
        a=z[key]
        def pair(k):
            return f"{a['F'][k]:.3f} / {a['S'][k]:.3f}"
        lines.append(f"| {title} | {a['failure_auc']:.3f} | {pair('sign_auc_nonties')} | "
                     f"{pair('harm_auc_given_42_success')} | {pair('rescue_auc_given_42_failure')} |")
    lines.extend(['','| 诊断 | 挽回 / 损失 | 按根差值（百分点） | 按请求差值（百分点） | 请求均算 |','|---|---:|---:|---:|---:|'])
    for key,title in modes:
        a=z[key]
        lines.append(f"| {title} | {a['wins']} / {a['losses']} | {a['root_pp']:+.4f} | {a['request_pp']:+.4f} | {a['budget']:.4f} |")
    lines.extend(['',
        'AUC 按锚点计算，分数相同计半。方向 AUC 仅比较挽回与损失，条件损失及挽回 AUC 同时使用相应平局。'
        '折外的一般失败风险排序仍有信号，原始相对收益分数的方向排序则明显回落。'
        '非平局样本很少且同根相关，这些观察没有证明更换表征必然有效，也无法单独区分表征、监督稀缺和目标的影响。',
        '',
        '## 3　单次干预与闭环的差距',
        '',
        f"旧 R21 的开发集只有 {m['wins']+m['losses']} 个非零锚点。"
        '一次母轨迹失败在同一条 Long 根的早、晚两个锚点被 S 挽回，该根共 88 次规划。'
        '两个锚点分别代表 29、30 个请求。损失发生在三条不同的根，分别代表 4、5、17 个请求。'
        '这五项保留在完整明细中，均不用于挑选样本或调节预算。',
        '',
        f"- 根内等权再等权平均各根为 (2−3) / 1,920，即 {m['root_pp']:+.4f} 个百分点。",
        f"- 若仅按根的规划总数加权，仍将该根质量等分三段，得到 {m['root_length_pp']:+.4f} 个百分点。"
        f"母轨迹长短带来 {m['length_effect_pp']:+.4f} 个百分点的变化。",
        f"- 按实际分段请求加权为 (59−26) / 12,796，即 {m['request_pp']:+.4f} 个百分点。"
        f"分段整数取整再贡献 {m['segment_rounding_pp']:+.4f} 个百分点。",
        '',
        '两次挽回仅对应一个独立根。若早段的决策改变轨迹，晚段观测也可能消失。'
        '把两次收益相加不能预测该局可以获胜几次。逐锚点事后择优也无法界定在线策略的成功率上限。',
        '',
        '本轮可检验的假设是先识别少算仍可保住成功的状态，再判断增加三块相对当前 42 档是否有独立价值。'
        '一般失败风险高本身不足以支持增加预算。应在隔离开发闭环中按相同初态配对，'
        '分别核验逐局损益、实际预算与请求分布，避免以长度加权的离线增益代替闭环成功率。',
        '',
        '[逐锚点贡献](../results/diagnosis_contributions.csv) · [折外诊断](../results/diagnosis_oof.csv) · '
        '[统计与口径](../results/diagnosis.json) · [数据签名](../checks/data.json)'])
    return ('\n'.join(lines)+'\n').encode()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--readonly',action='store_true')
    parser.add_argument('--replay',action='store_true',help='repeat historical raw verifier passes in addition to manifest checks')
    args=parser.parse_args()
    assert __debug__ and Path.cwd()==HOME and HOME.name=='R21B'
    d,p,proof=evidence(args.replay or not Path('logs/diagnosis.raw.log').exists())
    res=dict(order=['R_F','R_42','R_S'],attribution={})
    contribution=[]
    for split in ('train','dev'):
        use=d['split']==split
        u={k:v[use] for k,v in d.items()}
        v={k:x[use] for k,x in p.items()}
        res[split]=describe(u,split)
        a,rows=contributions(u,v,split)
        res['attribution'][split]=a
        contribution.extend(rows)
        if split=='train':
            res['representation'],oof=grouped(u,v)
        else:
            wins=sorted(x['segment_plans'] for x in rows if x['difference']==1)
            losses=sorted(x['segment_plans'] for x in rows if x['difference']==-1)
            assert wins==[29,30] and losses==[4,5,17] and a['win_roots']==1 and a['loss_roots']==3
            assert all(x['suite']=='libero_10' and x['mother_plans']==88 and x['old_tier']==45
                       for x in rows if x['difference']==1)
    assert [res['train'][k]['anchors'] for k in ('any_new_vs_42','slow_rescues','shared_rescues','only_slow')]==[93,14,11,3]
    assert res['train']['any_new_vs_42']['roots']==84
    outputs={'results/diagnosis.json':encode(res)+b'\n','results/diagnosis_contributions.csv':tab(contribution),
             'results/diagnosis_oof.csv':tab(oof),'review/diagnosis.md':markdown(res)}
    proof.update(train=res['train'],dev=res['dev'],status='PASS',
                 files={k:save(k,v,args.readonly) for k,v in outputs.items()})
    proof['signature']=canon(proof)
    save('checks/data.json',encode(proof)+b'\n',args.readonly)
    assert signed(Path('checks/data.json'))==proof
    print('Old evidence and diagnostics PASS',proof['signature'],res['attribution'],flush=True)


if __name__=='__main__':
    main()
