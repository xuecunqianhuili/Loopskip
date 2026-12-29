"""R21B original first-plan extraction. No dev outcomes, model fits or online probes."""
import os
if os.nice(0)<15:
    os.nice(15-os.nice(0))
import io
from pathlib import Path
from hashlib import sha256
import json
import sys

from diagnose import HOME, BASE, EARLY, canon, digest, encode, save, signed, auc
import numpy as np

ARMS=('A','B','F','S')
KINDS={'A':'mother','B':'u','F':'fast','S':'slow'}
PRE=('slot','step','remaining','state','input_sha256','noise_sha256','cameras','rgb_sha256','proprio_sha256')
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
META=('root_key','split','suite','task','wave','slot','j','step','u','branch_key','key_F','key_S',
      'remaining','state','input_sha256','noise_sha256','g')
FILE='results/actions.npz'


def record(source,arm,w,j=-1):
    base=EARLY if arm in ('A','B') else BASE
    name=KINDS[arm]
    path=f'collection/mother/{w:04d}.json' if j<0 else f'collection/branch/{w:04d}_{j}_{name}.json'
    b=(base/path).read_bytes()
    assert sha256(b).hexdigest()==source['raw'][path],path
    doc=json.loads(b)
    assert doc['signature']==source['collection_signature'] and (doc['wave'],doc['j'],doc['kind'])==(w,j,name)
    assert doc['cert']==digest(base/f"checks/collection_gpu{doc['gpu']}.json")
    assert [r['slot'] for r in doc['rows']]==list(range(4))
    return doc['rows']


def extract():
    # Authenticate the two raw-file manifests against the prior signed evidence.
    proof=signed(Path('checks/data.json'))
    old=signed(EARLY/'checks/labels.json')
    new=signed(BASE/'checks/labels.json')
    assert old['signature']==proof['R17_labels'] and new['signature']==proof['R21_labels']
    index=BASE/'results/labels.npz'
    assert digest(index)==new['files']['results/labels.npz']
    with np.load(index,allow_pickle=False) as raw:
        # In particular no arrays containing terminal outcomes are read here.
        d={k:raw[k] for k in META}
    cfg=json.loads((BASE/'plans/protocol.json').read_bytes())
    assert cfg['signature']==canon(cfg['spec'])
    paths=cfg['spec']['plans']
    assert len({canon(x) for x in paths})==61
    n=len(d['branch_key'])
    assert n==len(set(d['branch_key']))==7680
    order={(int(w),int(s),int(j)):i for i,(w,s,j) in enumerate(zip(d['wave'],d['slot'],d['j']))}
    assert len(order)==n
    tr=d['split']=='train'
    assert tr.sum()==5760
    result={'branch_key':d['branch_key']}
    outcomes={k:np.full(n,-1,dtype=np.int8) for k in ARMS}
    for k in ARMS:
        result[k]=np.full((n,8,7),np.nan,dtype='<f4')
        result[k+'_commands']=np.full((n,8,7),np.nan,dtype='<f4')
        result[k+'_mask']=np.zeros((n,8),dtype=bool)
        result[k+'_length']=np.zeros(n,dtype=np.int64)
        for f in ('action_sha256','raw_sha256','normalized_sha256'):
            result[k+'_'+f]=np.full(n,'',dtype='U64')
    for w in range(640):
        moms=record(old,'A',w)
        for j in range(3):
            branches={k:record(old if k=='B' else new,k,w,j) for k in ('B','F','S')}
            for s,mom in enumerate(moms):
                i=order[w,s,j]
                step=int(d['step'][i])
                root=d['root_key'][i]
                ref=mom['plans'][step//8]
                prop=int(d['u'][i])
                assert 1<=prop<=20 and ref['proposal']==prop and ref['noise_sha256']==NOISE
                assert all(d[k][i]==ref[k] for k in ('step','remaining','state','input_sha256','noise_sha256'))
                route=dict(A=0,B=prop,F=prop+20,S=prop+40)
                for arm in ARMS:
                    origin=arm=='A'
                    row=mom if origin else branches[arm][s]
                    assert row['root_key']==root and row['start']==(0 if origin else step)
                    p=ref if origin else row['plans'][0]
                    assert all(ref[k]==p[k] for k in PRE)
                    assert p['slot']==s and s in p['active'] and p['id']==route[arm]
                    assert p['steps_slots']==paths[route[arm]]
                    if not origin:
                        sig=old['collection_signature'] if arm=='B' else new['collection_signature']
                        key='branch_key' if arm=='B' else 'key_'+arm
                        assert d[key][i]==canon([root,step,route[arm],'P42',sig])
                    a=np.asarray(p['action'],dtype='<f4')
                    assert a.shape==(8,7) and np.isfinite(a).all() and np.isin(a[:,-1],[-1.,0.,1.]).all()
                    assert sha256(a.tobytes()).hexdigest()==p['action_sha256']
                    assert not any(k in p for k in ('raw_plan','normalized','raw_action'))
                    begin=step if origin else 0
                    cmd=np.asarray(row['commands'][begin:begin+8],dtype='<f4')
                    length=len(cmd)
                    assert 1<=length<=8 and cmd.shape==(length,7) and cmd.tobytes()==a[:length].tobytes()
                    assert result[arm+'_length'][i]==0
                    result[arm][i]=a
                    result[arm+'_commands'][i,:length]=cmd
                    result[arm+'_mask'][i,:length]=True
                    result[arm+'_length'][i]=length
                    for field,raw_key in [('action_sha256','action_sha256'),('raw_sha256','raw_plan_sha256'),
                                           ('normalized_sha256','normalized_sha256')]:
                        assert len(bytes.fromhex(p[raw_key]))==32
                        result[arm+'_'+field][i]=p[raw_key]
                    if tr[i]: # Do not inspect any dev outcomes.
                        assert type(row['success']) is bool
                        outcomes[arm][i]=int(row['success'])
        if (w+1)%40==0:
            print('Validated',w+1,'waves',12*(w+1),'anchors',flush=True)
    coverage={}
    for arm in ARMS:
        a=result[arm]
        valid=result[arm+'_mask']
        cmds=result[arm+'_commands']
        length=result[arm+'_length']
        assert np.isfinite(a).all() and np.array_equal(np.isfinite(cmds).all(2),valid)
        assert np.array_equal(valid,np.arange(8)[None,:]<length[:,None])
        assert np.isnan(cmds[~valid]).all() and np.array_equal(a[valid],cmds[valid])
        assert np.all(outcomes[arm][~tr]==-1)
        coverage[arm]=dict(plans=n,missing=int((length==0).sum()),truncated=int((length<8).sum()),
                           executed=int(length.sum()),not_executed=int((8-length).sum()),
                           executed_length_histogram=np.bincount(length,minlength=9).tolist())
    return d,result,outcomes,coverage


def task_auc(score,harm,groups):
    numer=denom=0.
    for g in np.unique(groups):
        m=groups==g
        x=harm[m]
        pairs=int(x.sum())*int((~x).sum())
        if pairs:
            numer+=pairs*auc(score[m],x)
            denom+=pairs
    return numer/denom


def bootstrap(score,harm,roots,tasks):
    # Cluster bootstrap over the 48 train roots within each task. Use the full
    # root roster even when a root has no qualifying reference successes.
    rng=np.random.default_rng(42)
    order=np.argsort(score,kind='stable')
    value,first=np.unique(score[order],return_index=True)
    ids=roots[order]
    y=harm[order]
    assert tasks.shape==(40,48)
    vals=[]
    # Also bootstrap the conditional, within-task AUC. The denominator is
    # the sum of positive-negative pair counts from each sampled task.
    contrasts=[]
    for task_id in range(len(tasks)):
        group=roots//48==task_id
        pos_idx,neg_idx=group&harm,group&~harm
        if not pos_idx.any() or not neg_idx.any():
            continue
        u=score[pos_idx,None]
        v=score[neg_idx][None,:]
        contrasts.append((roots[pos_idx],roots[neg_idx],(u>v).astype(float)+.5*(u==v)))
    local=[]
    for _ in range(40):
        w=rng.multinomial(48,[1/48]*48,size=(50,40)).reshape(50,-1)
        weights=w[:,ids]
        pos=np.add.reduceat(weights*y,first,axis=1)
        neg=np.add.reduceat(weights*~y,first,axis=1)
        total=pos.sum(1)*neg.sum(1)
        pairs=(pos*(2*np.cumsum(neg,axis=1)-neg)).sum(1)
        vals.extend((pairs/(2*total)).tolist())
        hit=np.zeros(50)
        den=np.zeros(50)
        for a,b,cmp in contrasts:
            hit+=np.sum((w[:,a]@cmp)*w[:,b],axis=1)
            den+=w[:,a].sum(1)*w[:,b].sum(1)
        local.extend((hit/den).tolist())
    assert np.isfinite(vals).all() and np.isfinite(local).all()
    return np.percentile(vals,[2.5,97.5]).tolist(),np.percentile(local,[2.5,97.5]).tolist()


def analyse(d,x,y):
    m=d['split']=='train'
    idx=np.flatnonzero(m)
    info=d['g'][m]>0
    base=np.where(info,y['B'][m],y['A'][m])
    def ref(suffix):
        a,b=x['A'+suffix][m],x['B'+suffix][m]
        return np.where(info.reshape((-1,)+(1,)*(a.ndim-1)),b,a)
    # A task-stratified roster is used even when conditioning on R42 success.
    tasks=np.array([f'{a}:{b}' for a,b in zip(d['suite'][m],d['task'][m])])
    keys=d['root_key'][m]
    roster=np.array([sorted(set(keys[tasks==task])) for task in np.unique(tasks)])
    rmap={k:i for i,k in enumerate(roster.ravel())}
    roots=np.array([rmap[k] for k in keys])
    result={}
    for arm in ('F','S'):
        harm=y[arm][m]<base
        rescue=y[arm][m]>base
        legal=base==1
        nontie=harm|rescue
        assert harm.sum()==(43 if arm=='F' else 35)
        common=x[arm+'_mask'][m]&ref('_mask')
        assert common.any(1).all()
        diff=x[arm][m].astype(np.float64)-ref('').astype(np.float64)
        def rms(a,mask):
            return np.sqrt((np.square(a).mean(-1)*mask).sum(1)/mask.sum(1))
        allsteps=np.ones_like(common)
        score=dict(planned_6=rms(diff[:,:,:6],allsteps),common_6=rms(diff[:,:,:6],common),
                   first_step_6=np.sqrt(np.square(diff[:,0,:6]).mean(-1)),
                   planned_7=rms(diff,allsteps),common_7=rms(diff,common),
                   gripper_change=(diff[:,:,6]!=0).any(1).astype(float))
        data=dict(train=len(base),reference_success=int(legal.sum()),harm=int(harm.sum()),
                  rescue=int(rescue.sum()),truncated_overlap=int((common.sum(1)<8).sum()),scores={})
        for key,v in score.items():
            threshold=np.quantile(v[legal],.9)
            band=legal&(v>=threshold)
            if key=='gripper_change':
                band=legal&(v>0)
            row=dict(auc_harm=auc(v,harm),auc_harm_if_success=auc(v[legal],harm[legal]),
                     auc_harm_within_task=task_auc(v[legal],harm[legal],tasks[legal]),
                     auc_rescue_if_failed=auc(v[~legal],rescue[~legal]),
                     auc_harm_vs_rescue=auc(v[nontie],harm[nontie]),
                     auc_nontie=auc(v,nontie),harm_median=float(np.median(v[harm])),
                     safe_success_median=float(np.median(v[legal&~harm])),
                     high_n=int(band.sum()),high_harm=int(harm[band].sum()),
                     high_rate=float(harm[band].mean()) if band.any() else None,
                     rest_rate=float(harm[legal&~band].mean()))
            if key=='planned_6':
                row['auc_95'],row['within_task_95']=bootstrap(v[legal],harm[legal],roots[legal],roster)
            data['scores'][key]=row
        result[arm]=data
    return result


def note(coverage,analysis):
    lines=['# 首块命令偏移与终局风险','',
        '训练数据没有显示首块命令偏移量能稳定识别减少计算所致的终局损失。'
        '增加计算的分支在同任务内有一些排序信号，跨任务时较弱。'
        '现有证据不足以把偏移幅度直接作为终局风险的替代标签。',
        '', '## 原始数据与执行边界','',
        '按旧标签的 branch_key 顺序读取四路记录。逐文件核对 R17 与 R21 的签名清单、'
        '采集证书、根与波槽、规划步、原始块路径、分叉前状态、剩余步数、观测、初噪、动作散列和实际命令前缀。'
        'A 取 P42 母轨迹相应规划，B 取原始非空提案，F 与 S 分别取 Fast39 与 Slow45 的首次规划。',
        '',
        '| 分支 | 规划首块 | 缺失 | 执行少于八步 | 实际执行步 | 未执行尾部步 |',
        '|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        x=coverage[a]
        lines.append(f"| {a} | {x['plans']} | {x['missing']} | {x['truncated']} | {x['executed']} | {x['not_executed']} |")
    lines.extend(['',
        '[actions.npz](../results/actions.npz) 中 A、B、F、S 为已按原生夹爪协议转换的八步规划命令，'
        '形状均为 7,680 × 8 × 7。各自的 `_commands` 只保留实际执行前缀，后续位为 NaN。'
        '`_mask` 和 `_length` 分别记录有效执行位与步数。转换前连续动作及归一化输出仅存 SHA256，'
        '文件内分别保留 `_raw_sha256` 与 `_normalized_sha256`。没有恢复或填造这些连续值。',
        '',
        '## 训练根中的损失排序','',
        '分析使用全部 5,760 个训练锚点，未查询任何开发终局。按原始 g 严格大于零选 B，否则选 A，得到 42 档对照。'
        '对照成功的 5,556 个锚点中，改用 F 造成 43 次终局损失，改用 S 造成 35 次。'
        '按分支与对照之间八步规划前六维的均方根差排序，偏移越大预期风险越高。'
        '同任务 AUC 汇总任务内所有损失与保住成功样本的可比对。'
        '区间按 40 个任务分别在任务内有放回重抽 48 根，每根保留三个锚点，种子 42，2,000 次，取 2.5% 与 97.5% 分位数。',
        '',
        '| 分支 | 条件 AUC 及 95% 区间 | 同任务 AUC 及 95% 区间 | 偏移最高十分位损失 | 其余损失率 |',
        '|---|---:|---:|---:|---:|'])
    for a in ('F','S'):
        m=analysis[a]['scores']['planned_6']
        def ci(name,interval):
            lo,hi=m[interval]
            return f'{m[name]:.3f} [{lo:.3f}, {hi:.3f}]'
        lines.append(f"| {a} | {ci('auc_harm_if_success','auc_95')} | {ci('auc_harm_within_task','within_task_95')} | "
                     f"{m['high_harm']}/{m['high_n']} ({m['high_rate']:.3%}) | {m['rest_rate']:.3%} |")
    lines.extend(['',
        '| 其他偏移口径 | F 损失 AUC | S 损失 AUC |','|---|---:|---:|'])
    for key,name in [('common_6','两支实际执行的共同前缀，前六维'),('first_step_6','仅第一步，前六维'),
                     ('planned_7','八步规划，含夹爪'),('common_7','实际执行共同前缀，含夹爪'),
                     ('gripper_change','八步规划夹爪命令是否出现差异')]:
        lines.append(f"| {name} | {analysis['F']['scores'][key]['auc_harm_if_success']:.3f} | "
                     f"{analysis['S']['scores'][key]['auc_harm_if_success']:.3f} |")
    lines.extend(['',
        '共同前缀只使用两支均已执行的控制步，长度受终止时刻影响。F 与 S 分别有 '
        f"{analysis['F']['truncated_overlap']}、{analysis['S']['truncated_overlap']} 个训练锚点的共同前缀不足八步。"
        '该口径只用于核对。原始规划差本身需要同时观察两条反事实路径，只能离线用于分析或辅助监督。'
        '线上决策前无法直接获得该量。偏移与风险的相关性也不等于给策略加入辅助目标后的闭环效果。',
        '', '[签名与完整统计](../checks/actions.json)'])
    return ('\n'.join(lines)+'\n').encode()


def main(readonly):
    assert __debug__ and Path.cwd()==HOME and HOME.name=='R21B'
    print('Extracting under CPU nice',os.nice(0),'PID',os.getpid(),flush=True)
    d,x,y,coverage=extract()
    analysis=analyse(d,x,y)
    buf=io.BytesIO()
    np.savez(buf,**x)
    files={FILE:save(FILE,buf.getvalue(),readonly),
           'review/actions.md':save('review/actions.md',note(coverage,analysis),readonly)}
    with np.load(FILE,allow_pickle=False) as loaded:
        assert set(loaded.files)==set(x)
        for k,v in x.items():
            actual=loaded[k]
            assert actual.shape==v.shape and actual.dtype==v.dtype and actual.tobytes()==v.tobytes(),k
    source=['src/denseb.py','src/diagnose.py','checks/data.json','../R21/plans/protocol.json',
            '../R21/results/labels.npz','../R21/checks/labels.json','../R17/checks/labels.json']
    receipt=dict(status='PASS',source={k:digest(k) for k in source},files=files,anchors=len(d['branch_key']),
                 branch_key_sha256=canon(d['branch_key'].tolist()),coverage=coverage,train=analysis,
                 raw_values_available=False,commands='action is the planned LIBERO command after gripper conversion. '
                 'Executed prefix masked by arm_mask, remaining arm_commands are NaN.',
                 scope='All anchor plans. No dev outcomes used. Risk diagnostics on train only.',
                 bootstrap=dict(replicates=2000,seed=42,group='task then root'))
    receipt['signature']=canon(receipt)
    save('checks/actions.json',encode(receipt)+b'\n',readonly)
    assert signed(Path('checks/actions.json'))==receipt
    print('PASS',receipt['signature'],files,flush=True)


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--readonly'])
    main(bool(sys.argv[1:]))
