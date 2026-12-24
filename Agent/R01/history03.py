"""Offline, immutable audit of the pre-R01 experiment. Never imports its adapters."""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import numpy as np

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]/'experiments/2026-12-15/03-layer-skip'
R=D/'runs'
SUITES=('libero_spatial','libero_object','libero_goal')
MODES=('full4','full2','sparse','adapt')
V08='45/234/0134/035|35/2345/135/345'
MAN='22cc62e516121fe286031ee9583baf8131d9d4929aa5bc6c78cc5117e747abaf'

def read(path):
    return json.loads(path.read_text())

def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def plan(mode):
    if mode in ('sparse','adapt'): return V08
    return '|'.join(['/'.join(['012345']*(4 if mode=='full4' else 2))]*2)

def trace(mode):
    out=[]
    for step in plan(mode).split('|'):
        masks=step.split('/')
        visits=[[i,i] for i in range(3)]
        for r,mask in enumerate(masks):
            visits.extend([27-6*(len(masks)-r)+int(j),3+int(j)] for j in mask)
        visits.extend([[27,9],[28,10],[29,11]])
        assert len(visits)==(30 if mode=='full4' else 18)
        out.append(visits)
    return out

def offline(spec):
    rows=read(D/'split.json')['test']
    assert len(rows)==80 and len({r['ep'] for r in rows})==80
    names=(*MODES,'matched_g6')
    data=defaultdict(list)
    for i in range(0,80,4):
        with np.load(R/'test'/f'{i:02}.npz') as z:
            meta=json.loads(str(z['metadata']))
            assert meta['frames']==[r['idx'] for r in rows[i:i+4]]
            assert all(spec['sha256'][k]==v for k,v in meta['sig'].items())
            for n in names:
                rec=meta['log'][n]
                assert rec['plan']==plan(n) and rec['trace']==trace(n)
                assert rec['gears']==[4 if n=='full2' else 6]*2 and rec['video']==list(range(30))
            for n in (*names,'target'):
                assert z[n].shape==(4,8,7) and np.isfinite(z[n]).all()
                data[n].append(z[n].astype('float64'))
    x={n:np.concatenate(v) for n,v in data.items()}
    t=x['target']
    # Rebuild target from the prepared raw actions, independent of the NPZ predictions.
    raw=D.parents[2]/'data/prepared/libero'
    with np.load(raw/'windows.npz') as z:
        a=z['actions']
        ep=np.repeat(np.arange(len(z['episode_lengths'])),z['episode_lengths'])
    norm=read(raw/'dataset_stats.json')['action']['default']
    low,high=[np.array(norm['global_'+n],dtype='float32') for n in ('min','max')]
    scale=2/(high-low)
    offset=-1-scale*low
    for row,truth in zip(rows,t):
        start=row['idx']
        assert ep[start]==ep[start+7]==row['ep']
        assert np.array_equal(truth,a[start:start+8]*scale+offset)
    mse={n:np.square(x[n]-t).mean((1,2)) for n in names}
    lines=['|路径|MSE|平移|旋转|夹爪|夹爪符号错误|','|---|---:|---:|---:|---:|---:|']
    for n in names:
        e=np.square(x[n]-t)
        sign=((x[n][:,:,6]>0)!=(t[:,:,6]>0)).mean()
        lines.append(f'|{n}|{e.mean():.9f}|{e[:,:,:3].mean():.9f}|{e[:,:,3:6].mean():.9f}|{e[:,:,6].mean():.9f}|{sign:.6%}|')
    sw=np.any(np.diff(t[:,:,6]>0,axis=1),axis=1)
    delta=mse['sparse']-mse['full2']
    task=np.array([r['task'] for r in rows])
    assert (np.bincount(task)==2).all()
    means=np.array([delta[task==i].mean() for i in range(40)])
    ci=np.quantile(means[np.random.default_rng(151203).integers(40,size=(10000,40))].mean(1),[.025,.975])
    wins=[r['idx'] for r,y in zip(rows,delta) if y<0]
    lines+=['',f'80 个 8×7 窗，含 {sw.sum()} 个夹爪切换窗。v08 减原生 G4 为 {delta.mean():+.9f}，按 40 条指令分组重采样 10000 次的 95% 区间 [{ci[0]:+.9f}, {ci[1]:+.9f}]。胜/负/平 {sum(delta<0)}/{sum(delta>0)}/{sum(delta==0)}，胜出全局帧 {wins}。G4 与 v08 的逐窗事后下界 {np.minimum(mse["full2"],mse["sparse"]).mean():.9f}。']
    return lines

def store(db,ep,hashes):
    key=(ep['suite'],ep['task'],ep['init'])
    assert key[0] in SUITES and key[1]==0 and key[2] in (44,45,46)
    assert ep['seed']==42 and 0<ep['steps']<=400 and (ep['success'] or ep['steps']==400)
    assert len(bytes.fromhex(ep['initial']))==32
    assert hashes.setdefault(key,ep['initial'])==ep['initial']
    k=key+(ep['policy'],)
    assert k not in db and ep['policy'] in MODES
    db[k]=ep

def serial(spec,hashes):
    db={}
    for p in sorted((R/'rollout').glob('*.json')):
        ep=read(p)
        store(db,ep,hashes)
        assert ep['manifest_sha256']==MAN and ep['commit']==spec['commit']
        assert ep['plans']==len(ep['rows'])==(ep['steps']+7)//8
        for i,r in enumerate(ep['rows']):
            assert r['step']==i*8 and r['plan']==plan(ep['policy']) and r['trace']==trace(ep['policy'])
            assert r['video']==list(range(30)) and len(r['executed'])==min(8,ep['steps']-8*i)
            assert r['done']==(ep['success'] and i+1==ep['plans'])
        ep['executed']=np.concatenate([r['executed'] for r in ep['rows']])
    assert len(db)==25
    return db

def parallel(hashes):
    db={}
    lines=['|队列|eval_id|提交|成功|失败|错误|未提交（已领/未领）|原生步|','|---|---|---:|---:|---:|---:|---:|---:|']
    for d in sorted((R/'harness').glob('wave[123]')):
        cfg=read(d/'config.json')
        jobs=cfg['jobs']
        assert cfg['frozen']==MAN and len(jobs)==12
        shard=read(next(d.glob('shards-*.json')))
        eid=shard['eval_id']
        assert shard['jobs']==jobs
        path=d/f'recording-{eid}.sqlite'
        assert path.exists() and not Path(str(path)+'-wal').exists()
        calls=defaultdict(list)
        for line in (d/'batches.jsonl').read_text().splitlines():
            b=json.loads(line)
            assert b['batch']==len(b['requests'])==len({r['session'] for r in b['requests']})
            assert b['video']==list(range(30))
            for m,g in b['groups'].items():
                assert g['trace']==trace(m)
                for i in g['ids']:
                    req=b['requests'][i]
                    assert req['policy']==m
                    calls[req['name']].append(req)
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
            c.row_factory=sqlite3.Row
            assert c.execute('pragma quick_check').fetchone()[0]=='ok'
            assert c.execute('select eval_id from run_metadata').fetchone()[0]==eid
            meta=json.loads(c.execute('select metadata from eval_metadata').fetchone()[0])
            assert meta['mode']=='sync' and meta['config']['params']['jobs']==jobs
            assert meta['harness_version']=='0.8.1.dev3+ga7d3f9d7f'
            q=list(c.execute('select * from work_queue order by item'))
            result=list(c.execute('select * from episode_results'))
            assert len(q)==12 and [r['task_idx'] for r in q]==list(range(12))
            done={jobs[r['item']]['name'] for r in q if r['done']}
            assert len(done)==len(result) and done=={r['task_name'] for r in result}
            assert done=={p.stem for p in (d/'episodes').glob('*.json')}
            for row in result:
                name=row['task_name']
                ep=read(d/'episodes'/(name+'.json'))
                ctx=json.loads(row['context'])
                assert all(ep[k]==ctx[k]==v for k,v in jobs[ctx['task_idx']].items())
                assert row['status']==('success' if ep['success'] else 'fail') and not row['failure_reason']
                assert ep['steps']==row['steps'] and ep['success']==json.loads(row['metrics'])['success']==ep['done']
                history=list(c.execute('select step_id, fields from step_rows where sid=? and eid=? order by step_id',(row['sid'],row['eid'])))
                assert [r[0] for r in history]==list(range(ep['steps']))
                cmds=np.array([json.loads(r[1])['action'] for r in history])
                assert np.array_equal(cmds,ep['executed'])
                calls[name]=[r for r in calls[name] if r["session"]==row["sid"]]
                assert [r['step'] for r in calls[name]]==list(range(0,ep['steps'],8))
                assert len({r['session'] for r in calls[name]})==1
                assert np.array_equal(cmds,np.concatenate([r['commands'] for r in calls[name]])[:ep['steps']])
                store(db,ep,hashes)
            steps=c.execute('select count(*) from step_rows').fetchone()[0]
            assert steps==sum(r['steps'] for r in result)
            counts=[sum(r['status']==s for r in result) for s in ('success','fail','error')]
            unclaimed=sum(r['shard_id'] is None for r in q)
            lines.append(f'|{d.name}|{eid}|{len(done)}/12|{counts[0]}|{counts[1]}|{counts[2]}|{12-len(done)-unclaimed}/{unclaimed}|{steps}|')
    return db,lines

def main():
    spec=read(R/'frozen.json')
    assert spec['plan']==V08 and digest(R/'frozen.json')==MAN
    for f,h in spec['sha256'].items(): assert digest(D/f)==h,f
    lines=['# 03 历史独立复核','',f'只读 {D}。epoch 05，8/8，整次规划两步，完整视觉。冻结文件 {MAN}，内部 {len(spec["sha256"])} 项校验通过。v08 的 {V08} 在全部测试批次记录为 [6,6]，两步都用 G6 调制。逐步比对完整的物理块及视觉槽序。历史未测 v08 G4。','']
    lines+=offline(spec)
    hashes={}
    old=serial(spec,hashes)
    new,sql=parallel(hashes)
    lines+=['','## 03 历史同步 harness 0.8.1.dev3+ga7d3f9d7f','']+sql
    lines+=['','按套件、任务0、初态和稳定后状态哈希核对。记录中的哈希来自 30 个空动作后 float64 模拟状态，原始状态未存，故只校验哈希一致性。已提交 17/36，缺 19，未落库的部分轨迹不计。SQLite 逐步动作、任务 JSON 和批命令互相一致。各格为串行步数/并行步数，缺项记 –，未成功记 ×。','','|套件|初态|full4|full2|sparse|adapt|状态哈希|','|---|---:|---:|---:|---:|---:|---|']
    paired=[[],[]]
    def show(d,k):
        return str(d[k]['steps'])+('' if d[k]['success'] else '×') if k in d else '–'
    for suite in SUITES:
        for init in (44,45,46):
            key=(suite,0,init)
            for j,d in enumerate((old,new)):
                if all((*key,m) in d for m in MODES): paired[j].append(key)
            cells=[show(old,key+(m,))+'/'+show(new,key+(m,)) for m in MODES]
            lines.append('|'+ '|'.join([suite,str(init),*cells,hashes.get(key,'–')])+'|')
    lines+=['','|历史记录|完整四策略组|full4|full2|sparse|adapt|','|---|---:|---:|---:|---:|---:|']
    for i,(title,d) in enumerate([('串行',old),('并行',new)]):
        for only in (True,False):
            cells=[]
            for m in MODES:
                vals=[r['success'] for k,r in d.items() if k[-1]==m and (not only or k[:-1] in paired[i])]
                cells.append(f'{sum(vals)}/{len(vals)}')
            lines.append('|'+ '|'.join([title+('完整配对' if only else '含零散记录'),str(len(paired[i])),*cells])+'|')
    common=sorted(old.keys()&new.keys())
    gaps=[np.max(np.abs(old[k]['executed'][:8]-new[k]['executed'][:8])) for k in common]
    lines+=['',f'两来源同策略同初态同哈希共 {len(common)} 局，首组命令最大差 {max(gaps):.9g}。其中 {sum(old[k]["steps"]!=new[k]["steps"] for k in common)} 局终止步数改变，{sum(old[k]["success"]!=new[k]["success"] for k in common)} 局成败改变。两来源分母不可相加。串行仅失败 Object 0/45 full2，400 步超时，该策略该局并行未提交。']
    text='\n'.join(lines)+'\n'
    out=HERE/'history03.md'
    more=['','## 串行与并行的首个不同命令（步、维度从零起）','','|套件/初态/策略|首差步|首差维|绝对差|首组8步最大差|夹爪方向首差步|','|---|---:|---:|---:|---:|---:|']
    for k in common:
        x=old[k]['executed']
        y=np.asarray(new[k]['executed'])
        n=min(len(x),len(y))
        diff=np.abs(x[:n]-y[:n])
        i,j=np.argwhere(diff>0)[0]
        grip=np.flatnonzero(diff[:,6])
        more.append(f'|{k[0]}/{k[2]}/{k[3]}|{i}|{j}|{diff[i,j]:.9g}|{diff[:8].max():.9g}|{grip[0] if grip.size else "–"}|')
    more+=['','Object 0/46 full2 首条命令已偏离，第 120 步夹爪方向不同，终止步 129 对 128。无法由保存的命令反推首个有差的中间激活。wave1 的 Spatial 0/44 full4 与 Object 0/44 adapt 服务日志另有未提交的早期会话，以上按 SQLite 对应 sid 保留提交记录。']
    text+='\n'.join(more)+'\n'
    previous=out.read_text() if out.exists() else ''
    assert text.startswith(previous)
    if len(previous)<len(text):
        with out.open('a') as f: f.write(text[len(previous):])
    print(text)

if __name__=='__main__': main()
