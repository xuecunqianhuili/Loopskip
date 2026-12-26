"""Read only the accepted R15 manifest and replay the development decisions."""
import numpy as np, torch, json, os, math, itertools, sys
from pathlib import Path
import audit_offline as old
from router import load_router,PATHS
from labels_index import sample,SUITES
from common import read,digest,canonical
R=Path.cwd(); B=R.parent/'R15'
def put(path,obj):
    path=Path(path)
    if path.exists():
        assert read(path)==obj,path
    else:old.save_proof(path,obj)

def decompose(E,E6,Eg,task,decision,proposal):
    E,E6,Eg,task,r,u=map(np.asarray,(E,E6,Eg,task,decision,proposal))
    i=np.arange(len(r)); a=r>0
    assert ((u>=1)&(u<=20)).all() and (r[a]==u[a]).all()
    e0=E[:,0];m=E[:,1:].min(1);best=np.minimum(e0,m);actual=E[i,r];switch=np.minimum(e0,E[i,u])
    terms=dict(missed=(~a)*(e0-m).clip(0),false_open=a*(m-e0).clip(0),combination=a*(actual-m),
               switch=actual-switch,proposal=switch-best)
    gap=actual-best
    assert min(x.min() for x in terms.values())>=0
    for keys in (('missed','false_open','combination'),('switch','proposal')):
        np.testing.assert_allclose(sum(terms[k] for k in keys),gap,atol=1e-14,rtol=0)
    def table(sel):
        tot=gap[sel].sum()
        def stat(x):
            z=x[sel]; n=int((z>0).sum())
            return dict(n=n,mean=float(z.mean()),conditional=float(z.sum()/n) if n else None,share=float(z.sum()/tot) if tot else None)
        j=sel&a
        d=actual[j]-e0[j]
        out=dict(n=int(sel.sum()),gap=float(gap[sel].mean()),split=int(j.sum()),win=int((d<0).sum()),loss=int((d>0).sum()),tie=int((d==0).sum()),
               terms={k:stat(x) for k,x in terms.items()})
        out['split_minus_P42']={k:float((x[i,r]-x[:,0])[j].mean()) if j.any() else None for k,x in [('E',E),('E6',E6),('Eg',Eg)]}
        return out
    return {'all':table(i>=0),**{s:table(task//10==k) for k,s in enumerate(SUITES)}}

def project(dev):
    E=dev['E'];y=dev['y'][:,1:]
    X=np.array([[j in u for j in range(1,7)] for u in PATHS[1:]],float)
    P=np.array([[set(p)<=set(u) for p in itertools.combinations(range(1,7),2)] for u in PATHS[1:]],float)
    D=np.c_[np.ones(20),X]
    resid=P-D@np.linalg.pinv(D)@P
    assert np.max(abs(D.T@resid))<1e-12
    result={};err=[]
    for name,A in [('single',D),('second',np.c_[D,P])]:
        fit=y@(A@np.linalg.pinv(A)).T
        picked=fit.argmax(1)+1
        direct=E[np.arange(len(y)),picked]; oracle=np.minimum(direct,E[:,0])
        err.append(oracle)
        result[name]=dict(rank=int(np.linalg.matrix_rank(A)),direct=float(direct.mean()),fallback=float(oracle.mean()))
    d=err[0]-err[1];rng=np.random.default_rng(16042);total=np.zeros((2000,2))
    for k in range(40):
        sel=dev['task']==k;keys,ids=np.unique(dev['ep'][sel],return_inverse=True)
        group=np.stack((np.bincount(ids,weights=d[sel]),np.bincount(ids)),1)
        total+=group[rng.integers(len(keys),size=(2000,len(keys)))].sum(1)
    ci=np.quantile(total[:,0]/total[:,1],[.025,.975])
    result.update(delta=float(d.mean()),ci95=ci.tolist(),seed=16042,reps=2000,unit='episode within task, window-weighted',pair=bool(d.mean()>0 and ci[0]>0),projection_max=float(abs(D.T@resid).max()))
    return result

def report(d,choice):
    lines=['# R15 开发集动作误差诊断','',f"第四轮共 {d['all']['split']} / 3372 窗拆分。计数仅包含分项严格为正的窗口，条件均值以此为分母。前三项与末两项分别构成同一总损失的两种分解。错过拆分只表明存在更好的组合，未必是当前提案可用。",'','|范围|分项|窗口数|全窗均值|条件均值|损失占比|','|---|---|---:|---:|---:|---:|']
    for suite,group in d.items():
        for k,label in zip(('missed','false_open','combination','switch','proposal'),('错过拆分','误开门','块组合损失','固定提案的开关损失','完美开关后的提案损失')):
            t=group['terms'][k]
            lines.append(f"|{suite}|{label}|{t['n']}|{t['mean']:.10f}|{(t['conditional'] or 0):.10f}|{(t['share'] or 0):.3%}|")
    for suite,g in d.items():
        lines.append(f"\n{suite} 拆分 {g['split']} 窗，相对 P42 胜/负/平 {g['win']}/{g['loss']}/{g['tie']}。拆分减 P42 的分量均值为 {g['split_minus_P42']}。")
    lines+=['','## 同窗完整标签投影','', '这是表达能力诊断，使用开发集已有真值，不能推断泛化能力或闭环成功率。', '','```json',json.dumps(choice,indent=2),'```']
    t=Path('tmp/diagnosis.md');t.write_text('\n'.join(lines)+'\n');t.replace('review/diagnosis.md')

def main():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    release=read(B/'plans/deployment.json')
    spec=dict(release['spec']);assert spec.pop('signature_sha256')==canonical(spec)
    for name,h in release['releases'].items():
        assert digest(B/'plans'/name)==h
        for f,v in read(B/'plans'/name).items():assert digest(B/f)==v,f
    assert spec['router_sha256']==digest(B/'weights/router.pt') and not spec['smoke']
    deploy,rep=old.verify_checkpoints(B,False)
    sets=old.raw_data(False,deploy['source'])
    train,dev=sets.values()
    old.moments(train,deploy)
    r=old.decisions(dev,deploy,B);old.check_reports(train,dev,r,rep)
    model=load_router(B/'weights/router.pt','cpu');out=[]
    with torch.inference_mode():
        for x in np.array_split(dev['x'],math.ceil(len(r)/256)):
            z=model.net((torch.from_numpy(x)-model.mean)/model.std)
            i,j,k=z[:,:6].argsort(dim=1,descending=True,stable=True)[:,:3].sort(dim=1).values.T
            out.extend(model.route.lookup[36*i+6*j+k].tolist())
    u=np.array(out);dev.update(r15=r,u15=u)
    for name,a in sets.items():
        extra={k:[] for k in ['key','row','batch','slot','E','y']}
        for f in sorted(deploy['source']['files']):
            if Path(f).parent.name!=name:continue
            with np.load(B/f,allow_pickle=False) as q:
                for k in extra:extra[k].append(q[k])
        a.update({k:np.concatenate(v) for k,v in extra.items()})
        if name=='train':assert np.array_equal([sample(k) for k in a['key']],a['u'])
        assert len(np.unique(a['ep']))=={'train':1542,'dev':170}[name]
        assert len(np.unique(a['key']))==len(a['x']) and len(set(a['task']))==40
        assert np.array_equal(a['E'],a['E6']+.1*a['Eg'])
        fn=Path('cache/'+name+'.npz');tmp=Path('tmp')/fn.name
        with tmp.open('wb') as f:np.savez(f,**a);f.flush();os.fsync(f.fileno())
        if fn.exists() and digest(fn)==digest(tmp):tmp.unlink()
        else:tmp.replace(fn)
        print(name,{k:(str(v.dtype),v.shape) for k,v in a.items()})
    assert not set(train['ep'])&set(dev['ep'])
    diag=decompose(*(dev[k] for k in ('E','E6','Eg','task','r15','u15')))
    choice=project(dev)
    vals={k:rep['methods'][k]['E'] for k in ('P42','BS2-42','Router','dev_oracle')}
    print(vals,diag['all'],choice)
    put('results/diagnosis.json',diag);put('plans/selector_choice.json',choice)
    report(diag,choice)
    put('checks/audit.json',dict(status='PASS',files={k:digest(k) for k in ('cache/train.npz','cache/dev.npz','plans/selector_choice.json','results/diagnosis.json','../R15/plans/deployment.json','../R15/DONE','checks/assets.json')},dev=vals,best_epoch=rep['best_epoch'],candidates=223802,signature=deploy['signature']))
if __name__=='__main__':main()
