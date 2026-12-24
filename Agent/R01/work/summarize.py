"""Recompute paired effects from raw actions, never from aggregate logs."""
from pathlib import Path
import csv,json,os,sys,hashlib
import numpy as np
R=Path(os.environ['R'])
paths=['A','B','C','D','G6','v05','v10']
sets={'K2/4 G4':['A','C'],'K2/4 G6':['B','D'],'native-v08':['A','D'],'K4 G6':['D','v05','v10']}
def csvout(path,rows):
    with (R/path).open('w',newline='') as f:
        dw=csv.DictWriter(f,rows[0].keys());dw.writeheader();dw.writerows(rows)
def read(group,partial=False):
    arr=sorted((R/'raw'/group).glob('*.npz'))
    roster=json.loads((R/'split.json').read_text())[group]
    byid={r['idx']:r for r in roster}
    frames=[];times=[];metas=[]
    for file in arr:
        with np.load(file) as x:
            meta=json.loads(str(x['meta']))
            metas.append(meta)
            assert meta['identity']['step']==21700 and meta['trace']['A']==meta['trace']['B'] and meta['trace']['C']==meta['trace']['D']
            times.append(meta['total'])
            for i,k in enumerate(x['ix']):
                frames.append(dict(row=byid[int(k)],**{p:x[p][i].astype(float) for p in paths+['target','state']}))
    assert len({a['row']['idx'] for a in frames})==len(frames)
    assert partial or [a['row'] for a in frames]==roster
    y={k:np.stack([x[k] for x in frames]) for k in paths+['target','state']}
    assert all(np.isfinite(a).all() for a in y.values())
    return [a['row'] for a in frames],y,dict(total=sum(times),pre=sum(x['pre'] for x in metas),
              wps=len(frames)/sum(times),action={k:sum(m['times'][k] for m in metas) for k in paths})
def scores(y):
    ans={}
    for k,x in y.items():
        if k in ('state','target'):continue
        d=(x-y['target'])**2
        ans[k]=dict(mse=d.mean((1,2)),xyz=d[:,:,:3].mean((1,2)),rotation=d[:,:,3:6].mean((1,2)),
            gripper=d[:,:,6].mean(1),direction=((x[:,:,6]>0)!=(y['target'][:,:,6]>0)).mean(1),
            magnitude=((abs(x[:,:,6])-abs(y['target'][:,:,6]))**2).mean(1),toG6=((x-y['G6'])**2).mean((1,2)))
    return ans
def ci(d,ep):
    u=np.unique(ep)
    # The two no-transition demonstrations have two stable observations each.
    total=np.array([d[ep==x].sum() for x in u])
    count=np.array([(ep==x).sum() for x in u])
    draws=np.random.default_rng(151201).integers(len(u),size=(10000,len(u)))
    lo,hi=np.quantile(total[draws].sum(1)/count[draws].sum(1),[.025,.975])
    return dict(delta=d.mean(),lo=lo,hi=hi,groups=len(u),wins=int((d<0).sum()),losses=int((d>0).sum()),ties=int((d==0).sum()))
def oracle(candidates,loss,ep,ref):
    stack=np.column_stack([loss[n] for n in candidates])
    best=candidates[stack.mean(0).argmin()]
    choices=np.array(candidates)[stack.argmin(1)]
    delta=loss[best]-stack.min(1)
    gains=sorted([(float(delta[ep==i].sum()/len(ep)),int(i)) for i in np.unique(ep) if delta[ep==i].sum()>0],reverse=True)
    return dict(best=best,fixed=loss[best].mean(),frozen=ref,frozen_loss=loss[ref].mean(),oracle=stack.min(1).mean(),gap=delta.mean(),
      freq={p:int((choices==p).sum()) for p in candidates},n_gain=len(gains),top=gains[:3],
      top3share=sum(g[0] for g in gains[:3])/max(delta.mean(),1.e-16)),choices
def stats(group,rows,y,ref):
    ep=np.array([r['ep'] for r in rows]);sw=np.array([r['switch'] for r in rows])
    s=scores(y)
    loss={k:a['mse'] for k,a in s.items()}
    selections={};room={}
    for k,c in sets.items():
        room[k],selections[k]=oracle(c,loss,ep,ref[k] if ref else min(c,key=lambda p:loss[p].mean()))
    perwindow=[];routes=[]
    for i,r in enumerate(rows):
        perwindow.append(dict(split=group,**r,**{p+'_'+k:v[i] for p,z in s.items() for k,v in z.items()}))
        routes.append(dict(split=group,**r,**{k+'_oracle':v[i] for k,v in selections.items()}))
    groups=dict(all=np.ones(len(rows),dtype=bool),switch=sw,stable=~sw)
    groups.update({f'task{t}':np.array([r['task']==t for r in rows]) for t in sorted(set(r['task'] for r in rows))})
    runs=[dict(split=group,subset=sub,n=int(mask.sum()),path=p,**{k:v[mask].mean() for k,v in z.items()}) for sub,mask in groups.items() for p,z in s.items()]
    effects={}
    for label in ['CA','DB','BA','DC','DA','interaction']:
        def diff(key):
            v={p:z[key] for p,z in s.items()}
            return v['D']-v['C']-v['B']+v['A'] if label=='interaction' else v[label[0]]-v[label[1]]
        d=diff('mse')
        effects[label]=dict(**ci(d,ep),grip_part=diff('gripper').mean()/7,
            pose=(diff('xyz')+diff('rotation')).mean()/2,switch=d[sw].mean(),stable=d[~sw].mean(),
            trimmed=np.delete(d,np.argsort(abs(d))[-3:]).mean(),median=np.median(d))
    return dict(effects=effects,room=room),perwindow,routes,runs
def main(partial):
    allruns=[];windows=[];routes=[];summary={};ref=None
    for group in ['dev','test']:
        if group=='test' and (partial or not (R/'freeze.json').exists()):break
        rows,y,timing=read(group,partial)
        if (R/'freeze.json').exists():ref=json.loads((R/'freeze.json').read_text())['best']
        result,w,r,a=stats(group,rows,y,ref)
        summary[group]=dict(**result,timing=timing)
        print(group,len(rows),'timing',timing)
        print('paths',[(z['path'],round(z['mse'],6),round(z['direction'],5)) for z in a if z['subset']=='all'])
        print('effects',json.dumps(result['effects'],indent=1))
        print('room',json.dumps(result['room'],indent=1))
        allruns.extend(a);windows.extend(w);routes.extend(r)
    if not partial:
        csvout('runs.csv',allruns);csvout('paired_windows.csv',windows);csvout('routing.csv',routes)
        (R/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main('--partial' in sys.argv)
