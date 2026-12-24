"""Offline statistics only. No torch import, evaluation traces, or controller."""
from offmatrix import *
import csv
METRICS=['L','GT_MAE_norm','GT_MAE_native','cmd_GT','cmd_ref']
FOLDER=Path('results/off')
def export(fname,rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    return put(FOLDER/fname,f.getvalue().encode(),True)
def stats(v):return dict(zip(METRICS,map(float,v)))
def cols(prefix,v):return {prefix+name:float(x) for name,x in zip(METRICS,v)}
def divide(g,d):
    return None if abs(d)<=1.e-12 else float(g/d)
def taskname(i):
    if i<40:return SUITES[i//10]+'/'+str(i%10)
    return 'Long' if i==40 else 'All'
def scopes():
    yield 41,slice(None)
    yield 40,slice(30,40)
    for i in range(40):yield i,slice(i,i+1)
def observed(group,plan,batch):
    assert completed(group,240)
    header=sealed(f'plans/off_{group}.json')
    assert header['inputs']==digest('plans/offinputs.json')
    h=digest(f'plans/off_{group}.json')
    raw=[load(group,j,plan,batch,h) for j in range(240)]
    return {k:np.concatenate([a[k] for a in raw]) for k in ['u','physical','cmd','gt','gt_raw','gt_cmd','key']}
def scores(plan,batch,ext):
    d=observed('core',plan,batch)
    paths=labels(plan,'core')
    if ext:
        x=observed('extra',plan,batch)
        for k in ['key','gt','gt_raw','gt_cmd']:assert np.array_equal(d[k],x[k])
        for k in ['u','physical','cmd']:d[k]=np.concatenate([d[k],x[k]],axis=1)
        paths+=labels(plan,'extra')
    ref=[paths.index('F150') if path in routes(5) else paths.index('F36') for path in paths]
    def mae(k,key):
        return np.abs(d[k][...,:6].astype(np.float64)-d[key][:,None,:,:6]).mean((-1,-2))
    q=np.stack([loss6(d['u'],d['u'][:,ref]),mae('u','gt'),mae('physical','gt_raw'),
        (d['cmd']!=d['gt_cmd'][:,None]).mean(-1),(d['cmd']!=d['cmd'][:,ref]).mean(-1)],axis=-1)
    order=sorted(range(960),key=lambda i:taskkey(plan['windows'][i]))
    tensor=q[order].reshape(2,40,4,3,len(paths),len(METRICS))
    keys=d['key'][order].reshape(2,40,4,3)
    return tensor,paths,keys
def taskkey(w):
    return w['subset'],SUITES.index(w['suite']),w['task_id'],w['rank'],w['band']
def dist(a):
    p=np.quantile(a,[.05,.25,.50,.75,.95])
    return dict(p05=p[0],p25=p[1],p50=p[2],p75=p[3],p95=p[4],
        pos=int((a>0).sum()),neg=int((a<0).sum()),ties=int((a==0).sum()),abs_mean=float(np.abs(a).mean()))
def conflict(v):
    if v[0]==0:return []
    return [m for m,b in zip(METRICS[1:],v[1:]) if b*v[0]<0]
def four(cube,paths,keys,n,part,grows,prows):
    x,r=families(n)
    def group(family,us):return cube[:,:,:,[paths.index(f'{family}_{u}') for u in us]]
    us=[u for u in MASKS if '1' in u]
    vs=[comp(u) for u in us]
    ru,rv,xu,xv=(group(f,m) for f,m in [(r,us),(r,vs),(x,us),(x,vs)])
    a=(ru+rv-xu-xv)*.5
    swap=xu-xv
    # 10 pairs are contrasts on the same window. Average the 10 before inference.
    gain=a.mean(3);repeat=((ru+rv)*.5).mean(3)
    assert gain.shape==(40,4,3,len(METRICS))
    gb=gain.mean(2);rb=repeat.mean(2)
    seed=140500+n
    draw=np.random.default_rng(seed).integers(0,4,size=(10000,40,4),dtype=np.int8)
    weights=np.stack([(draw==j).mean(-1) for j in range(4)],axis=2)
    sampled=np.einsum('btc,tcm->btm',weights,gb)
    sampled_r=np.einsum('btc,tc->bt',weights,rb[...,0])
    task_delta=gb[...,0].mean(1)
    summary={}
    for i,sl in scopes():
        gp=gb[sl].mean((0,1));rp=rb[sl].mean((0,1))
        b=sampled[:,sl].mean(1);br=sampled_r[:,sl].mean(1)
        lo,hi=np.quantile(b,[.025,.975],axis=0)
        rl,rh=np.quantile(b[:,0]/br,[.025,.975]) if np.min(br)>1.e-12 else (None,None)
        row=dict(N=n,part=part,scope=taskname(i),n_trajectories=gb[sl].shape[0]*4,
            **cols('G_',gp),**cols('R_',rp),**cols('X_',rp-gp),**cols('lo_',lo),**cols('hi_',hi),
            G_over_R=divide(gp[0],rp[0]),relative_low=rl,relative_high=rh,
            conflicts=','.join(conflict(gp)),**dist(gain[sl,...,0]))
        grows.append(row)
        if i>=40:
            summary[taskname(i)]=dict(row,task_distribution=dist(task_delta[sl]),boot_seed=seed)
        for j,u in enumerate(us):
            s=swap[sl,...,j,:];g=a[sl,...,j,:]
            prows.append(dict(N=n,part=part,scope=taskname(i),U=u,V=vs[j],
                        **cols('swap_',s.mean((0,1,2))),**cols('G_',g.mean((0,1,2))),
                        **dist(s[...,0]),conflicts=','.join(conflict(s.mean((0,1,2))))))
    pack(FOLDER/f'contrasts_{n}_{part}.npz',key=keys,U=us,V=vs,metrics=METRICS,
         G_per_pair=a,swap_XU_minus_XV=swap,G=gain,repeat=repeat)
    return summary
def route(cube,paths,keys,n,fams,global_selection,rows,taskrows):
    routeset=[f'{f}_{m}' for f in fams for m in MASKS]
    ids=[paths.index(k) for k in routeset]
    cal,hold=cube[:,:,:,: ,ids,:].reshape(2,40,12,len(ids),len(METRICS))
    m=cal[...,0].mean(1)
    if len(fams)==1:
        j=routeset.index(f'{fams[0]}_{global_selection[fams[0]]}')
    else:
        j=int(m.mean(0).argmin())
    task=m.argmin(1)
    best=hold[...,0].argmin(-1)
    seed=24000+100*n+len(ids)+int(fams[0].startswith('X'))
    rng=np.random.default_rng(seed)
    index=np.array([rng.permutation(12) for _ in range(40)])
    shuffled=np.take_along_axis(best,index,axis=1)
    assert np.array_equal(np.sort(best),np.sort(shuffled))
    selections=dict(global_fixed=np.full((40,12),j),task_fixed=np.repeat(task[:,None],12,axis=1),oracle=best,shuffle=shuffled)
    data=dict(key=keys,route=routeset,permutation=index)
    if len(fams)==1 and fams[0].startswith('X'):
        present=np.array([[b in u for b in J] for u in MASKS])
        z=hold[...,0]
        d=z@np.where(present,-.1,.1)
        coef=5*d/6
        order=np.argsort(-coef,kind='stable')[...,:3]
        chosen=np.array([[MASKS.index(''.join(J[k] for k in sorted(v))) for v in t] for t in order])
        selections['top3']=chosen
        edges=np.array([(a,b) for a,b in itertools.combinations(range(20),2) if len(set(MASKS[a])&set(MASKS[b]))==2])
        assert len(edges)==90
        data.update(edge_ij=edges,delta_j_minus_i=z[...,edges[:,1]]-z[...,edges[:,0]],coeff=coef,benefit=d)
    family='+'.join(fams)
    assigned={s:hold[np.arange(40)[:,None],np.arange(12),v] for s,v in selections.items()}
    # Exact expectation across uniform permutations within each task. Keep an actual shuffled assignment too.
    rates=np.eye(len(ids))[best].mean(1)
    assigned['shuffle_expectation']=np.einsum('twpm,tp->twm',hold,rates)
    for name,chosen in selections.items():data[name]=chosen
    pack(FOLDER/f'routing_{family}.npz',**data)
    report={}
    for i,sl in scopes():
        values={k:a[sl].mean((0,1)) for k,a in assigned.items()}
        floor=values['oracle'];fixed=values['global_fixed']
        if i<40:
            taskrows.append(dict(N=n,family=family,scope=taskname(i),global_path=routeset[j],task_path=routeset[task[i]],
                            **{k:v[0] for k,v in values.items()},oracle_unique=len(np.unique(best[i]))))
        else:
            report[taskname(i)]={}
            for name,v in values.items():
                gain=fixed-v
                row=dict(N=n,family=family,scope=taskname(i),global_path=routeset[j],rule=name,**stats(v),
                        gain_vs_fixed=gain[0],gap_to_oracle=v[0]-floor[0],retained=divide(gain[0],fixed[0]-floor[0]),
                        conflicts=','.join(conflict(gain)),shuffle_seed=seed)
                report[taskname(i)][name]=row;rows.append(row)
    return report
def fixed(cube,paths,n,locked):
    x,r=families(n)
    a,b=[f'{fam}_{locked[fam]}' for fam in (x,r)]
    diff=cube[1,...,paths.index(b),:]-cube[1,...,paths.index(a),:]
    point=diff.mean((0,1,2))
    return dict(X=a,R=b,**cols('R_minus_X_',point),positive_tasks=int((diff[...,0].mean((1,2))>0).sum()),
        common_suffix=comp(locked[x])==locked[r],conflicts=','.join(conflict(point)))
def endpoints(cube,paths,locks,rows):
    best_locks=[f'{a}_{b}' for a,b in locks.items()]
    best=min(best_locks,key=lambda k:(cube[0,...,paths.index(k),0].mean(),k))
    checks=[('B30','R30_246'),('E30','L30')]
    checks.extend((endpoint,other) for endpoint in ('E30','L30','K11','B30') for other in best_locks)
    out={}
    for a,b in checks:
        delta=cube[1,...,paths.index(a),:]-cube[1,...,paths.index(b),:]
        d=delta.mean((0,1,2))
        row=dict(left=a,right=b,balanced_cal_best=best,**cols('delta_',d),conflicts=','.join(conflict(d)),**dist(delta[...,0]))
        rows.append(row);out[f'{a}-{b}']=row
    return out
def extra_controls(plan,cube,paths):
    out=[];variance=[];x=[f'X30_{u}' for u in MASKS]
    overlap=[x,plan['optional']['overlap1'],plan['optional']['overlap2'],[f'R30_{u}' for u in MASKS]]
    uneq=plan['optional']['unequal']
    complementary=[['L30']]+[[s for s in uneq+x if len(s.split('_')[1])==i] for i in range(1,6)]+[['E30']]
    assert [len(a) for a in complementary]==[1,6,15,20,15,6,1]
    for part,t in zip(['cal','hold'],cube):
        # Uniform over the 64 complementary pairs, not uniform over the seven sizes.
        vals=np.stack([t[...,paths.index(s),:] for rs in complementary for s in rs],axis=-2)
        total=np.var(vals,axis=-2).mean((0,1,2))
        within=sum(len(rs)*np.var(t[:,:,:,[paths.index(s) for s in rs]],axis=3) for rs in complementary).mean((0,1,2))/64
        for metric,x_total,x_within in zip(METRICS,total,within):
            variance.append(dict(part=part,metric=metric,total=x_total,within=x_within,between=x_total-x_within,
                within_fraction=divide(x_within,x_total),between_fraction=divide(x_total-x_within,x_total)))
        for cat,groups in [('overlap',overlap),('step1_size',complementary)]:
            for k,rs in enumerate(groups):
                v=t[:,:,:,[paths.index(s) for s in rs]]
                c=v.mean((0,1,2))
                out.append(dict(part=part,axis=cat,value=k,paths=len(rs),**stats(c.mean(0)),
                    min_L=c[:,0].min(),max_L=c[:,0].max(),std_path_L=c[:,0].std(),
                    avg_within_window_sd=v[...,0].std(-1).mean()))
    export('controls.csv',out)
    export('variance.csv',variance)
    return out,variance
def run():
    plan,batch=inputmeta()
    lock={n:sealed(f'plans/locked_N{n}.json') for n in (2,5)}
    ext=completed('extra',240)
    cube,paths,keys=scores(plan,batch,ext)
    result=dict(extras=ext,metrics=METRICS,n_windows=960,n_paths=len(paths),G={},route={},locked={},fixed_pair={},orders={})
    grows=[];prows=[];rrows=[];trows=[];erows=[];srows=[]
    for part,t in zip(['cal','hold'],cube):
        for path,v in zip(paths,t.mean((0,1,2))):srows.append(dict(part=part,path=path,**stats(v)))
    for n in (2,5):
        tag='N'+str(n)
        result['G'][tag]={}
        for part,t,k in zip(['cal','hold'],cube,keys):
            result['G'][tag][part]=four(t,paths,k,n,part,grows,prows)
        locked=lock[n]['winner']
        result['fixed_pair'][tag]=fixed(cube,paths,n,locked)
        result['locked'][tag]={f'{fam}_{mask}':stats(cube[1,...,paths.index(f"{fam}_{mask}"),:].mean((0,1,2))) for fam,mask in locked.items()}
        result['orders'][tag]=[v for v in prows if v['N']==n and v['scope']=='All' and v['part']=='hold']
        x,r=families(n)
        for fs in ([x],[r],[x,r]):
            result['route']['+'.join(fs)]=route(cube,paths,keys[1].reshape(40,12),n,fs,locked,rrows,trows)
    result['endpoints']=endpoints(cube,paths,lock[2]['winner'],erows)
    if ext:result['controls'],result['variance']=extra_controls(plan,cube,paths)
    for name,rows in [('g',grows),('orders',prows),('routing',rrows),('task_choices',trows),('endpoints',erows),('paths',srows)]:
        export(f'{name}.csv',rows)
    save('results/offline.json',result,True)
    from offreport import render
    render(result,srows)
    return result
if __name__=='__main__':
    with mutex('cache/offstats.lock'):run()
