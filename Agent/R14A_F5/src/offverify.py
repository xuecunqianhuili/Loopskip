"""CPU-only independent reconstruction from train parquet, input signatures and B4 raw results.
No imports from the production sampler, inference engine, lock code or statistical analysis.
"""
import argparse, csv, math
from collections import defaultdict, Counter
import pyarrow.parquet as pq
from offbase import (OUT,ROOT,BASE,PLAN,RAW,IMGS,IDX,VIEW,F5SHA,SUITES,sha,sig,read,digest,
    sealed,arrays,save,np,Path,itertools,json)
from loopedwam.data.normalizer import load_normalizers
from loopedwam.data.text import read_text
import torch
J=set('123456')
tri=sorted(''.join(k) for k in itertools.combinations(sorted(J),3))
def other(u):return ''.join(sorted(J-set(u)))
def cat(d):return sorted(k for k in d if k.startswith('X'))
def eq(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-12,atol=2e-15)
def raw_equal(x,y):
    x,y=np.asarray(x),np.asarray(y)
    assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def structure(plan,group):
    h=sealed('plans/off_'+group+'.json')
    assert h['f5']==F5SHA and h['inputs']==digest('plans/offinputs.json') and h['paths14']==digest('src/paths14.py')
    assert h['runner']==digest('src/offrun.py') and h['base']==digest('src/offbase.py') and h['matrix']==digest('src/offmatrix.py')
    assert h['backend']==read('checks/protocol.json')['sdpa']
    trace=read('checks/step0.json')
    assert trace['status']=='PASS' and trace['paths_sha256']==h['paths14']
    schedule={}
    all6='123456'
    if group=='core':
        schedule={'F36':[all6]*2,'E30':[all6,''],'L30':['',all6],'K11':['',''],'B30':[all6]*2,'F150':[all6]*5}
        for u in tri:
            for a,v in [('X',other(u)),('R',u)]:
                schedule[a+'30_'+u]=[u,v]
                schedule[a+'138_'+u]=[u,u,all6,v,v]
        assert len(schedule)==86 and set(schedule)==set(plan['N2']+plan['N5'])
    else:
        opt=plan['optional']
        for k in [1,2]:
            routes=opt[f'overlap{k}']
            stages=[s.split('_')[1:] for s in routes]
            assert all(sorted(part)==tri for part in zip(*stages))
            assert all(len(set(u)&set(v))==k for u,v in stages)
        uneven={''.join(u) for k in (1,2,4,5) for u in itertools.combinations(sorted(J),k)}
        assert set(opt['unequal'])=={f'O30_{u}_{other(u)}' for u in uneven}
        for route in sum(opt.values(),[]):schedule[route]=route.split('_')[1:]
        assert len(schedule)==82
    assert set(schedule)==set(h['routes'])==set(h['steps']) and len(h['routes'])==len(schedule)
    prefixes=set()
    for name,masks in schedule.items():
        steps=[]
        for u in masks:
            selected=set(range(30))
            if len(masks)==2:selected-=set(range(3,15))
            selected-={14+int(b) for b in J-set(u)}
            if name=='B30':selected-={21,23,25}
            steps.append(sorted(selected))
            prefixes.add((len(masks),tuple(map(tuple,steps))))
        s=h['steps'][name]
        assert s['steps_slots']==steps and s['N']==len(steps) and s['d']==1/len(steps)
        assert s['action_blocks']==sum(map(len,steps))
        if group=='core':
            assert trace['traces'][name]['steps']==steps
            if name.startswith('X'):
                assert set(Counter((i-3)%6 for i in sum(steps,[]) if 3<=i<27).values())=={3 if len(steps)==2 else 18}
    return h['routes'],len(prefixes)
def inspect_inputs(plan,batches):
    assert IDX==digest(PLAN/'index.json')==plan['source_index']
    assert VIEW==digest(IMGS/'ready.json')==plan['source_images']
    idx=read(PLAN/'index.json')
    for path,h in idx['files'].items():assert digest(BASE/path)==h
    for path,h in idx['source'].items():assert digest(RAW/path)==h
    keys=read(PLAN/'split.json')
    assert not set(keys['train'])&set(keys['dev'])
    episodes=pq.read_table(PLAN/'episodes.parquet').to_pylist()
    windows=pq.read_table(PLAN/'windows.parquet').to_pylist()
    db=defaultdict(list);lookup={}
    for e in episodes:
        if e['split']=='train' and e['length']>=24:db[e['suite'],e['task_id']].append(e['episode_key'])
        lookup[e['episode_key']]=e
    chosen=defaultdict(list)
    for x in windows:
        if x['split']=='train':chosen[x['episode_key']].append(x)
    expected={}
    for key,pool in db.items():
        for rank,ep in enumerate(sorted(pool,key=lambda q:sha(q.encode()))[:8]):
            assert ep in keys['train'] and ep not in keys['dev']
            ws=sorted(chosen[ep],key=lambda a:a['t'])
            assert [a['t'] for a in ws]==list(range(0,lookup[ep]['length']-7,8))
            for band in range(3):
                l=math.floor(len(ws)*band/3);r=math.floor(len(ws)*(band+1)/3)
                w=min(ws[l:r],key=lambda a:sha(a['window_key'].encode()))
                assert w['window_key']==ep[:-1]+','+str(w['t'])+']'
                expected[w['key_sha256']]=(w,rank,band)
    assert len(db)==40 and len(expected)==len(plan['windows'])==960
    assert set(expected)=={x['key_sha256'] for x in plan['windows']}
    stats=ROOT/'checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json'
    assert digest(stats)==idx['stats_sha256']==plan['stats']
    norm=load_normalizers(stats,'min/max')
    z=torch.randn(1,8,7,dtype=torch.float32,generator=torch.Generator(device='cpu').manual_seed(42)).numpy()
    assert sha(z.tobytes())==batches['noise']==read('checks/protocol.json')['spec']['noise_sha256']
    text={}
    for pid,rec in read(PLAN/'text.json').items():
        assert digest(rec['path'])==rec['sha256']
        ctx,mask=read_text(Path(rec['path']))
        text[int(pid)]=ctx.float().numpy().tobytes()+mask.numpy().tobytes()
    raw={}
    for s in SUITES:
        files=sorted((RAW/(s+'_no_noops_lerobot')/'data').glob('*/*.parquet'))
        tab=pq.read_table(files,columns=['action','observation.state'],use_threads=False).combine_chunks()
        raw[s]={k:tab[k].chunk(0).flatten().to_numpy().reshape(len(tab),-1) for k in tab.column_names}
    inputs=[]
    for j,batch in enumerate(batches['batches']):
        path=f'cache/off/{j:03d}.npz'
        assert digest(path)==batch['sha256']
        a=arrays(path)
        for slot in range(4):
            x=plan['windows'][4*j+slot]
            w,rank,band=expected[x['key_sha256']]
            assert all(x[k]==w[k] for k in w)
            assert (rank,band,slot,j)==(x['rank'],x['band'],x['slot14'],x['batch14'])
            assert x['subset']==batch['subset']==('cal' if rank<4 else 'hold') and (j<120)==(rank<4)
            assert w['suite']==SUITES[slot] and x['key_sha256']==a['key'][slot].decode()==sha(x['window_key'].encode())
            source=raw[w['suite']];pos=w['from_index']
            raw_equal(a['gt_raw'][slot],source['action'][pos:pos+8])
            raw_equal(a['state'][slot],source['observation.state'][pos])
            rgb=[]
            for v in range(2):
                path=IMGS/(w[f'video{v}']+'.f32')
                rgb.append(np.memmap(path,dtype='<f4',mode='r',shape=(3,224,224),offset=w[f'view_row{v}']*3*224*224*4))
            raw_equal(np.concatenate(rgb,axis=2),a['image'][slot])
            fingerprint=sha(a['image'][slot].tobytes()+a['state'][slot].tobytes()+text[x['prompt_id']]+z.tobytes())
            assert fingerprint==a['input_sha256'][slot]==batch['inputs'][slot]
        raw_equal(norm['action'].forward(torch.tensor(a['gt_raw'])).numpy(),a['gt'])
        raw_equal(np.sign(1-2*a['gt_raw'][...,6]).astype('i1'),a['gt_cmd'])
        inputs.append({k:v for k,v in a.items() if k!='image'})
    return inputs,norm
def verify_rows(group,plan,batches,inputs,norm,partial):
    routes,prefixes=structure(plan,group)
    h=digest('plans/off_'+group+'.json')
    paths=sorted((OUT/'results/off'/group).glob('*.npz'))
    if not partial:assert len(paths)==240
    sigs={};joined=[]
    for path in paths:
        j=int(path.stem)
        a=arrays(path)
        serial={k:[v.dtype.str,list(v.shape),sha(v.tobytes())] for k,v in a.items() if k!='signature'}
        assert str(a['signature'])==sig(serial) and int(a['batch'])==j
        sigs[j]=str(a['signature'])
        assert a['route'].tolist()==routes and int(a['evaluations'])==prefixes
        assert str(a['run'])==h and str(a['noise'])==batches['noise']
        for k in ['gt_raw','gt','gt_cmd','key','input_sha256']:raw_equal(a[k],inputs[j][k])
        assert a['u'].shape==(4,len(routes),8,7) and np.isfinite(a['u']).all()
        raw_equal(norm['action'].backward(torch.tensor(a['u'])).numpy(),a['physical'])
        raw_equal(np.sign(1-2*a['physical'][...,6]).astype('i1'),a['cmd'])
        if group=='core':
            assert a['features'].shape==(4,7176) and np.isfinite(a['features']).all()
            raw_equal(norm['state'].forward(torch.tensor(inputs[j]['state'])).numpy(),a['features'][:,-8:])
        joined.append(a)
    print(group,len(paths),'B4 batches verified,',len(routes),'routes,',prefixes,'evaluations per B4')
    return dict(count=len(paths),routes=len(routes),prefixes=prefixes),routes,joined,sigs
def independent_metrics(routes,raw,refdata):
    concat=lambda k:np.concatenate([x[k] for x in raw]).astype(np.float64)
    u=concat('u')[:,:,:,:6]
    mae=np.abs(u-concat('gt')[:,None,:,:6]).sum((-1,-2))/48.
    real=np.abs(concat('physical')[...,:6]-concat('gt_raw')[:,None,:,:6]).sum((-1,-2))/48.
    gt=(concat('cmd')!=concat('gt_cmd')[:,None]).sum(-1)/8.
    calc={}
    for j,path in enumerate(routes):
        ref='F150' if path.startswith(('F150','X138','R138')) else 'F36'
        refu,refcmd=refdata[ref]
        l=((u[:,j]-refu)**2).sum((-1,-2))/48.
        rc=(concat('cmd')[:,j]!=refcmd).sum(-1)/8.
        calc[path]=np.stack([l,mae[:,j],real[:,j],gt[:,j],rc],axis=1)
    return calc
def check_locks(ws,values,sigs):
    cal=defaultdict(list)
    for i,w in enumerate(ws[:480]):
        assert w['subset']=='cal'
        cal[w['suite'],w['task_id'],w['rank']].append(i)
    winners={}
    for n,x,r in [(2,'X30','R30'),(5,'X138','R138')]:
        d=sealed(f'plans/locked_N{n}.json')
        assert len(cal)==160 and d['calibration_sha']==sig([sigs[i] for i in range(120)])
        assert d['selection_sha']==digest('plans/offline.json') and d['weight_sha256']==F5SHA and d['run']==digest('plans/off_core.json')
        for f in [x,r]:
            scored=[]
            for u in tri:
                l=values[f+'_'+u][:480,0]
                tasks=[]
                for s in SUITES:
                    for tid in range(10):
                        tasks.append(sum(float(np.mean(l[cal[s,tid,j]])) for j in range(4))/4)
                scored.append((math.fsum(tasks)/40,u))
            scores=sorted(scored)
            assert d['winner'][f]==scores[0][1]
            assert [a['U'] for a in d['rankings'][f]]==[u for l,u in scores]
            eq([a['mean_L'] for a in d['rankings'][f]],[l for l,u in scores])
            winners[f]=d['winner'][f]
    return winners
def verify_analysis(values,ws,winners,summary):
    ix=sorted(range(960),key=lambda i:tuple(ws[i][k] if k!='suite' else SUITES.index(ws[i][k]) for k in ['subset','suite','task_id','rank','band']))
    y={k:z[ix].reshape(2,40,4,3,5) for k,z in values.items()}
    metrics=['L','GT_MAE_norm','GT_MAE_native','cmd_GT','cmd_ref']
    def csvrows(name):
        with open('results/off/'+name+'.csv') as f:return list(csv.DictReader(f))
    times={'cal':0,'hold':1}
    rows=csvrows('paths')
    assert len(rows)==2*len(y)
    for v in rows:eq([float(v[m]) for m in metrics],y[v['path']][times[v['part']]].mean((0,1,2)))
    for v in csvrows('endpoints'):
        eq([float(v['delta_'+m]) for m in metrics],(y[v['left']][1]-y[v['right']][1]).mean((0,1,2)))
    for n,x,r in [(2,'X30','R30'),(5,'X138','R138')]:
        gain=np.mean([y[r+'_'+u]-y[x+'_'+u] for u in tri],axis=0)
        for fam in [x,r]:
            k=fam+'_'+winners[fam]
            eq([summary['locked'][f'N{n}'][k][m] for m in metrics],y[k][1].mean((0,1,2)))
        fixed=summary['fixed_pair'][f'N{n}']
        eq([fixed['R_minus_X_'+m] for m in metrics],(y[fixed['R']][1]-y[fixed['X']][1]).mean((0,1,2)))
        for sub,t in times.items():
            raw=arrays(f'results/off/contrasts_{n}_{sub}.npz')
            eq(raw['G'],gain[t])
            eq(raw['G_per_pair'].mean(3),gain[t])
            for j,u in enumerate(tri[:10]):
                v=other(u)
                eq(raw['swap_XU_minus_XV'][...,j,:],y[x+'_'+u][t]-y[x+'_'+v][t])
                eq(raw['G_per_pair'][...,j,:],(y[r+'_'+u][t]+y[r+'_'+v][t]-y[x+'_'+u][t]-y[x+'_'+v][t])/2)
            sampled=np.random.default_rng(140500+n).integers(0,4,size=(10000,40,4),dtype=np.int8)
            g=gain[t].mean(2)
            boot=np.stack([g[k,indices,:].mean(1) for k,indices in enumerate(sampled.transpose(1,0,2))])
            for scope,slice_ in [('Long',slice(30,40)),('All',slice(None))]:
                rec=summary['G'][f'N{n}'][sub][scope]
                eq([rec['G_'+m] for m in metrics],g[slice_].mean((0,1)))
                lo,hi=np.quantile(boot[slice_].mean(0),[.025,.975],axis=0)
                eq([rec['lo_'+m] for m in metrics],lo);eq([rec['hi_'+m] for m in metrics],hi)
        for family in [x,r,x+'+'+r]:
            data=arrays(f'results/off/routing_{family}.npz')
            z=np.stack([y[k] for k in data['route']],axis=-2).reshape(2,40,12,-1,5)
            cal,hold=z
            oracle=hold[...,0].argmin(2)
            assert np.array_equal(oracle,data['oracle'])
            for task in range(40):
                assert sorted(oracle[task])==sorted(data['shuffle'][task])
                assert np.all(data['task_fixed'][task]==cal[task,...,0].mean(0).argmin())
            if family==x:
                m=np.array([[b in u for b in sorted(J)] for u in tri],float)
                lsq=np.linalg.lstsq(m-.5,(hold[...,0].reshape(-1,20).T),rcond=None)[0]
                eq(-lsq.T.reshape(40,12,6),data['coeff'])
                assert data['edge_ij'].shape==(90,2)
                for j,(a,b) in enumerate(data['edge_ij']):
                    assert len(set(tri[a])^set(tri[b]))==2
                    eq(data['delta_j_minus_i'][...,j],hold[:,:,b,0]-hold[:,:,a,0])
                idx=np.argsort(-data['coeff'],kind='stable')[...,:3]
                assert np.array_equal(np.sort(idx,axis=-1),np.array([[list(np.flatnonzero(m[j])) for j in row] for row in data['top3']]))
            for rule,v in summary['route'][family]['All'].items():
                if rule=='shuffle_expectation':
                    vals=np.stack([hold[t][:,oracle[t]].mean((0,1)) for t in range(40)])
                else:vals=hold[np.arange(40)[:,None],np.arange(12),data[rule]]
                eq([v[m] for m in metrics],vals.reshape(-1,5).mean(0))
    if summary['extras']:
        c={0:['L30'],6:['E30'],3:['X30_'+u for u in tri]}
        for k in (1,2,4,5):c[k]=[a for a in y if a.startswith('O30') and len(a.split('_')[1])==k]
        for row in summary['controls']:
            k=row['value'];t=times[row['part']]
            if row['axis']=='step1_size':q=c[k]
            elif k==0:q=c[3]
            elif k==3:q=['R30_'+u for u in tri]
            else:q=[a for a in y if a.startswith('O30') and len(set(a.split('_')[1])&set(a.split('_')[2]))==k]
            assert len(q)==row['paths']
            eq([row[m] for m in metrics],np.stack([y[a][t] for a in q]).mean((0,1,2,3)))
        for row in summary['variance']:
            t=times[row['part']];k=metrics.index(row['metric'])
            means=np.stack([np.stack([y[path][t,...,k] for path in rs]).mean(0) for rs in c.values()])
            samples=np.repeat(means,[len(rs) for rs in c.values()],axis=0)
            eq(row['between'],samples.var(0).mean())
def run(partial=False):
    plan=sealed('plans/offline.json');batches=sealed('plans/offinputs.json')
    inputs,norm=inspect_inputs(plan,batches)
    assert batches['selection']==digest('plans/offline.json')
    report=dict(plan_sha256=digest('plans/offline.json'),inputs_sha256=digest('plans/offinputs.json'),weight_sha256=F5SHA,
        script_sha256=digest(__file__),noise_sha256=batches['noise'],windows=len(plan['windows']))
    report['core'],routes,raw,sigs=verify_rows('core',plan,batches,inputs,norm,partial)
    if partial and len(raw)<120:return report
    ref={r:(np.concatenate([x['u'][:,routes.index(r),:,:6] for x in raw]).astype(float),
        np.concatenate([x['cmd'][:,routes.index(r)] for x in raw])) for r in ('F36','F150')}
    values=independent_metrics(routes,raw,ref)
    report['winners']=check_locks(plan['windows'],values,sigs)
    if partial:return report
    summary=read('results/offline.json')
    if summary['extras']:
        report['extra'],routes,raw,_=verify_rows('extra',plan,batches,inputs,norm,False)
        values.update(independent_metrics(routes,raw,ref))
    assert len(values)==summary['n_paths']
    verify_analysis(values,plan['windows'],report['winners'],summary)
    report.update(status='PASS',outputs=len(values)*960,summary_sha256=digest('results/offline.json'))
    save('checks/offline.json',report,True)
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    print(run(ap.parse_args().partial))
