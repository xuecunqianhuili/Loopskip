"""Independent R17 label-to-export audit. Does not import the fitter or its label builder.

Default mode signs an exact re-evaluation of all FP32 Gate scores on an A800.
--readonly uses those signed scores, independently bounds their FP32 arithmetic
error on CPU, and recomputes the selection, export and offline analyses.
"""
from collections import Counter,defaultdict
from pathlib import Path
import csv,math,os,sys
import numpy as np
from learnio17 import (BASE,SUITES,read,read_rule,weights,hashobj,sha,hashes,digest,
                       verify,arrays,save,locked,SHA16)

AUDIT='checks/audit_fit.json'


def signed(path):
    r=read(path)
    assert r['signature']==hashobj({k:v for k,v in r.items() if k!='signature'})
    assert r['status']=='PASS'
    return r


def get_rows(path):
    with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def reconstruct(d,a):
    pair=get_rows('results/labels.csv')
    assert len(pair)==len(d['h'])==a['main'] and d['h'].shape==(a['main'],64)
    roots=defaultdict(set);counts=Counter();h=[];seen=set()
    mother=None
    current=None;children={};r0={}
    for i,row in enumerate(pair):
        ok=row['split'];suite=row['suite'];tid=int(row['task_id']);key=row['root_key']
        assert ok in ('train','dev') and suite in SUITES and 0<=tid<10
        roots[ok,suite,tid].add(key)
        counts[key]+=1
        step=int(row['step']);u=int(row['u']);slot=int(row['slot'])
        assert row['branch_key']==hashobj([key,step,u,'P42',a['collection_signature']])
        assert (key,step) not in seen
        seen.add((key,step))
        for k in ('suite','split','root_key','branch_key'):assert row[k]==d[k][i]
        for k in ('task_id','slot','step','u','j','k','wave','R','R0','y'):assert int(row[k])==d[k][i]
        if row['mother']!=current:
            current=row['mother'];children={}
            assert current=='collection/mother/%04d.json'%int(row['wave']) and digest(current)==a['raw'][current]
            mother=read(current)['rows']
        def child(path):
            if path not in children:
                assert path.startswith('collection/branch/') and digest(path)==a['raw'][path]
                children[path]={r['root_key']:r for r in read(path)['rows']}
            return children[path][key]
        m=mother[slot];b=child(row['branch'])
        assert m['root_key']==key and b['slot']==slot and b['start']==step
        p=m['plans'][step//8]
        for k in ('score','gap','gate'):assert p[k]==float(d[k][i])
        assert p['proposal']==u and 1<=u<=20 and b['plans'][0]['id']==u
        assert p['id']==0 and not any(v['id'] for v in b['plans'][1:])
        assert p['state']==b['plans'][0]['state'] and p['input_sha256']==b['plans'][0]['input_sha256']
        h.append(p['h'])
        R0=int(m['terminal']=='success');R=int(b['terminal']=='success')
        assert m['success']==R0 and b['success']==R and R0==r0.setdefault(key,R0)
        assert (R0,R,R-R0)==(d['R0'][i],d['R'][i],d['y'][i])
        if ok=='dev':
            fixed=child(row['branch123'])
            assert fixed['start']==step and fixed['plans'][0]['id']==1
            assert (fixed['plans'][0]['state']==p['state'] and int(row['y123'])==int(fixed['success'])-R0)
            assert (row['key123']==row['branch_key'])==(u==1)
        else:assert row['y123']==row['key123']==''
    assert np.array_equal(np.asarray(h,np.float32),d['h']) and np.isfinite(d['h']).all()
    assert len(counts)==2560 and min(counts.values())>=1 and max(counts.values())<=3
    for part,size in [('train',48),('dev',16)]:
        assert all(len(roots[part,suite,i])==size for suite in SUITES for i in range(10))
        where=d['split']==part
        assert a[part]['anchors']==int(where.sum())
        assert a[part]['nonzero_roots']==len(set(d['root_key'][where&(d['y']!=0)]))
    q=np.asarray([1/(len(roots[r['split'],r['suite'],int(r['task_id'])])*40*counts[r['root_key']]) for r in pair])
    assert np.array_equal(q,d['q']) and np.array_equal(d['k'],[counts[k] for k in d['root_key']])
    assert all(abs(math.fsum(q[d['split']==s])-1)<1e-14 for s in ('train','dev'))
    return np.array([int(r['y123']) for r in pair if r['split']=='dev'])


def recompute(d,sol,table):
    t=d['split']=='train'
    x=d['h'][t].astype(np.float64);y=d['y'][t].astype(np.float64);q=d['q'][t]
    mean=np.average(x,axis=0,weights=q)
    var=np.average((x-mean)**2,axis=0,weights=q)
    std=np.maximum(np.sqrt(var),1e-6)
    assert np.max(np.abs(mean-sol['mean']))<1e-11 and np.max(np.abs(std-sol['scale']))<1e-11
    assert np.array_equal(sol['scale'],np.maximum(sol['sigma'],1e-6))
    z=np.c_[(x-mean)/std,np.ones(len(q))]
    A=z*np.sqrt(q[:,None]);b=y*np.sqrt(q)
    np.testing.assert_allclose(A.T@A,sol['gram'],atol=1e-10,rtol=1e-11)
    np.testing.assert_allclose(A.T@b,sol['rhs'],atol=1e-10,rtol=1e-11)
    delta=[]
    assert np.array_equal(sol['lam'],[.01,.1,1.])
    for i,lam in enumerate([.01,.1,1.]):
        left=np.concatenate([A,np.eye(64,65)*np.sqrt(lam)])
        right=np.concatenate([b,np.zeros(64)])
        qmat,rmat=np.linalg.qr(left,mode='reduced')
        theta=np.linalg.solve(rmat,qmat.T@right)
        diff=float(np.abs(theta-sol['theta'][i]).max())
        assert diff<1.e-9
        delta.append(diff)
        mse=float(np.sum(q*(z@theta-y)**2))
        objective=mse+lam*np.sum(np.square(theta[:-1]))
        assert abs(objective-table[i]['loss'])<1e-11 and abs(mse-table[i]['mse'])<1e-11
        exported=sol['theta'][i,:64]/sol['scale']
        folded=np.r_[exported,sol['theta'][i,64]-exported@sol['mean']]
        assert np.array_equal(folded,sol['raw64'][i])
        assert np.array_equal(folded.astype(np.float32),sol['raw32'][i])
        if not np.any(y):assert not folded.any()
    return delta


def check_selection(d,tab,sol,pred):
    rows=get_rows('results/dev_selection.csv')
    assert len(rows)==len(tab)==3
    decisions=pred['score']>0
    assert pred['score'].dtype==np.float32 and pred['score'].shape==(3,len(d['q']))
    assert np.array_equal(d['branch_key'],pred['branch_key'])
    assert np.array_equal(pred['decisions'],d['u'][None,:]*decisions)
    dev=d['split']=='dev'
    Q=d['q'][dev];y=d['y'][dev]
    G=[];rates=[]
    for j,accept in enumerate(decisions):
        assert {k:str(v) for k,v in tab[j].items()}==rows[j]
        assert float(rows[j]['lambda'])==[.01,.1,1.][j]
        mask=accept[dev]
        G.append(math.fsum(Q*mask*y))
        rates.append(math.fsum(Q*mask))
        assert G[j]==tab[j]['G'] and rates[j]==tab[j]['split_rate']
        assert int(rows[j]['wins'])==np.sum(mask&(y==1))
        assert int(rows[j]['losses'])==np.sum(mask&(y==-1))
        f=((d['h']-sol['mean'])/sol['scale'])@sol['theta'][j,:64]+sol['theta'][j,64]
        for name,m in [('train',~dev),('dev',dev)]:
            assert np.sum((f[m]>0)!=accept[m])==tab[j][name+'_decision_flips']
            assert np.sum(np.abs(f[m])<=1e-6)==tab[j][name+'_near_zero64']
            assert np.sum(np.abs(pred['score'][j,m])<=1e-6)==tab[j][name+'_near_zero32']
    top=[i for i in range(3) if abs(G[i]-max(G))<=1e-12]
    rate=min(rates[i] for i in top)
    winner=max(i for i in top if rates[i]==rate)
    assert [r['selected'] for r in tab]==[j==winner for j in range(3)]
    return winner


def check_offline(d,other,mask):
    report=read('results/offline.json')
    dev=d['split']=='dev';m=mask[dev];old=d['gate'][dev]>0
    q=d['q'][dev];y=d['y'][dev];root=d['root_key'][dev]
    assert np.array_equal(other,arrays('results/dev_123.npz')['y123'])
    all_on=np.ones(y.shape,dtype=bool)
    by_method={'P42':~all_on,'BS2-42':all_on,'Selector':all_on,'R16':old,'R17':m,'oracle':y>0}
    rows={r['method']:r for r in get_rows('results/dev_methods.csv')}
    assert set(rows)==set(by_method)==set(report['methods'])
    for key,t in by_method.items():
        stats=report['methods'][key]
        v=other if key=='BS2-42' else y
        assert stats['G']==math.fsum(q*t*v) and stats['split_rate']==math.fsum(q*t)
        assert stats['wins']==int((t*v>0).sum()) and stats['losses']==int((t*v<0).sum())
        assert stats['nonzero_roots']==len(set(root[t*v!=0]))
        for k,subset in [('reject',~t),('accept',t)]:
            assert stats[k+'_wins']==np.sum(v[subset]>0) and stats[k+'_losses']==np.sum(v[subset]<0)
            assert stats[k+'_roots']==len(set(root[subset]))
            assert stats[k+'_nonzero_roots']==len(set(root[subset&(v!=0)]))
        assert all(rows[key][k]==str(val) for k,val in stats.items())
    assert report['missed_positive']==int((~m&(y>0)).sum())
    assert report['gate_change']==math.fsum(q*(m*y-old*y))
    assert report['proposal_minus_123']==math.fsum(q*(y-other))
    assert report['ideal_gain']==math.fsum(q*np.maximum(y,0))
    assert abs(report['avoided_net']-math.fsum(q*((old&(y<0)).astype(int)-(m&(y<0)).astype(int))))<1e-14
    assert abs(report['rescued_net']-math.fsum(q*((m&(y>0)).astype(int)-(old&(y>0)).astype(int))))<1e-14


def check_package(old,deploy,sol,i):
    import torch,model16
    assert deploy['protocol']==dict(old['protocol'],case='R17') and deploy['threshold']==0
    for k in ('paths','pairs','pair','array_sha256','selector_sha256'):assert deploy[k]==old[k]
    assert deploy['predecessor']==old['signature']
    info=read('weights/router.json')
    assert all(info[k]==v for k,v in deploy.items())
    assert deploy['router_sha256']==digest('weights/router.pt')
    assert all(np.array_equal(deploy[key],sol[key][i]) for key in ('theta','raw64','raw32'))
    before=model16.load_router(BASE/'weights/router.pt','cpu')
    after=model16.load_router('weights/router.pt','cpu')
    new=after.state_dict();ref=before.state_dict()
    assert new.keys()==ref.keys()==deploy['tensor_sha256'].keys()
    assert all(not p.requires_grad for p in after.parameters())
    for k in ref:
        v=new[k].numpy()
        assert sha(v.tobytes())==deploy['tensor_sha256'][k]
        if k.startswith('gate.2.'):continue
        assert v.shape==ref[k].shape and v.tobytes()==ref[k].numpy().tobytes(),k
    actual=np.r_[new['gate.2.weight'].numpy()[0],new['gate.2.bias'].numpy()]
    assert actual.dtype==np.float32 and actual.tobytes()==sol['raw32'][i].tobytes()
    pkg=torch.load('weights/router.pt',map_location='cpu',weights_only=True)
    for k in ('protocol','signature','lambda','fit_signature'):assert pkg[k]==deploy[k]
    return before,after,len(ref)-2


def check_scores(d,sol,pred,i,before,after,readonly):
    import torch
    h=d['h'].astype(np.float64)
    assert pred['score'].shape==(3,len(h))
    r16=np.r_[before.gate[2].weight.numpy()[0],before.gate[2].bias.numpy()]
    raw=np.vstack([r16,sol['raw32']])
    values=np.vstack([d['gate'],pred['score']])
    reference=h@raw[:,:-1].T+raw[:,-1]
    # Forward error bound for an FP32 dot product with a separate final bias.
    bound=(np.abs(h)@np.abs(raw[:,:-1]).T+np.abs(raw[:,-1]))*66*np.finfo('f').eps
    errors=np.abs(reference-values.T)
    assert np.all(errors<=bound+1e-36)
    if not readonly:
        assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0)
        assert not torch.backends.cuda.matmul.allow_tf32
        layers=[before.gate[2].cuda()]
        for j in range(3):
            if j==i:
                layers.append(after.gate[2].cuda())
            else:
                layer=torch.nn.Linear(64,1,dtype=torch.float32).requires_grad_(False)
                layer.load_state_dict({'weight':torch.from_numpy(raw[j+1:j+2,:64]),'bias':torch.from_numpy(raw[j+1,64:])})
                layers.append(layer.cuda().eval())
        # One original active slot per four-row invocation. A different padding
        # pattern independently checks that proposals from other slots cannot affect this score.
        data=np.zeros((len(h),4,64),dtype='f')
        data[np.arange(len(h)),d['slot']]=h
        with torch.inference_mode(),torch.autocast('cuda',enabled=False):
            chunks=torch.from_numpy(data).cuda().unbind(0)
            for idx,f in enumerate(layers):
                got=torch.cat([f(x) for x in chunks]).view(-1,4).cpu().numpy()[np.arange(len(h)),d['slot']]
                assert got.tobytes()==values[idx].tobytes(),('B4 gate drift',idx,float(np.max(abs(got-values[idx]))))
    return dict(max_abs_64_vs_32=errors.max(axis=0).tolist(),values_sha256=sha(values.tobytes()),
        scores_per_layer=len(h),heads=4,selection_score_sha256=sha(values[1+i].tobytes()))


def main(readonly):
    read_rule();old=weights()
    labels=signed('checks/labels.json')
    verify(labels['source']);verify(labels['files'])
    fit=signed('checks/fit.json')
    verify(fit['source']);verify(fit['files'])
    assert fit['input']==hashobj(fit['source'])
    restart=signed('checks/restart_fit.json')
    verify(restart['files'])
    assert restart['input']==fit['input'] and restart['identical']
    r=restart['receipt']
    assert len({a['pid'] for a in r.values()})==5
    assert all(r['resume'][k]==v for k,v in r['continuous'].items() if k!='pid')
    assert all(r[k]['shard']==3 and r[k]['stage']==k for k in ('mean','variance','normal_equations'))
    deploy=read('plans/deployment.json')
    assert deploy['signature']==hashobj({k:v for k,v in deploy.items() if k not in ('signature','router_sha256')})
    verify(deploy['source'])
    assert fit['signature']==deploy['fit_signature']
    d=arrays('results/labels.npz')
    control=reconstruct(d,labels)
    sol=arrays('checkpoints/fit/solutions.npz')
    pred=arrays('results/fit_predictions.npz')
    assert str(sol['signature'])==str(pred['signature'])==fit['input']
    txt=arrays('checkpoints/fit/order.npz')
    assert np.array_equal(txt['branch_key'],d['branch_key'][d['split']=='train'])
    assert hashobj(txt['branch_key'].tolist())==fit['order']
    diff=recompute(d,sol,fit['selection'])
    i=check_selection(d,fit['selection'],sol,pred)
    assert i==fit['index'] and deploy['lambda']==fit['lambda']==[.01,.1,1.][i]
    for k in ('loss','G','split_rate'):assert deploy[k]==fit[k]==fit['selection'][i][k]
    check_offline(d,control,pred['score'][i]>0)
    before,after,n=check_package(old,deploy,sol,i)
    evidence=check_scores(d,sol,pred,i,before,after,readonly)
    receipt=dict(status='PASS',source=hashes(['src/audit_fit17.py','weights/router.pt','weights/router.json',
        'plans/deployment.json','checks/labels.json','checks/fit.json','checks/restart_fit.json']),predecessor_files=SHA16,
        deployment=deploy['signature'],labels=labels['signature'],fit=fit['signature'],paired=len(d['y']),
        qr_max_abs=diff,unchanged_tensors=n,trained_parameters=65,operator=evidence,**{'lambda':deploy['lambda']})
    if readonly or Path(AUDIT).exists():
        recorded=signed(AUDIT)
        for k,v in receipt.items():assert recorded[k]==v,k
        assert recorded['gpu'] and recorded['bitwise_gate_scores']
    else:
        receipt.update(gpu=os.environ['CUDA_VISIBLE_DEVICES'],bitwise_gate_scores=True)
        save(AUDIT,dict(receipt,signature=hashobj(receipt)))
    print('R17 independent raw terminal, design, choice, package and score checks passed',
          receipt['deployment'],receipt['paired'],receipt['lambda'],flush=True)


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--readonly'])
    if sys.argv[1:]:main(True)
    else:
        with locked('audit_fit17'):main(False)
