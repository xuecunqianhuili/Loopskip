"""Derive exports from independent trajectories and cross-check the actual routed replay."""
import numpy as np
from summarize import *
from route import evaluate
def analysis():
    data={};runs=[];win=[];route=[];refs=json.loads((R/'freeze.json').read_text())['best']
    for split in ('dev','test'):
        rows,y,timing=read(split)
        report,dec,y=evaluate(split)
        actual=[];ids=[];logged=[];labels=[]
        for file in sorted((R/f'raw/actual_{split}').glob('*.npz')):
            with np.load(file) as x:
                meta=json.loads(str(x['report'])); logged.append(meta);actual.extend(x['router']);ids.extend(x['ix']);labels.extend(meta['labels'])
                for tr in meta['paths']:
                    assert sum(map(len,tr['actual']))==36
        if actual:
            assert ids==[r['idx'] for r in rows]
            assert np.array_equal(labels,np.where(dec['frozen_score']>0,'C','A'))
            y['replayed']=np.stack(actual).astype(float)
            ref=np.where((dec['frozen_score']>0)[:,None,None],y['C'],y['A'])
            assert abs(y['replayed']-ref).max()<1e-4
            timing['max_routed_error']=float(abs(y['replayed']-ref).max())
            timing['actual_MSE']=float(((y['replayed']-y['target'])**2).mean())
            for key in ['action_inclusive_ms','route_us','copy_us']:
                timing[key]=np.percentile([a[key] for a in logged],[50,95]).tolist()
        summary,w,r,a=stats(split,rows,y,refs)
        for i,entry in enumerate(r):
            for k,v in dec.items():entry[k]=v[i]
            entry['mode']='leave_demo_out' if split=='dev' else 'frozen'
            entry['actual_frozen']=labels[i] if labels else ''
            entry['calls']=36 if labels else ''
            entry['oracle_gain']=w[i]['C_mse']-min(w[i]['A_mse'],w[i]['C_mse'])
            entry['frozen_gain']=w[i]['C_mse']-w[i]['router_mse']
        ep=np.array([row['ep'] for row in rows])
        sw=np.array([row['switch'] for row in rows])
        s=scores(y)
        conditions={}
        for flag,mask in [('switch',sw),('stable',~sw)]:
            conditions[flag]={}
            for k,j in [('C','A'),('D','B'),('router','A')]:
                d=(s[k]['mse']-s[j]['mse'])[mask]
                conditions[flag][k+j]=ci(d,ep[mask])
        # Empirical reweighting sensitivity, not a population estimate.
        rate=27219/265729
        sens={k:rate*v['mse'][sw].mean()+(1-rate)*v['mse'][~sw].mean() for k,v in s.items()}
        data[split]=dict(**summary,routing=report,timing=timing,conditions=conditions,sensitivity=sens)
        runs.extend(a);win.extend(w);route.extend(r)
    assert len(win)==len(route)==160
    csvout('runs.csv',runs);csvout('paired_windows.csv',win);csvout('routing.csv',route)
    (R/'summary.json').write_text(json.dumps(data,indent=2))
    for split,d in data.items():print(split,d['routing'],d['timing'],d['conditions'])
if __name__=='__main__':analysis()
