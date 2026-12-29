"""Descriptive check on simulation development labels. No official cases or parameter writes."""
from common20 import *
from collections import Counter
import numpy as np
def check_dev():
    from bundle20 import check_pack
    check_pack(True)
    fit=read('checks/fit.json')
    z=np.load('labels/sim.npz',allow_pickle=False)
    ridge=np.load('results/ridge_labels.npz',allow_pickle=False)
    pred=np.load('results/ridge_predictions.npz',allow_pickle=False)
    selected=fit['selected']
    i=next(i for i,r in enumerate(fit['selection']) if r['lambda']==selected['lambda'])
    check(all(np.array_equal(ridge[k],z[k]) for k in ('task','split','root','anchor','R','R0','h','u','gate')),'calibration inputs')
    y=z['R']-z['R0'];dev=z['split']=='dev'
    check(np.array_equal(y,ridge['y']) and sum(dev)==1152,'paired gain')
    old=z['gate']>0
    new=pred['score'][i]>0
    check(np.array_equal(pred['decision'][i],np.where(new,z['u'],0)),'deployed switch')
    changes={}
    for a,b in [(False,False),(True,True),(True,False),(False,True)]:
        m=dev&(old==a)&(new==b)
        changes[f'{int(a)}{int(b)}']=dict(n=int(m.sum()),positive=int(sum(y[m]==1)),negative=int(sum(y[m]==-1)),net=int(y[m].sum()))
    for key,mask in [('Initial',old),('R20',new)]:
        v=fit['diagnostics'][key]
        check(v['wins']==sum(y[dev&mask]>0) and v['losses']==sum(y[dev&mask]<0),'signed outcomes')
        check(abs(v['G']-float(y[dev&mask].sum())/1152)<1e-12,'dev gain')
    doc=dict(status='PASS',inputs=sha('labels/sim.npz'),fit=sha('checks/fit.json'),changes=changes,
             same_gain=[r['lambda'] for r in fit['selection'] if abs(r['G']-selected['G'])<=1e-12],
             flips=[selected['train_decision_flips'],selected['dev_decision_flips']])
    if 'publish' in sys.argv:put('checks/gate_changes.json',doc,True)
    check(read('checks/gate_changes.json')==doc,'change receipt')
    print(doc)
if __name__=='__main__':check_dev()
