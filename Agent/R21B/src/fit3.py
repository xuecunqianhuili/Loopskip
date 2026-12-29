from probe import *
def fit(x,r,f,s):
    # Anchor mass is uniform because all 40 tasks have the same 48x3 native training design.
    y=np.column_stack([1.-r,r*(1-f),r*(1-s)])
    alpha=float(sum((1-r)*s)/sum(1-r))
    w,b,info=ridge(x,y)
    trans=np.array([[0.,-1.,0.],[0.,0.,0.],[alpha,0.,-1.]])
    info.update(p_rescue_given_failure=alpha,event_counts=y.sum(0).tolist(),
      assumption='S conditional rescue rate pooled across training failures, F receives only the global price. Nonnegative risk approximation.')
    return [(w,b,'relu'),(trans,np.zeros(3),'linear')],info
def run():
 d,tr=get_data()
 f,r,s=[d['R_'+name][tr].astype(float) for name in ('F','42','S')]
 x=xdata(d,'hm')[tr]
 fold=fold_ids({k:v[tr] for k,v in d.items()})
 saved=np.zeros((len(x),3),np.float32)
 effect=np.zeros(len(x),int)
 for i in range(6):
    j=fold!=i
    z,_=fit(x[j],r[j],f[j],s[j])
    block=layers_export(z)
    q=scores(block,x[j]);a=calibrate(*q.T,d['plans'][tr][j])
    o=scores(block,x[~j])
    c=predict(*o.T,np.float32(a['eta']))
    saved[~j]=o
    effect[~j]=np.where(c==39,f[~j]-r[~j],np.where(c==45,s[~j]-r[~j],0))
 z,info=fit(x,r,f,s)
 info['oof']=dict(win=int(sum(effect>0)),loss=int(sum(effect<0)),slow_rescue_vs_all=auc((s>r),saved[:,2]),
     slow_rescue_within_r42_failure=auc(s[r==0]>0,saved[r==0,2]),fast_safety=auc((r>f),-saved[:,0]),
     slow_direction=auc((s>r)[s!=r],saved[s!=r,2]))
 print(info['oof'])
 export('C3','Factor failure opportunity and observed branch harm, pool the conditional rescue rate',d,tr,'hm',z,info,
   ['src/fit3.py','src/probe.py','src/diagnose.py','plans/C3.md'])
if __name__=='__main__':run()
