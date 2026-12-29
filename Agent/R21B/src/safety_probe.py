from probe import *
def verify():
 d,t,y=data()
 x=xdata(d,'hm')[t]
 z=np.zeros(len(x));fold=fold_ids({k:v[t] for k,v in d.items()})
 for i in range(6):
    j=fold!=i
    y0=y[:,2]+.08*y[:,5]
    w,b,_=ridge(x[j],y0[j,None])
    z[~j]=(x[~j]@w.T+b)[:,0]
 order=np.argsort(z)
 result=[]
 for ii,v in enumerate(np.array_split(order,4)):
    result.append(dict(quartile=ii+1,n=len(v),harm=int(y[v,2].sum()),rescued=int(sum(y[v,0]>0)),delay_or_harm=int(y[v,3].sum()),median_pred=float(np.median(z[v]))))
 atomic(D/'results/fast_quartiles.json',result)
 print(result)
if __name__=='__main__':verify()
