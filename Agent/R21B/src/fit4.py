from probe import *
def median(q):
 assert q.dtype==np.float32 and np.max(q[:,2])==-1
 eta=np.float32(np.median(-q[:,0]))
 choice=predict(*q.T,eta)
 counts=[int(np.sum(choice==k)) for k in BUDGETS]
 return dict(eta=float(eta),dev_counts=counts,dev_requests=len(choice),dev_mean=float(choice.mean()),proportions=[n/len(choice) for n in counts],
    counts=list(allocation(counts)),target=40.5,rule='Median held-out prediction. Standard on exact tie. No online quotas.')
def run():
 d,tr,y=data()
 w,b,fit=ridge(xdata(d,'hm')[tr],(y[:,2]+.08*y[:,5])[:,None])
 fit.update(definition='Harm risk plus .08 times completion sensitivity. Lower budget secondary objective.',oof=read('results/fast_quartiles.json'))
 trans=np.array([[-1.],[0.],[0.]])
 export('C4','Reduced budget. Charge Fast by fitted risk, retain R17 otherwise',d,tr,'hm',
       [(trans@w,trans@b+np.array([0,0,-1]),'linear')],fit,
       ['src/fit4.py','src/probe.py','src/safety_probe.py','plans/C4.md','results/fast_quartiles.json'],custom=median)
if __name__=='__main__':run()
