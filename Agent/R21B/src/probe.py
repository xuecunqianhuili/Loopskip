from learn import *
from diagnose import fold_ids
from scipy.stats import rankdata,spearmanr
import csv
def data():
 d,tr=get_data()
 f=R21/'results/labels.csv'
 assert digest(f)==read('plans/protocol.json')['spec']['archive']['results/labels.csv']
 z=[r for r in csv.DictReader(open(f)) if r['split']=='train']
 assert len(z)==5760 and np.array_equal(d['branch_key'][tr],[r['branch_key'] for r in z])
 ends={k:np.array([int(r['end_'+k]) for r in z]) for k in ('A','B','F','S')}
 ends['42']=np.where(d['g'][tr]>0,ends['B'],ends['A'])
 r=d['R_42'][tr].astype(int); metrics=[]
 for k in ['F','S']:
    out=d['R_'+k][tr].astype(int);difference=ends[k]-ends['42'];harm=(out<r)
    both=(out*r)>0
    dose=np.tanh(difference/16)*both
    metrics.extend([out-r,dose,harm.astype(int),(harm|(both&(difference>=8))).astype(int),both.astype(int),abs(dose)])
 y=np.stack(metrics,1)
 return d,tr,y
def oof(d,tr,y,kind):
 x=xdata(d,kind)[tr]
 fold=fold_ids({k:v[tr] for k,v in d.items()})
 o=np.empty_like(y)
 for i in range(6):
    w,b,_=ridge(x[fold!=i],y[fold!=i])
    o[fold==i]=x[fold==i]@w.T+b
 return o,fold
def auc(target,score):
 a=np.asarray(target,dtype=bool);r=rankdata(score);n=a.sum()
 return float((r[a].sum()-n*(n+1)/2)/(n*(len(a)-n)))
def diag():
 d,tr,y=data()
 out={}
 for kind in ('h','hm'):
    o,fold=oof(d,tr,y,kind)
    r=d['R_42'][tr]==1;res={}
    for side,m in [('F',0),('S',6)]:
        net,dose,harm,risk,both,absolute=y[:,m:m+6].T
        other=net!=0;pos=net>0
        valid=both>0
        def score(a):
            return {'direction':auc(pos[other],a[other]),'avoid_harm':auc(harm[r],-a[r]),
                'avoid_delay':auc(risk[r],-a[r]),'correlation':float(spearmanr(-dose[valid],a[valid]).statistic),
                'events_in_lowest_risk_decile':int(harm[r][np.argsort(-a[r])[:sum(r)//10]].sum())}
        res[side]=dict(changed=int(np.count_nonzero(dose)),delays=int(sum(risk)),net=score(o[:,m]),
            signed_delay=score(-o[:,m+1]),harm=score(-o[:,m+2]),delay_risk=score(-o[:,m+3]),abs_shift=score(-o[:,m+5]),
            joint=score(o[:,m]-.08*o[:,m+1]))
    out[kind]=res
 atomic(D/'results/probe.json',out)
 print(json.dumps(out,indent=1))
if __name__=='__main__':diag()
