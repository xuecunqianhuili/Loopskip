"""Synthetic controls for R02 stats. No dataset or experiment artifacts accessed."""
import numpy as np
import stats as s

def exact_bootstrap():
    t=np.array([0,0,0,1,1,1,1])
    ep=np.array([1,1,2,3,4,4,4])
    v=np.array([2.,3.,5.,4.,-1.,-4.,1.])
    check=s.stratified_ci(v[:,None],t,ep,draws=2000)
    rng=np.random.default_rng(s.SEED)
    table=np.zeros(2000)
    for task in (0,1):
        labels=np.unique(ep[t==task])
        for j,pair in enumerate(rng.choice(labels,size=(2000,2))):
            table[j]+=np.r_[v[ep==pair[0]],v[ep==pair[1]]].mean()/2
    np.testing.assert_allclose(check[:,0],np.quantile(table,[.025,.975]))
    assert s.vector_mean(v,t)==(v[:3].mean()+v[3:].mean())/2

def direction():
    t=np.ones((5,8,7))
    t[:4,3:,6]=-1
    p=np.ones_like(t)
    p[0,4:,6]=-1
    p[1,1:,6]=-1
    p[2,:2,6]=-1
    p[3,:2,6]=-1
    p[3,5:,6]=-1
    p[4,1:3,6]=-1
    m=s.vector_metrics(p,t,p)
    np.testing.assert_equal(m['offset'],[1,-2,np.nan,2,np.nan])
    assert m['missed'].tolist()==[False,False,True,False,False]
    assert m['spurious'].tolist()==[False,False,False,False,True]

def fake_dev():
    n=128
    ix=np.arange(n)
    task=ix//16
    roster=[dict(task=int(t),ep=i//4,idx=i*8,switch=i%4==0,suite='libero_10') for i,t in enumerate(task)]
    target=np.ones((n,8,7))
    target[::4,4:,6]=-1
    arrays={k:target.copy() for k in ('target',)+s.FIXED}
    for k,offset in dict(A=1,G6=0,P00=2*(ix%2),P01=2*(1-ix%2),P10=3,P11=3).items():
        arrays[k][:,:,0]+=np.broadcast_to(offset,(n,))[:,None]
    def analyze():
        metrics,_=s.oracles(arrays)
        best=s.identify_best(metrics,task,np.ones(n,bool))
        return s.summarize_group('dev',roster,arrays,best,draws=200)
    summary,rows=analyze()
    assert summary['decision']['selected_x']==0
    np.testing.assert_allclose(summary['all']['effects']['min_three-A']['delta'],-1/7)
    assert summary['all']['room']['X0']['freq']=={'P00':64,'P01':64}
    assert '交互' in s.markdown(summary) and len(rows)==n
    assert s.print_json(summary)
    arrays['P10'],arrays['P11'],arrays['P00'],arrays['P01']=(
        arrays['P00'],arrays['P01'],arrays['P10'],arrays['P11'])
    summary,_=analyze()
    assert not summary['decision']['gates']['X0']['family_pass']
    assert summary['decision']['selected_x']==1
    arrays['A']=target.copy()
    summary,_=analyze()
    assert summary['decision']['selected_x'] is None

if __name__=='__main__':
    exact_bootstrap()
    direction()
    fake_dev()
    print('PASS: variable episode lengths, equal task weights, first same-direction transition, X0/X1/no-go gates and output tables')
