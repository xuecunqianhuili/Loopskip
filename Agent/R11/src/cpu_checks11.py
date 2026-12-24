"""In-memory numerical unit tests with no episode files or production decisions."""
import numpy as np
from common import C,save
from collections import defaultdict
import stats11 as st
from decision11 import pick
import itertools
from scipy.stats import binomtest
def run():
    for counts,tb,exp in [(((1920,455),(1919,484)),.8,'A'),(((1899,475),(1900,450)),.99,'B'),
                         (((1925,457),(1920,455)),.95,'B'),(((1926,457),(1920,455)),.90,'A'),
                         (((1925,458),(1920,455)),.88,'A'),(((1899,455),(1900,449)),.90,None),
                         (((1905,452),(1900,450)),.95,'B'),(((1905,452),(1900,450)),.951,'A')]:
        s={r:dict(success=n,long=l,basic=n>=1900 and l>=450,desired=n>=1920 and l>=455) for r,(n,l) in zip('AB',counts)}
        assert pick(s,dict(A=100,B=tb*100))['fast']==exp
    anchors={k:(str(k),'hash',0,'id',0,5,1) for k in st.KEYS}
    fn=st.read_group
    def fixture(model,r,seed,a,table):
        w=np.zeros((40,50),dtype='i1')
        w[1:,0:('SCAB'.index(r)+1)*10]=1
        if seed==43:w[1:5]=1-w[1:5]
        return w,np.ones((40,50,2))*('SCAB'.index(r)+1),st.bootstrap(w),{k:dict(anchor=v) for k,v in a.items()}
    st.read_group=fixture
    tab=defaultdict(list)
    try:st.analyze('unit',anchors,tab)
    finally:st.read_group=fn
    all_ba=next(k for k in tab['paired'] if k['comparison']=='B-A' and k['scope']=='all')
    assert all_ba['W']==390 and all_ba['L']==0 and all_ba['delta_pp']==19.5
    assert all_ba['mcnemar_p']==binomtest(390,390).pvalue
    assert tab['per_task'][0]['mcnemar_p']==1 and tab['paired_time'][11]['x_wall_s']=='NA'
    assert sum(i['n'] for i in tab['transition'] if i['scope']=='all')==4000
    assert tab['paired_time'][0]['delta_wall_s']==1
    assert all(len(tab[t])==n for t,n in dict(paired=110,per_task=400,paired_time=510,noise=44,transition=352).items())
    save(C/'cpu_checks.json',dict(status='PASS',purpose='synthetic in-memory statistics only',tier_tests=8,
        scope_tests=['counts','degenerate exact test','time NA','transitions','within-task bootstrap','sign of time difference']))
if __name__=='__main__':run()
