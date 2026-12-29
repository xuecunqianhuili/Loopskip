"""Independent final numerical checks from records verified by audit24."""
from common24 import *
import csv, math, numpy as np
from collections import defaultdict,Counter
def table(name):
    with open('results/'+name+'.csv',encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def reconcile():
    a=read('checks/audit.json'); s=read('checks/stats.json'); g=read('checks/graphaudit.json')
    check(a['status']==g['status']=='PASS' and s['status']=='COMPLETE' and s['paired_n']==a['five_way']==1200,'partial inputs')
    check(ident()==a['signature']==s['protocol_sha256']==g['signature'],'identity')
    check(g['formal_plans']==a['new_plans']==a['unique_requests']==a['unique_text_requests']==216000 and a['new_controls']==2592000 and a['new_calls']==9504000,'totals')
    check(s['available_new_calls']==g['formal_calls']=={'S':3240000,'F':2808000,'D':3456000},'budgets')
    for k,h in s['file_sha256'].items():check(sha('results/'+k)==h,k)
    check(sha('results/paired.csv')==a['paired_sha256']==s['paired_sha256'],'pairs')
    v=table('paired')
    check(len(v)==len({r['pairing_key'] for r in v})==len({r['id'] for r in v})==1200,'unique')
    rates=table('rates'); diffs=table('contrasts')
    check(len(rates)==135 and len(diffs)==189,'full tables')
    def scope(row):return row['task'] or row['scope']
    by=defaultdict(list); groups={}
    for r in v:
        check(int(r['five_way_verified'])==1 and all(r[k+'_verified'] in ('True','1') for k in 'PBSFD'),'unverified row')
        by[r['task']].append(r);groups[r['task']]=r['group']
    check(len(by)==24 and Counter(groups.values())==Counter(Close=6,Novel=18),'groups')
    rng=np.random.default_rng(42)
    values=defaultdict(list); boot=defaultdict(list)
    for task,rows in sorted(by.items()):
        check(len(rows)==50,'task n')
        x=np.array([[int(r[k]) for k in 'PBSFD'] for r in sorted(rows,key=lambda v:v['id'])],dtype=np.int32)
        check(np.isin(x,[0,1]).all(),'binary')
        indices=rng.integers(50,size=(20000,50),dtype=np.int32)
        draws=x[indices].sum(axis=1)
        for key in (task,groups[task],'overall'):
            values[key].append(x);boot[key].append(draws)
    def calc(m):
        p,b,s,f,d=m.T
        return {'B-S':b-s,'F-P':f-p,'S-P':s-p,'B-F':b-f,'D-S':d-s,'B-P':b-p,'I':b+p-f-s}
    for k in values:
        x=np.vstack(values[k]); draws=np.sum(boot[k],axis=0); n=len(x)
        scores={r['path']:r for r in rates if scope(r)==k}
        tests={r['contrast']:r for r in diffs if scope(r)==k}
        for j,path in enumerate('PBSFD'):
            z=scores[path]
            check(int(z['successes'])==x[:,j].sum() and int(z['n'])==n and int(z['missing'])==0 and
                math.isclose(float(z['percent']),x[:,j].mean()*100) and int(z['calls_total'])==n*60*[42,42,45,39,48][j],('rate',k,path))
        b=calc(draws)
        for code,vector in calc(x).items():
            row=tests[code]
            lo,hi=np.quantile(b[code],[.025,.975])*100/n
            for col,num in [('delta_pp',vector.sum()*100/n),('ci_low_pp',lo),('ci_high_pp',hi)]:
                check(abs(float(row[col])-num)<1e-9,(k,code,col))
            check(int(row['net'])==vector.sum() and int(row['n'])==n,'point estimates')
            if code=='I':
                check(not row['p_exact'] and not row['W'] and not row['L'],'I testing')
                continue
            w,l=map(int,((vector>0).sum(),(vector<0).sum()))
            p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/(2**(w+l)))
            aa,bb=(x[:,'PBSFD'.index(m)] for m in code.split('-'))
            check(int(row['W'])==w and int(row['L'])==l and int(row['both_success'])==(aa*bb).sum() and
                  int(row['both_failure'])==((1-aa)*(1-bb)).sum() and math.isclose(float(row['p_exact']),p,rel_tol=1e-12),(k,code,'discordance'))
    check([r['contrast'] for r in diffs if r['role']=='primary']==['B-S'],'primary')
    check(a['successes']=={p:int(np.vstack(values['overall'])[:,i].sum()) for i,p in enumerate('PBSFD')},'successes')
    return dict(signature=ident(),scope_count=len(values),rates=len(rates),contrasts=len(diffs),status='PASS',code=sha(__file__),
        verified=fingerprint(['checks/audit.json','checks/graphaudit.json','checks/stats.json','results/paired.csv','results/contrasts.csv','results/rates.csv']))
if __name__=='__main__':
    proof=reconcile()
    if '--write' in sys.argv:put('checks/reconciliation.json',proof)
    check(read('checks/reconciliation.json')==proof,'independent reproduction')
    print(proof)
