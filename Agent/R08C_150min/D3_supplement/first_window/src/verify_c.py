"""Independent B4 checkpoint audit and cross-tabulation from the six raw files (complete groups only)."""
import csv,sys,time,os,math,json,hashlib
from pathlib import Path as P
from collections import Counter
from itertools import product
from guard import B,ROOT,read,digest,now,atomic
from paths import need
from runner import elapsed
def hist(i):
    return (B if i.startswith('A') else ROOT)/'results'/i/'episodes.jsonl'
def raw(i):
    with hist(i).open() as f:return [json.loads(row) for row in f]
def tab(k):
    with P('results',k+'.csv').open(newline='') as f:return list(csv.DictReader(f))
def verify():
    need(P.cwd()==ROOT and not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    info=read('checks/diagnosis.json')
    need(not info['errors'],'invalid diagnostic joins')
    for k,v in info['tables'].items():
        need(v['sha256']==digest('results/'+k+'.csv') and len(tab(k))==v['rows'],('table',k))
    for p,h in read('plans/ready.json').items():need(digest(p)==h,p)
    plan=[json.loads(r) for r in P('plans/episodes.jsonl').read_text().splitlines()]
    ids=[i for i in ['D0','D1','D2','D3'] if info['coverage'][i]['status']=='complete']
    need(ids==['D'+str(n) for n in range(len(ids))],'order')
    cases={}
    if ids:
        from check_cases_c import check
        for i in ids:
            cases[i]=check(i)
            need(cases[i]['passed'] and cases[i]['pairing_ok'],('proof',i))
            print('proof',i,now(),flush=True)
    # The incomplete group's gate and wave integrity can be audited independently
    # of its success counts. Do not add its records to paired analysis.
    partial_proofs={}
    for i in [x for x in ('D0','D1','D2','D3') if x not in ids]:
        meta=P('results',i,'PARTIAL.json')
        if meta.is_file() and read(meta)['episodes']==0:
            need(hist(i).stat().st_size==0 and not list(P('checkpoints',i).glob('wave-*.json')) and
                 read(meta)['missing_waves']==list(range(500)) and digest(hist(i))==read(meta)['sha256'],'empty wave archive')
            partial_proofs[i]=dict(excluded_from_outcomes=True,verified_wave_count=0)
        if not P('checks',i,'gates.json').is_file():continue
        from check_cases_c import prepare,structure,g3,proof_index,verify_wave
        ctx=prepare(i)
        _,gate=g3(ctx,proof_index(ctx))
        evidence=dict(g3=gate,structure=structure(ctx),excluded_from_outcomes=True)
        partial_proofs[i]=evidence
        m=P('results',i,'PARTIAL.json')
        if not m.is_file():continue
        x=read(m);waves=x['waves'];r=raw(i)
        need(x['excluded_from_all_paired_statistics'] and info['coverage'][i]['status']=='partial'
             and x['sha256']==digest(hist(i)) and x['episodes']==4*len(set(waves))==len(r)<2000
             and sorted(waves+x['missing_waves'])==list(range(500)),('partial proof',i))
        for idx,w in enumerate(waves):
            commit=verify_wave(ctx,P('checkpoints',i),w)
            need(r[4*idx:4*idx+4]==[dict(z,commit_hash=commit['sha256'],signature=ctx['signature']) for z in commit['body']['results']],('partial proof',i,w))
        evidence.update(verified_wave_count=len(waves),file_sha256=x['sha256'])
    keys=('suite','task_id','init_state','task_name','worker','wave','slot','uuid','egl')
    rows={};suc={}
    for i in ['A0','A1']+ids:
        rows[i]=raw(i);a=rows[i]
        need(len(a)==2000 and info['coverage'][i]['sha256']==digest(hist(i)),('rows',i))
        need(all(all(old[k]==r[k] for k in keys) for old,r in zip(plan,a,strict=True)),('task/slot',i))
        need(all(all(ref[k]==r[k] for k in ('protocol_hash','first_frame_hash','stabilized_state_hash')) for ref,r in zip(rows['A0'],a,strict=True)),('pairing',i))
        suc[i]=[int(x['success']) for x in a]
    old=[k for k in range(2000) if not suc['A0'][k] and not suc['A1'][k]]
    need(Counter(zip(suc['A0'],suc['A1']))=={(1,1):1894,(0,1):39,(1,0):39,(0,0):28},'historical reference')
    scopes={'all':list(range(2000))}
    for j,s in enumerate(('spatial','object','goal','long')):
        scopes[s]=list(range(500*j,500*j+500))
        for t in range(10):scopes[s+'/'+str(t)]=scopes[s][50*t:50*t+50]
    for name,w in (('long_4_6_8',True),('long_other',False)):
        scopes[name]=[j for j in scopes['long'] if (plan[j]['task_id'] in (4,6,8))==w]
    scopes['original28']=old
    for s in ('long','long/4','long/6','long/8','long_4_6_8','long_other'):
        k=sorted(set(old).intersection(scopes[s]))
        if k:scopes['original28_'+s]=k
    def proof_pair(label,scope,r):
        x,y=label.split('-');idx=scopes[scope]
        a=sum(suc[x][j] for j in idx);b=sum(suc[y][j] for j in idx)
        s=sum(suc[x][j]*suc[y][j] for j in idx)
        w=a-s;l=b-s;n=len(idx)
        target=dict(n=n,X_success=a,Y_success=b,W=w,L=l,both_success=s,both_failure=n-a-b+s,W_plus_L=w+l,W_minus_L=w-l)
        need(all(int(r[k])==v for k,v in target.items()) and a-b==w-l,('paired',label,scope))
        need(float(r['disagreement_rate'])==(w+l)/n and float(r['delta_pp'])==100*(w-l)/n,'rates')
        if r.get('p','NA')!='NA':
            from scipy.stats import binomtest
            p=binomtest(w,w+l,.5,alternative='two-sided').pvalue if w+l else 1.
            need(math.isclose(p,float(r['p']),abs_tol=1e-15,rel_tol=1e-13),'p')
        return w+l
    pp=tab('paired')
    expected=[p for p in ('D0-D1','D2-D3','D2-D0','D3-D1') if all(i in ids for i in p.split('-'))]
    need(Counter((r['pair'],r['scope']) for r in pp)==Counter(product(expected,scopes)),'paired count')
    for r in pp:
        proof_pair(r['pair'],r['scope'],r)
        need((r['p']!='NA')==(r['scope'] in ('long','all')),'test scope')
    drifts={}
    for i,m in cases.items():
        mismatch={k:v for k,v in m['g3']['vs_formal']['differences'].items() if v}
        if mismatch:drifts[i+' vs G3']=mismatch
    replay=tab('replay_diff')
    pairs=[p for p in ('D0-A0','D1-A1') if p[:2] in ids]
    fields=['stabilized_state_hash','first_frame_hash','noise_hash','first_plan_hash','first_action_hash','planning_hashes','actions_hash','command_hashes','steps','terminal','success']
    need(Counter((r['pair'],r['scope'],r['field']) for r in replay)==Counter(product(pairs,scopes,fields)),'replay count')
    for r in replay:
        scope=r['scope'];k=r['field'];p=r['pair'];x,y=p.split('-')
        def val(row):return row['planning_hashes'][0] if k=='first_plan_hash' else row.get(k)
        v=[(val(rows[x][j]),val(rows[y][j])) for j in scopes[scope]]
        seen=[a!=b for a,b in v if a is not None and b is not None]
        need(len(seen)==int(r['compared']) and (str(sum(seen)) if seen else 'NA')==r['mismatch'],(p,scope,k,'coverage'))
        if k=='success':proof_pair(p,scope,r)
        if scope=='all' and any(seen):drifts.setdefault(p,{})[k]=sum(seen)
    d=tab('transition')
    state=['slow_only','fast_only','both_success','both_failure']
    def tag(x,y):return {(1,0):state[0],(0,1):state[1],(1,1):state[2],(0,0):state[3]}[x,y]
    def way(j):return tag(suc['D0'][j],suc['D1'][j]),tag(suc['D2'][j],suc['D3'][j])
    if 'slow43_by_state42' in info['tables']:
        margins=tab('slow43_by_state42')
        desired=[]
        if 'D2' in ids:
            for scope in ('all','long','long/4','long/6','long/8','long_4_6_8','long_other'):
                c=Counter((tag(suc['D0'][j],suc['D1'][j]),suc['D2'][j]) for j in scopes[scope])
                for label in state:
                    yes,no=c[label,1],c[label,0]
                    desired.append([scope,label,yes+no,yes,no])
        need([[m['scope'],m['state42'],int(m['n']),int(m['D2_success']),int(m['D2_failure'])] for m in margins]==desired,'42/slow 43 margins')
    need(len(d)==(len(scopes)*16 if len(ids)==4 else 0),'transition count')
    if len(ids)==4:
        tt={(r['scope'],r['from42'],r['to43']):int(r['count']) for r in d}
        need(len(tt)==len(d),'duplicate transitions')
        for scope,idx in scopes.items():
            c=Counter(way(j) for j in idx)
            need(all(tt[scope,a,b]==c[a,b] for a,b in product(state,repeat=2)),('transition',scope))
            both=[way(j) for j in idx if way(j)[0] in state[:2]]
            keep=sum(a==b for a,b in both);reverse=sum(b in state[:2] and a!=b for a,b in both)
            new=sum(way(j)[0] in state[2:] and way(j)[1] in state[:2] for j in idx)
            m=info['transition'][scope]
            need((m['C'],m['R'],m['D'],m['new_disagreements_43'])==(keep,reverse,len(both),new),'retained')
            for key,v,n in [('C_over_D',keep,len(both)),('R_over_D',reverse,len(both)),('C_plus_R_over_D',keep+reverse,len(both)),('C_over_C_plus_R',keep,keep+reverse)]:
                need(m[key]==(v/n if n else None),(key,scope))
        for k,r in zip(old,tab('original28'),strict=True):
            need((int(r['wave']),int(r['slot']))==divmod(k,4) and (r['state42'],r['state43'])==way(k),'28')
    return dict(utc=now(),elapsed_s=elapsed(),passed=not drifts,all_four=len(ids)==4,validated_groups=ids,verified_episodes=2000*len(ids),cases=cases,
        replay_drift=drifts,paired_rows=len(pp),transition_rows=len(d),replay_diff_rows=len(replay),tables=info['tables'],historical_verified=True,partial_proofs=partial_proofs,
        incomplete=[i for i in ('D0','D1','D2','D3') if i not in ids],scripts={str(p):digest(p) for p in sorted(P('src').glob('*_c.py'))})
if __name__=='__main__':
    q=verify();print(json.dumps({k:v for k,v in q.items() if k not in ('cases','tables','scripts')},ensure_ascii=False))
