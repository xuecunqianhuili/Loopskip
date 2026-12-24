"""Independent R08-C outcome diagnostics. Standard library, no policy or simulator imports."""
import collections
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SUITES = ('spatial','object','goal','long')
KEYS = tuple(itertools.product(SUITES,range(10),range(50)))
EXPECTED = set(KEYS)
SEED = dict(D0=42,D1=42,D2=43,D3=43)
REPLAY = ('D0-A0','D1-A1')
PAIRS = ('D0-D1','D2-D3','D2-D0','D3-D1')
STATES = ('slow_only','fast_only','both_success','both_failure')
KEYCOL = 'suite task_id init_state task_name wave slot'.split()
WC = 'X_success Y_success both_success both_failure W L W_plus_L W_minus_L disagreement_rate delta_pp'.split()
FIELDS = ('stabilized_state_hash','first_frame_hash','noise_hash','first_plan_hash',
          'first_action_hash','planning_hashes','actions_hash','command_hashes','steps','terminal','success')
EARLY = 'first_wave first_slot first_plan_number first_control_step resolution'.split()
COMMON = 'pair scope task_name n'.split()
TR = 'scope task_name n from42 to43 count'.split()
RET = ['scope','task_name','n','C','R','D','C_over_D','R_over_D','C_plus_R','C_plus_R_over_D','C_over_C_plus_R',
       'new_disagreements_43','disagreements_43']
for side in STATES[:2]:
    RET.extend(side+'_'+dest for dest in ('D','retain','reverse','to_both_success','to_both_failure'))
SCHEMA = {
    'paired':COMMON+WC+['p'],
    'replay_diff':COMMON+['field','compared','mismatch','missing_X','missing_Y','missing_either']+EARLY+WC,
    'replay_evidence':['pair']+KEYCOL+['field','X','Y','plan_number','control_step','resolution'],
    'transition':TR,
    'slow43_by_state42':['scope','state42','n','D2_success','D2_failure'],
    'retention':RET,
    'transition_episodes':KEYCOL+['original28','state42','state43','change']+list(SEED),
    'original28':KEYCOL+['state42','state43','change']+list(SEED),
    'pairing_errors':['pair']+KEYCOL+['field','X','Y'],
}


def require(x, msg):
    if not x:
        raise ValueError(str(msg))


def strict_object(pairs):
    obj=dict(pairs)
    require(len(obj)==len(pairs),'duplicate JSON field')
    return obj


def is_hash(h):
    return isinstance(h,str) and len(h)==64 and all(ch in '0123456789abcdef' for ch in h)


def row_key(r):
    return r['suite'],r['task_id'],r['init_state']


def metadata(r):
    return {f:r.get(f) for f in KEYCOL}


def read_group(cid):
    path=(ROOT.parent/'R08B_32x10' if cid.startswith('A') else ROOT)/'results'/cid/'episodes.jsonl'
    meta={'status':'missing', 'n':0}
    if not path.exists():
        return meta,None
    rows={}
    try:
        sha=hashlib.sha256()
        with path.open('rb') as f:
            for line in f:
                sha.update(line)
                r=json.loads(line,object_pairs_hook=strict_object)
                k=row_key(r)
                require(r['id']==cid and type(k[1])==type(k[2])==int and k in EXPECTED and k not in rows,('key',k))
                require(type(r['success'])==bool and r['task_name'],('outcome/name',k))
                require(is_hash(r['protocol_hash']),('protocol',k))
                for field in ('stabilized_state_hash','first_frame_hash','first_action_hash','noise_hash','actions_hash'):
                    if r.get(field) is not None:
                        require(is_hash(r[field]),(field,k))
                for field in ('planning_hashes','command_hashes'):
                    if r.get(field) is not None:
                        require(isinstance(r[field],list) and all(map(is_hash,r[field])),(field,k))
                if r.get('steps') is not None:
                    n=r['steps']
                    require(type(n)==int and 0<n<=(700 if k[0]=='long' else 400),('steps',k))
                    if r.get('command_hashes') is not None:
                        require(len(r['command_hashes'])==n,('commands',k))
                    if r.get('planning_hashes') is not None:
                        require(len(r['planning_hashes'])==(n+9)//10,('plans',k))
                if cid in SEED:
                    require(r.get('noise_seed')==SEED[cid],('noise_seed',k))
                rows[k]=r
        meta.update(n=len(rows),sha256=sha.hexdigest(),status='partial')
        if not rows:
            return meta,None
        protocols={r['protocol_hash'] for r in rows.values()}
        require(len(protocols)==1,'mixed protocols')
        meta['protocol_hash']=protocols.pop()
        if cid in SEED:
            hashes={r.get('noise_hash') for r in rows.values()}-{None}
            require(len(hashes)<=1,'multiple noise hashes')
            meta.update(noise_seed=SEED[cid], noise_hash=next(iter(hashes),None),
                        noise_n=sum(r.get('noise_hash') is not None for r in rows.values()))
        if len(rows)<2000:
            return meta,None
        require(set(rows)==EXPECTED,'incomplete keys')
        require(len({(r['wave'],r['slot']) for r in rows.values()})==2000,'duplicate wave slot')
        require({(r['wave'],r['slot']) for r in rows.values()}==set(itertools.product(range(500),range(4))),
                'bad wave/slot grid')
        require(len({(k[:2],r['task_name']) for k,r in rows.items()})==40,'changed task name')
        meta.update(status='complete',success=sum(r['success'] for r in rows.values()))
        return meta,rows
    except (ValueError,TypeError,KeyError,OSError,IndexError) as exc:
        meta.update(status='invalid',n=len(rows),error=str(exc))
        return meta,None


def scopes(old):
    result={'all':KEYS}
    for s in SUITES:
        result[s]=tuple(k for k in KEYS if k[0]==s)
        for t in range(10):
            result[s+'/'+str(t)]=tuple(k for k in result[s] if k[1]==t)
    result['long_4_6_8']=tuple(k for k in result['long'] if k[1] in (4,6,8))
    result['long_other']=tuple(k for k in result['long'] if k[1] not in (4,6,8))
    if old is not None:
        result['original28']=tuple(k for k in KEYS if k in old)
    return result


def exact(w,l):
    n=w+l
    if not n or w==l:
        return 1.
    return min(1.,(2*sum(math.comb(n,i) for i in range(min(w,l)+1)))/(1<<n))


def pairs(x,y,K):
    n=len(K)
    a=sum(x[k]['success'] for k in K)
    b=sum(y[k]['success'] for k in K)
    c=collections.Counter((x[k]['success'],y[k]['success']) for k in K)
    w,l=c[True,False],c[False,True]
    require(n and w-l==a-b and a==c[True,True]+w and n==c[True,True]+c[False,False]+w+l,'pair arithmetic')
    return dict(X_success=a,Y_success=b,both_success=c[True,True],both_failure=c[False,False],
                W=w,L=l,W_plus_L=w+l,W_minus_L=w-l,disagreement_rate=(w+l)/n,delta_pp=100*(w-l)/n)


def raw_value(row,f):
    if f=='first_plan_hash':
        return (row.get('planning_hashes') or [None])[0]
    return row.get(f)


def locate(f,a,b):
    plan=step=None
    level='episode'
    if f in ('planning_hashes','command_hashes'):
        i=next(i for i,(u,v) in enumerate(itertools.zip_longest(a,b)) if u!=v)
        a,b=(a[i] if i<len(a) else 'END'),(b[i] if i<len(b) else 'END')
        if f=='planning_hashes':
            plan=i+1
            step=10*i+1
            level='plan_boundary'
        else:
            step=i+1
            level='command'
    elif f=='first_action_hash':
        step=1
        level='command'
    elif f=='first_plan_hash':
        plan=step=1
        level='plan_boundary'
    elif f in ('stabilized_state_hash','first_frame_hash','noise_hash'):
        step=0
        level='before_control'
    elif f=='steps':
        step=min(a,b)+1
        level='first_unmatched_step'
    return dict(X=a,Y=b,plan_number=plan,control_step=step,resolution=level)


def replay(pair,x,y,groups,aligned,out):
    report={}
    diff={}; missing={}
    for f in FIELDS:
        diff[f]={}
        missing[f]={}
        for k in KEYS:
            a=raw_value(x[k],f)
            b=raw_value(y[k],f)
            if a is None or b is None:
                missing[f][k]=(a is None,b is None)
            elif a!=b:
                row=dict(pair=pair,field=f,**metadata(x[k]),**locate(f,a,b))
                diff[f][k]=row
                out['replay_evidence'].append(row)
    for scope,K in groups.items():
        common=dict(pair=pair,scope=scope,task_name=x[K[0]]['task_name'] if '/' in scope else None,n=len(K))
        wl=pairs(x,y,K) if aligned else {}
        metrics={}
        for f in FIELDS:
            gaps=[missing[f][k] for k in K if k in missing[f]]
            rows=[diff[f][k] for k in K if k in diff[f]]
            compared=len(K)-len(gaps)
            m=dict(compared=compared,mismatch=len(rows) if compared else None,
                   missing_X=sum(g[0] for g in gaps), missing_Y=sum(g[1] for g in gaps),
                   missing_either=len(gaps))
            if rows:
                earliest=min(rows,key=lambda r:(r['wave'],r['slot']))
                m.update(first_wave=earliest['wave'],first_slot=earliest['slot'],
                         first_control_step=earliest['control_step'],first_plan_number=earliest['plan_number'],
                         resolution=earliest['resolution'])
            metrics[f]=m
            out['replay_diff'].append(dict(**common,field=f,**m,**wl))
        if aligned:
            require(metrics['success']['mismatch']==wl['W_plus_L'],'success flips')
        report[scope]=dict(n=len(K),aligned=aligned,metrics=metrics,**wl)
    return report


def category(slow,fast):
    return STATES[2 if slow and fast else 0 if slow else 1 if fast else 3]


def change(a,b):
    if a is None or b is None:
        return None
    if a in STATES[:2]:
        return ('retain' if a==b else 'reverse') if b in STATES[:2] else 'to_'+b
    return 'new_disagreement' if b in STATES[:2] else 'to_'+b


def ratio(a,b):
    return a/b if b else None


def transition(a,b,K):
    c=collections.Counter((a[k],b[k]) for k in K)
    matrix={s:{t:c[s,t] for t in STATES} for s in STATES}
    S,F,Y,N=STATES
    C=c[S,S]+c[F,F]
    R=c[S,F]+c[F,S]
    D=sum(a[k] in (S,F) for k in K)
    D43=sum(b[k] in (S,F) for k in K)
    new=c[Y,S]+c[Y,F]+c[N,S]+c[N,F]
    require(sum(c.values())==len(K) and C+R+new==D43,'transition arithmetic')
    ret=dict(n=len(K),C=C,R=R,D=D,C_over_D=ratio(C,D),R_over_D=ratio(R,D),
             C_plus_R=C+R,C_plus_R_over_D=ratio(C+R,D),C_over_C_plus_R=ratio(C,C+R),
             new_disagreements_43=new,disagreements_43=D43)
    for side,other in [(S,F),(F,S)]:
        ret.update({side+'_D':sum(matrix[side].values()),side+'_retain':c[side,side],
                    side+'_reverse':c[side,other],side+'_to_both_success':c[side,Y],
                    side+'_to_both_failure':c[side,N]})
    require(ret[S+'_D']+ret[F+'_D']==D,'D denominator')
    return matrix,ret


def write_bytes(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(fp.name,path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def emit(name,rows):
    buf=io.StringIO()
    fields=SCHEMA[name]
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for r in rows:
        require(set(r)<=set(fields),('extra output',name,set(r)-set(fields)))
        writer.writerow({k:'NA' if r.get(k) is None else r[k] for k in fields})
    data=buf.getvalue().encode()
    write_bytes(ROOT/'results'/(name+'.csv'),data)
    return dict(rows=len(rows),sha256=hashlib.sha256(data).hexdigest())
def calculate(loaded):
    out={name:[] for name in SCHEMA}
    diag=dict(coverage={cid:item[0] for cid,item in loaded.items()},replay={},paired={},transition={},
              original28={},alignment={},errors=[],pending=[],
              definitions={
                'comparison':'X-Y. W = success(X) only. L = success(Y) only. Rates are fractions, delta_pp is percentage points.',
                'scope':'Official zero-based IDs. original28 selected once from A0 and A1 shared failures.',
                'transition':'42 rows to 43 columns. C retains direction. R reverses. D = slow-only plus fast-only at 42.',
                'missing':'NA in CSV and null in JSON. No numerator when compared=0. No partial-group scores.',
                'timing':'Earliest sorted by wave then slot, not wall time. Plan numbers and control steps start at 1. Plan boundaries denote request position, not proof of a changed first command.',
                'first_plan_hash':'Full first predicted block. It does not replace a missing first_action_hash.',
                'p':'Two-sided exact McNemar, twice the smaller binomial tail capped at one. Only all and long.',
              })
    data={cid:rows for cid,(_,rows) in loaded.items() if rows is not None}
    for cid,meta in diag['coverage'].items():
        if meta['status']=='invalid':
            diag['errors'].append(cid+': '+meta['error'])
        elif meta['status']!='complete':
            diag['pending'].append(cid)
    cache={}
    def aligned(x,y):
        if x==y:
            return x in data
        if x not in data or y not in data:
            return False
        pair=x+'-'+y
        if pair in cache:
            return cache[pair]
        counts=collections.Counter()
        for k in KEYS:
            X,Y=data[x][k],data[y][k]
            for f in ('task_name','protocol_hash','stabilized_state_hash','first_frame_hash'):
                if X.get(f) is None or Y.get(f) is None or X[f]!=Y[f]:
                    out['pairing_errors'].append(dict(pair=pair,field=f,**metadata(X),X=X.get(f),Y=Y.get(f)))
                    counts[f]+=1
        if x in SEED and y in SEED:
            hx,hy=loaded[x][0].get('noise_hash'),loaded[y][0].get('noise_hash')
            if hx and hy and (hx==hy)!=(SEED[x]==SEED[y]):
                counts['noise_seed_relation']=1
        cache[pair]=not counts
        diag['alignment'][pair]=dict(n=len(KEYS),passed=not counts,differences=dict(counts))
        if counts:
            diag['errors'].append(pair+': '+str(dict(counts)))
        return not counts
    old=None
    if aligned('A0','A1'):
        old={k for k in KEYS if not data['A0'][k]['success'] and not data['A1'][k]['success']}
        if len(old)!=28:
            diag['errors'].append('wrong historical stratum size '+str(len(old)))
            old=None
    groups=scopes(old)
    if old is not None:
        for s in ('long','long/4','long/6','long/8','long_4_6_8','long_other'):
            subset=tuple(k for k in groups[s] if k in old)
            if subset:
                groups['original28_'+s]=subset
    for pair in REPLAY+PAIRS:
        x,y=pair.split('-')
        if x not in data or y not in data:
            continue
        X,Y=data[x],data[y]
        ok=aligned(x,y)
        selected={s:K for s,K in groups.items()
                  if not s.startswith('original28') or (aligned(x,'A0') and aligned(y,'A1'))}
        if pair in REPLAY:
            diag['replay'][pair]=replay(pair,X,Y,selected,ok,out)
        elif ok:
            table={}
            for s,K in selected.items():
                r=pairs(X,Y,K)
                if s in ('all','long'):
                    r['p']=exact(r['W'],r['L'])
                entry=dict(pair=pair,scope=s,n=len(K),task_name=X[K[0]]['task_name'] if '/' in s else None,**r)
                out['paired'].append(entry)
                table[s]=entry
            diag['paired'][pair]=table
    def states(x,y):
        if not aligned(x,y):
            return {}
        return {k:category(data[x][k]['success'],data[y][k]['success']) for k in KEYS}
    a=states('D0','D1')
    b=states('D2','D3')
    # These margins only require the three complete groups D0, D1, D2.
    # They contain no D3 information and cannot identify a direction at 43.
    if a and aligned('D2','D0') and aligned('D2','D1'):
        for scope in ('all','long','long/4','long/6','long/8','long_4_6_8','long_other'):
            for state in STATES:
                ks=[k for k in groups[scope] if a[k]==state]
                ok=sum(data['D2'][k]['success'] for k in ks)
                out['slow43_by_state42'].append(dict(scope=scope,state42=state,n=len(ks),D2_success=ok,D2_failure=len(ks)-ok))
    all_four=bool(a and b and aligned('D2','D0') and aligned('D3','D1'))
    hist={x:aligned(x,'A0') for x in SEED} if old is not None else {}
    if all_four:
        for s,K in groups.items():
            if s.startswith('original28') and not all(hist.values()):
                continue
            matrix,ret=transition(a,b,K)
            task=data['D0'][K[0]]['task_name'] if '/' in s else None
            for fr in STATES:
                for to in STATES:
                    out['transition'].append(dict(scope=s,n=len(K),task_name=task,from42=fr,to43=to,count=matrix[fr][to]))
            out['retention'].append(dict(scope=s,task_name=task,**ret))
            diag['transition'][s]=dict(matrix=matrix,**ret)
        require(diag['transition']['all']['D']==diag['paired']['D0-D1']['all']['W_plus_L'],'D cross-check')
        require(diag['transition']['all']['disagreements_43']==diag['paired']['D2-D3']['all']['W_plus_L'],'D43 cross-check')
    def detail(k,which):
        valid={x:data[x][k]['success'] for x in SEED if x in data and (which!='history' or hist[x])}
        u=a.get(k) if 'D0' in valid and 'D1' in valid else None
        v=b.get(k) if 'D2' in valid and 'D3' in valid else None
        meta=metadata(data['A0' if which=='history' else 'D0'][k])
        return dict(**meta,state42=u,state43=v,change=change(u,v) if all_four else None,**valid)
    if old is not None:
        rows=out['original28']
        rows.extend(detail(k,'history') for k in KEYS if k in old)
        summary=dict(n=len(rows),by_task=dict(collections.Counter(r['suite']+'/'+str(r['task_id']) for r in rows)))
        for f in ['state42','state43']:
            summary[f]={s:sum(r[f]==s for r in rows) for s in STATES} if all(r[f] for r in rows) else None
        summary.update({cid:sum(r[cid] for r in rows) if hist[cid] else None for cid in SEED})
        diag['original28']=summary
    if all_four:
        out['transition_episodes'].extend(dict(original28=(k in old if hist and all(hist.values()) else None),
                                                **detail(k,'current')) for k in KEYS)
    return diag,out


def self_test():
    require(exact(0,0)==1 and exact(1,0)==1 and exact(4,0)==.125 and exact(1,4)==.375, 'binomial')
    X={i:{'success':v} for i,v in enumerate([True,True,False,True,False])}
    Y={i:{'success':v} for i,v in enumerate([False,True,True,False,False])}
    require(pairs(X,Y,range(5))['W']==2 and pairs(Y,X,range(5))['W']==1,'direction')
    state_pairs=list(itertools.product(STATES,repeat=2))+[('fast_only','slow_only'),('both_failure','fast_only')]
    a,b=zip(*state_pairs)
    m,r=transition(a,b,range(len(a)))
    require((r['D'],r['C'],r['R'],r['new_disagreements_43'])==(9,2,3,5),'transition counts')
    require(r['C_over_C_plus_R']==.4 and r['R_over_D']==1/3,'ratio')
    m,r=transition(['both_failure'],['slow_only'],[0])
    require(r['C_over_D'] is None and r['C_over_C_plus_R'] is None and r['new_disagreements_43']==1,'zero denominator')
    require(locate('planning_hashes',['a','b'],['a','c'])['control_step']==11,'plan boundary')
    require(locate('command_hashes',['a'],['a','c'])['control_step']==2,'command boundary')
    require(raw_value({'planning_hashes':['h']},'first_action_hash') is None, 'missing action')
    fixture={}
    for cid in ('A0','A1',*SEED):
        is_slow=cid in ('A0','D0','D3')
        rows={}
        for i,k in enumerate(KEYS):
            rows[k]=dict(id=cid,suite=k[0],task_id=k[1],init_state=k[2],task_name=str(k[:2]),
                         wave=i//4,slot=i%4,success=i>=28 and (i%5!=int(is_slow)),
                         protocol_hash='p',stabilized_state_hash='s',first_frame_hash='f',
                         first_action_hash='a' if cid in SEED else None)
        fixture[cid]=({'status':'complete'},rows)
    d,out=calculate(fixture)
    require(not d['errors'] and len(out['original28'])==28 and d['transition']['all']['C']==0,'integrated')
    require(d['replay']['D0-A0']['all']['metrics']['first_action_hash']['mismatch'] is None,'missing action NA')
    require(len(out['transition_episodes'])==2000 and d['transition']['long']['n']==500,'denominators')
    short,partial=calculate(dict(fixture,D3=({'status':'partial'},None)))
    require(not short['transition'] and partial['slow43_by_state42']==out['slow43_by_state42'] and
            sum(v['n'] for v in partial['slow43_by_state42'] if v['scope']=='all')==2000,'three complete groups')
    for name,rows in out.items():
        require(all(set(r)<=set(SCHEMA[name]) for r in rows),name)
    fixture['D0'][1][KEYS[10]]['first_frame_hash']='mismatch'
    d,out=calculate(fixture)
    require('D0-D1' not in d['paired'] and not out['transition'] and d['errors'],'strict alignment')
    require(d['replay']['D0-A0']['all']['metrics']['first_frame_hash']['mismatch']==1,'first frame evidence')
    fixture['D0']=({'status':'partial'},None)
    d,out=calculate(fixture)
    require(not d['errors'] and not out['transition'] and 'D0-A0' not in d['replay'],'partial')
    print('PASS stats_c',flush=True)


def main():
    require(Path.cwd()==ROOT,'run at R08-C root')
    if sys.argv[1:]==['--self-test']:
        self_test()
        return
    require(len(sys.argv)==1,'stats_c.py [--self-test]')
    loaded={cid:read_group(cid) for cid in ('A0','A1',*SEED)}
    d,tables=calculate(loaded)
    d['tables']={name:emit(name,rows) for name,rows in tables.items()}
    d['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_bytes(ROOT/'checks/diagnosis.json',(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    print(json.dumps({'coverage':{k:v['status'] for k,v in d['coverage'].items()},'errors':d['errors'],
                      'replay':list(d['replay']),'paired':list(d['paired']),'transition':bool(d['transition'])}))
    if d['errors']:
        raise SystemExit(2)


if __name__=='__main__':
    main()

