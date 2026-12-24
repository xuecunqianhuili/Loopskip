"""Read-only supplemental R08-C verification. No dependency on the reporting pipeline."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import io
import itertools
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT.parent / 'R08B_32x10'
CURRENT = ('D0','D1','D2','D3')
HIST = ('A0','A1')
SUITES = ('spatial','object','goal','long')
KEYS = tuple(itertools.product(SUITES, range(10), range(50)))
META = ('suite','task_id','init_state','task_name','wave','slot')
BIND = META + ('worker','uuid','egl','protocol_hash','stabilized_state_hash','first_frame_hash')
MATCH = ('stabilized_state_hash','first_frame_hash','planning_hashes','actions_hash','steps','terminal','success')
ABSENT = ('first_action_hash','command_hashes','noise_hash')
S,F,WIN,FAIL = LABELS = ('slow_only','fast_only','both_success','both_failure')
STATE = {(True,False): S, (False,True): F, (True,True): WIN, (False,False): FAIL}
SHORT = ('long','long/4','long/6','long/8','long_4_6_8','long_other')
COMPARISONS = ('D0-D1','D2-D3','D2-D0','D3-D1')
REPLAY = ('D0-A0','D1-A1')


def check(ok, *where):
    if not ok:
        raise ValueError(repr(where))


def same(actual, expected, *where):
    # JSON comparison also distinguishes 0 from False and 1 from True.
    def canonical(v):
        return json.dumps(v, sort_keys=True, allow_nan=False, separators=(',',':'))
    check(canonical(actual)==canonical(expected),'content',*where)


def unique(items):
    d=dict(items)
    check(len(d)==len(items),'duplicate JSON key')
    return d


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def load(cid):
    root=HISTORY if cid in HIST else ROOT
    path=root/'results'/cid/'episodes.jsonl'
    rows={}
    digest=hashlib.sha256()
    with path.open('rb') as fp:
        for b in fp:
            digest.update(b)
            r=json.loads(b,object_pairs_hook=unique)
            k=(r['suite'],r['task_id'],r['init_state'])
            check(r['id']==cid and type(k[1]) is int and type(k[2]) is int and k not in rows,cid,k,'identity')
            check(type(r['success']) is bool and r['task_name'],cid,k,'outcome')
            check(all(is_sha(r[f]) for f in ('protocol_hash','stabilized_state_hash','first_frame_hash','actions_hash')),cid,k,'hash')
            n=r['steps']
            cap=700 if k[0]=='long' else 400
            check(type(n) is int and 0<n<=cap and (r['success'] or n==cap),cid,k,'steps')
            check(r['terminal']==('success' if r['success'] else 'timeout'),cid,k,'terminal')
            check(len(r['planning_hashes'])==r['requests']==(n+9)//10 and r['batches']==[4]*r['requests']
                  and all(map(is_sha,r['planning_hashes'])),cid,k,'planning')
            if cid in CURRENT:
                check(r['noise_seed']==(42 if cid in ('D0','D1') else 43) and is_sha(r['noise_hash']),cid,k,'noise')
                check(len(r['command_hashes'])==n and r['command_hashes'][0]==r['first_action_hash']
                      and is_sha(r['first_action_hash']),cid,k,'first command')
            else:
                check(all(r.get(f) is None for f in ABSENT),cid,k,'historical coverage changed')
            # Keep replay hashes but drop per-step arrays after the length/first command check.
            rows[k]={field:r[field] for field in BIND+MATCH}
            if cid in CURRENT:
                rows[k].update(noise_hash=r['noise_hash'],noise_seed=r['noise_seed'])
    check(set(rows)==set(KEYS),cid,'coverage',len(rows))
    signatures={r['protocol_hash'] for r in rows.values()}
    check(len(signatures)==1,cid,'protocol')
    meta=dict(n=2000,status='complete',sha256=digest.hexdigest(),protocol_hash=signatures.pop(),
              success=sum(r['success'] for r in rows.values()))
    if cid in CURRENT:
        noise={(r['noise_seed'],r['noise_hash']) for r in rows.values()}
        check(len(noise)==1,cid,'nonconstant noise')
        seed,h=noise.pop()
        meta.update(noise_seed=seed,noise_hash=h,noise_n=2000)
    return rows,meta


def scope_keys(old):
    groups={'all':KEYS}
    for suite in SUITES:
        ix=[k for k in KEYS if k[0]==suite]
        groups[suite]=ix
        for t in range(10):
            groups[f'{suite}/{t}']=[k for k in ix if k[1]==t]
    groups['long_4_6_8']=[k for k in groups['long'] if k[1] in {4,6,8}]
    groups['long_other']=[k for k in groups['long'] if k[1] not in {4,6,8}]
    groups['original28']=sorted(old)
    for scope in SHORT:
        subset=old.intersection(groups[scope])
        if subset:
            groups['original28_'+scope]=sorted(subset)
    return groups


def signed(a,b,c,d):
    # +/- 1 denotes a slow/fast win. Zero denotes a tie.
    p=int(a)-int(b)
    q=int(c)-int(d)
    if not q:
        change='to_both_success' if c else 'to_both_failure'
    elif not p:
        change='new_disagreement'
    elif p*q>0:
        change='retain'
    else:
        change='reverse'
    return (p,q,STATE[a,b],STATE[c,d],change)


def ratio(n,d):
    return n/d if d else None


def summarize(keys,labels):
    obs=[labels[k] for k in keys]
    p,q,fr,to,changes=zip(*obs)
    matrix={x:{y:0 for y in LABELS} for x in LABELS}
    for left,right in zip(fr,to):
        matrix[left][right]+=1
    D=sum(map(abs,p))
    D43=sum(map(abs,q))
    C=changes.count('retain')
    R=changes.count('reverse')
    new=changes.count('new_disagreement')
    check(D43==C+R+new,'43 marginal')
    ret=dict(n=len(keys),C=C,R=R,D=D,C_over_D=ratio(C,D),R_over_D=ratio(R,D),
             C_plus_R=C+R,C_plus_R_over_D=ratio(C+R,D),C_over_C_plus_R=ratio(C,C+R),
             new_disagreements_43=new,disagreements_43=D43)
    for sign,name in [(1,S),(-1,F)]:
        ties=Counter(change for a,b,x,y,change in obs if a==sign)
        ret[name+'_D']=p.count(sign)
        for kind in ('retain','reverse','to_both_success','to_both_failure'):
            ret[name+'_'+kind]=ties[kind]
        check(sum(ties.values())==p.count(sign),'direction marginal',sign)
    return matrix,ret


def pair_counts(seq,keys,a,b):
    x={k for k in keys if seq[a][k]['success']}
    y={k for k in keys if seq[b][k]['success']}
    w,l=len(x-y),len(y-x)
    n=len(keys)
    return dict(X_success=len(x),Y_success=len(y),both_success=len(x&y),both_failure=n-len(x|y),
                W=w,L=l,W_plus_L=len(x^y),W_minus_L=len(x)-len(y),
                disagreement_rate=len(x^y)/n,delta_pp=100*(len(x)-len(y))/n)


def exact(w,l):
    # Sum both tails directly, including tied likelihoods once.
    n=w+l
    tail=min(w,l)
    return sum(math.comb(n,i) for i in range(n+1) if min(i,n-i)<=tail)/(1<<n)


def independent(seq):
    old={k for k in KEYS if not seq['A0'][k]['success'] and not seq['A1'][k]['success']}
    check(len(old)==28,'original28 count')
    groups=scope_keys(old)
    labels={}
    tables={name:[] for name in ('original28','transition_episodes','transition','retention',
                                 'paired','slow43_by_state42','replay_diff','pairing_errors','replay_evidence')}
    for i,k in enumerate(KEYS):
        ref=seq['A0'][k]
        check((ref['wave'],ref['slot'])==divmod(i,4),'wave/slot order',k)
        for name in CURRENT+HIST:
            check(all(seq[name][k][f]==ref[f] for f in BIND),'binding',name,k)
        for x,y in [('D0','A0'),('D1','A1')]:
            check(all(seq[x][k][f]==seq[y][k][f] for f in MATCH),'replay drift',x,y,k)
        indicators={name:seq[name][k]['success'] for name in CURRENT}
        labels[k]=signed(*(indicators[g] for g in CURRENT))
        _,_,left,right,change=labels[k]
        row={name:ref[name] for name in META}
        row.update(indicators,state42=left,state43=right,change=change)
        tables['transition_episodes'].append(dict(row,original28=k in old))
        if k in old:
            tables['original28'].append(row)
    hist=dict(n=28,by_task=dict(Counter(f'{s}/{t}' for s,t,i in old)))
    for idx,key in [(2,'state42'),(3,'state43')]:
        hist[key]={label:sum(labels[k][idx]==label for k in old) for label in LABELS}
    hist.update({name:sum(seq[name][k]['success'] for k in old) for name in CURRENT})
    tr={}
    paired={name:{} for name in COMPARISONS}
    replay={name:{} for name in REPLAY}
    for scope,keys in groups.items():
        n=len(keys)
        task_name=seq['A0'][keys[0]]['task_name'] if '/' in scope else None
        matrix,ret=summarize(keys,labels)
        tr[scope]=dict(ret,matrix=matrix)
        tables['retention'].append(dict(ret,scope=scope,task_name=task_name))
        for left,right in itertools.product(LABELS,repeat=2):
            tables['transition'].append(dict(scope=scope,n=n,task_name=task_name,
                                            from42=left,to43=right,count=matrix[left][right]))
        if scope in ('all',)+SHORT:
            for state in LABELS:
                subset=[k for k in keys if labels[k][2]==state]
                yes=sum(seq['D2'][k]['success'] for k in subset)
                tables['slow43_by_state42'].append(dict(scope=scope,state42=state,n=len(subset),
                                                      D2_success=yes,D2_failure=len(subset)-yes))
        for label in COMPARISONS+REPLAY:
            x,y=label.split('-')
            counts=pair_counts(seq,keys,x,y)
            common=dict(counts,n=n,scope=scope,task_name=task_name,pair=label)
            if label in COMPARISONS:
                if scope in ('all','long'):
                    common['p']=exact(counts['W'],counts['L'])
                paired[label][scope]=common
                tables['paired'].append(common)
            else:
                fields={}
                for field in MATCH+ABSENT+('first_plan_hash',):
                    miss=n if field in ABSENT else 0
                    metric=dict(compared=n-miss,mismatch=None if miss else 0,missing_X=0,
                                missing_Y=miss,missing_either=miss)
                    fields[field]=metric
                    tables['replay_diff'].append(dict(common,field=field,**metric))
                replay[label][scope]=dict(counts,n=n,aligned=True,metrics=fields)
        check(ret['D']==paired['D0-D1'][scope]['W_plus_L'] and
              ret['disagreements_43']==paired['D2-D3'][scope]['W_plus_L'],'pair marginal',scope)
    return dict(transition=tr,paired=paired,replay=replay,original28=hist),tables


def verify_csv(name,rows,meta):
    data=(ROOT/'results'/(name+'.csv')).read_bytes()
    check(meta['sha256']==sha(data) and meta['rows']==len(rows),'CSV identity',name)
    stream=csv.reader(io.StringIO(data.decode('utf-8'),newline=''),strict=True)
    header=next(stream)
    check(len(set(header))==len(header),'duplicate column',name)
    if rows:
        required=set().union(*(r.keys() for r in rows))
        if name=='replay_diff':
            required.update(('first_wave','first_slot','first_plan_number','first_control_step','resolution'))
        check(set(header)==required,'CSV schema',name,set(header)^required)
    observed=Counter(tuple(row) for row in stream)
    wanted=Counter(tuple(str(r[k]) if r.get(k) is not None else 'NA' for k in header) for r in rows)
    check(observed==wanted,'CSV cells',name,'missing',sum((wanted-observed).values()),
          'extra',sum((observed-wanted).values()))


def verify():
    """Require complete raw groups and compare every generated cell without creating files."""
    data=(ROOT/'checks/diagnosis.json').read_bytes()
    diag=json.loads(data,object_pairs_hook=unique)
    check(not diag['errors'] and not diag['pending'],'incomplete diagnostics',diag['errors'],diag['pending'])
    check(diag['script_sha256']==sha((ROOT/'src/stats_c.py').read_bytes()),'stale diagnostic producer')
    seq={}
    coverage={}
    for name in CURRENT+HIST:
        seq[name],coverage[name]=load(name)
    same(diag['coverage'],coverage,'coverage')
    noise=[coverage[c]['noise_hash'] for c in CURRENT]
    check(noise[0]==noise[1]!=noise[2]==noise[3],'seed mapping')
    check(all(q==dict(n=2000,passed=True,differences={}) for q in diag['alignment'].values()),'alignment')
    recomputed,tables=independent(seq)
    for section,blocks in recomputed.items():
        check(set(diag[section])==set(blocks),'section keys',section)
        for key,value in blocks.items():
            same(diag[section][key],value,section,key)
    check(set(tables)==set(diag['tables']),'table inventory')
    for name,rows in tables.items():
        verify_csv(name,rows,diag['tables'][name])
    tr=recomputed['transition']
    return dict(passed=True,script_sha256=sha(Path(__file__).read_bytes()),diagnosis_sha256=sha(data),
                raw_sha256={k:v['sha256'] for k,v in coverage.items()},
                checked_current=8000,checked_historical=4000,transition_scopes=len(tr),
                table_rows={k:len(v) for k,v in tables.items()},original28=recomputed['original28'],
                all=tr['all'],long=tr['long'],directional_splits_verified=True,
                method='Independent signed outcome differences, full 4x4 transitions, both directional splits, exact denominators, original 28 keys, JSON and CSV cell checks.')


if __name__=='__main__':
    print(json.dumps(verify(),ensure_ascii=False,allow_nan=False,indent=2))

