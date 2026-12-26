"""Blind, key-based quartet reconstruction from the certified per-episode index."""
from pathlib import Path
from collections import Counter
import csv,json,os,hashlib,itertools,io,sys
R=Path.cwd()
assert R==Path('/home/jmguo/code/LooSkip/Agent/R18A') and os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
BASE=R.parent/'R17'
OUT=R/'results'
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
METHODS={'P':'P42','B':'BS2-42','S':'R16','R':'R17'}
KEY=['suite','task_id','init_state','stabilized_state_hash']
EXPECTED='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def J(p):return json.loads(Path(p).read_bytes())
def C(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def canon(d):return hashlib.sha256(json.dumps(d,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dump(p,obj,verify=False):
    p=Path(p)
    if isinstance(obj,list):
        b=io.StringIO(newline='')
        w=csv.DictWriter(b,fieldnames=list(obj[0]),lineterminator='\n');w.writeheader();w.writerows(obj);data=b.getvalue().encode()
    else:data=(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
    if verify or p.exists():
        assert p.read_bytes()==data,('signature differs',p)
        return
    t=p.with_suffix(f'.{os.getpid()}.tmp')
    with t.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    assert data==t.read_bytes();os.replace(t,p)
def done(base):
    return {p:k for k,p in (x.split(maxsplit=1) for x in (base/'DONE').read_text().splitlines())}
def basekey(z):return z['suite'],int(z['task_id']),int(z['episode']),z['initial_state_sha256']
def prelim():
    files=done(BASE)
    for p in ['weights/router.pt','plans/deployment.json','plans/run.json','checks/acceptance.json','checks/history.json','checks/waves_audit.json','results/pairs_by_episode.csv','results/episodes.csv','results/requests.csv','results/per_task_time.csv']:
        assert files[p]==sha(BASE/p),p
    run=J(BASE/'plans/run.json');acc=J(BASE/'checks/acceptance.json');deploy=J(BASE/'plans/deployment.json')
    assert run['signature']==canon(run['spec'])==acc['signature']
    assert run['spec']['model']==deploy['signature']==acc['deployment']
    assert run['spec']['deployment']==files['plans/deployment.json']
    assert files['weights/router.pt']==EXPECTED==deploy['router_sha256']==acc['router']==run['spec']['inference']['router_sha256']
    assert acc['status']=='PASS' and not run['spec']['inference']['smoke']
    hist=J(BASE/'checks/history.json')
    refs={}
    for m,name in list(METHODS.items())[:3]:
        p=BASE/'review'/f'{name}.json'
        assert hist[name]['rows_sha256']==sha(p)
        rr=J(p);refs[m]={basekey(z):z for z in rr}
        assert len(rr)==len(refs[m])==2000
    ep=C(BASE/'results/episodes.csv');refs['R']={basekey(z):z for z in ep}
    ids=set(refs['R']);assert len(ids)==len(ep)==2000 and all(set(v)==ids for v in refs.values())
    assert {k[:3] for k in ids}==set(itertools.product(SUITES,range(10),range(50)))
    pairs={(basekey(z),z['baseline']):z for z in C(BASE/'results/pairs_by_episode.csv')}
    out=[]
    for key in sorted(ids):
        cur=refs['R'][key];bit=dict(R=int(cur['success']=='True'))
        for m in ('P','B','S'):
            item=refs[m][key];ref=pairs[key,METHODS[m]]
            for col in ('noise_sha256','env_seed','slot','wave','first_frame_sha256'):
                assert str(item[col])==cur[col]==ref[col],(key,m,col)
            assert ref['success']==cur['success'] and ref['ref_success']==str(item['success'])
            bit[m]=int(item['success'])
        out.append(dict(zip(KEY,key),**{m:bit[m] for m in METHODS}))
    return out
def scopes(rows):
    yield 'all',rows
    yield 'first3',[z for z in rows if z['suite']!='libero_10']
    yield 'Long',[z for z in rows if z['suite']=='libero_10']
    for s in SUITES:
        a=[z for z in rows if z['suite']==s]; yield s,a
        for t in range(10):yield f'{s}/{t}',[z for z in a if z['task_id']==t]
def decompose(rows,verify):
    cells=[];groups=[];net=[];change=[];wl=[];overview={}
    for scope,v in scopes(rows):
        c=Counter(tuple(z[k] for k in 'PBSR') for z in v)
        for b in itertools.product([0,1],repeat=4):
            cells.append(dict(scope=scope,**dict(zip('PBSR',b)),pattern=''.join(map(str,b)),count=c[b]))
        g={}
        for p,b in [(1,1),(1,0),(0,1),(0,0)]:
            a=[z for z in v if z['P']==p and z['B']==b];n=len(a)
            d=dict(scope=scope,P=p,B=b,n=n)
            for k in 'SR':
                ok=sum(z[k] for z in a)
                d.update({k+'_wins':ok,k+'_losses':n-ok,k+'_rate':ok/n if n else 'NA'})
            d.update(R_rescue_S=sum(z['R']>z['S'] for z in a),R_loss_S=sum(z['S']>z['R'] for z in a))
            groups.append(d);g[p,b]=d
        if scope in ('all','first3','Long'):
            assert [a['n'] for a in g.values()]=={'all':[1901,37,40,22],'first3':[1439,23,28,10],'Long':[462,14,12,12]}[scope]
        def diff(k,j):return sum(z[k]!=z[j] for z in v)
        for m in 'SR':
            for k in ('PB' if m=='S' else 'PBS'):
                w=sum(z[m]>z[k] for z in v);lost=diff(m,k)-w
                wl.append(dict(scope=scope,model=METHODS[m],ref=METHODS[k],W=w,L=lost,net=w-lost))
                if scope=='all' and m=='R':assert (w,lost)==dict(P=(23,17),B=(42,39),S=(23,20))[k]
            a=g[0,0][m+'_wins'];d=g[1,1][m+'_losses'];x=g[1,0][m+'_wins'];y=g[0,1][m+'_wins']
            discord=x+y;eq=a-d
            bpart=discord-g[0,1]['n'];ppart=discord-g[1,0]['n']
            assert 2*(a+d)==diff(m,'P')+diff(m,'B')-diff('P','B')
            assert eq+bpart==sum(z[m]-z['B'] for z in v)
            assert eq+ppart==sum(z[m]-z['P'] for z in v)
            net.append(dict(scope=scope,model=METHODS[m],n=len(v),success=sum(z[m] for z in v),A=a,D=d,A_minus_D=eq,A_plus_D=a+d,X=x,Y=y,X_plus_Y=discord,P_only=g[1,0]['n'],B_only=g[0,1]['n'],discord_net_vs_B=bpart,discord_net_vs_P=ppart,net_vs_B=eq+bpart,net_vs_P=eq+ppart,d_MP=diff(m,'P'),d_MB=diff(m,'B'),d_PB=diff('P','B')))
        pr,cur=net[-2:]
        delta={k:cur[k]-pr[k] for k in ('A','D','A_minus_D','X','Y','X_plus_Y','success')}
        assert delta['A_minus_D']+delta['X_plus_Y']==delta['success']
        change.append(dict(scope=scope,**delta))
        if scope in ('all','first3','Long'):
            overview[scope]=dict(S=pr,R=cur,delta=delta)
            assert cur['A_plus_D']==dict(all=22,first3=20,Long=2)[scope]
            if scope=='all':assert pr['A_plus_D']==5 and delta['success']==3
            if scope=='first3':assert 5<=cur['A']<=10 and 10<=cur['D']<=15 and [pr['A'],pr['D']]==[1,0]
            print(scope,[(x['model'],x['A'],x['D'],x['A_minus_D'],x['X'],x['Y'],x['X_plus_Y'],x['discord_net_vs_B'],x['discord_net_vs_P']) for x in [pr,cur]],delta,flush=True)
    subset=[z for z in rows if z['P']==z['B']==z['S']!=z['R']]
    overview['unanimous_flips']={k:sum(z['R']==i for z in subset) for i,k in enumerate(['new_failure','rescue'])}
    for name,arr in [('quartets',cells),('groups',groups),('net',net),('net_change',change),('wl',wl),('unanimous_flips',subset)]:
        dump(OUT/(name+'.csv'),arr,verify)
    dump(OUT/'section2.json',overview,verify)
if __name__=='__main__':
    decompose(prelim(),'--verify' in sys.argv)
