"""Independent count from the flat signed request/episode tables; no analysis entry imports."""
import csv,json,hashlib,math,os,sys,itertools
from collections import Counter,defaultdict
from statistics import fmean
from pathlib import Path
from section2 import C,J,sha,canon,dump,BASE,EXPECTED,KEY,SUITES,OUT,done

def idx(z):return tuple(z[a] for a in KEY)
def byid(z):return z['suite'],int(z['task_id']),int(z.get('init_state',z.get('episode')))
def double(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-12),(x,y)
def records(fn):return C(OUT/f'{fn}.csv')
def unpack(s):
    result=[]
    for run in s.split():
        ids,cat=run.split('=');i,*rest=map(int,ids.split('-'))
        assert len(result)==i
        result.extend([cat]*(rest[0]+1-i if rest else 1))
    return result
def quartet(eps):
    signed=done(BASE)
    for fn in ['results/episodes.csv','results/requests.csv','results/pairs_by_episode.csv','weights/router.pt','plans/run.json','checks/history.json']:
        assert sha(BASE/fn)==signed[fn]
    assert signed['weights/router.pt']==EXPECTED
    keys={(z['suite'],int(z['task_id']),int(z['init_state'])):k for k,z in eps.items()}
    assert len(keys)==len(eps)==2000 and set(keys)==set(itertools.product(SUITES,range(10),range(50)))
    pairs=set()
    for ref in C(BASE/'results/pairs_by_episode.csv'):
        name=ref['baseline']
        if name not in ('P42','BS2-42','R16'):continue
        m={'P42':'P','BS2-42':'B','R16':'S'}[name]
        k=keys[byid(ref)];z=eps[k]
        assert (k,m) not in pairs
        pairs.add((k,m))
        assert ref['initial_state_sha256']==k[3]
        assert all(z[c]==ref[c] for c in ('slot','wave','first_frame_sha256','noise_sha256','env_seed'))
        assert ref['success']==str(bool(int(z['R']))) and ref['ref_success']==str(bool(int(z[m])))
    assert len(pairs)==6000
    cells=Counter();sums=Counter();wl=Counter();scopes=set()
    for z in eps.values():
        s=z['suite'];v=''.join(z[m] for m in 'PBSR');assert set(v)<=set('01')
        for scope in ['all','Long' if s=='libero_10' else 'first3',s,s+'/'+z['task_id']]:
            scopes.add(scope);cells[scope,v]+=1
            for m in 'PBSR':sums[scope,m]+=int(z[m])
            for m in 'SR':
                for a in ('PB' if m=='S' else 'PBS'):wl[scope,m,a,int(z[m])-int(z[a])]+=1
    q=records('quartets');net=records('net');g=records('groups');w=records('wl')
    assert len(scopes)==47 and len(q)==47*16 and len(net)==94 and len(g)==188 and len(w)==235
    assert {(z['scope'],z['pattern']) for z in q}==set(itertools.product(scopes,[f'{i:04b}' for i in range(16)]))
    for z in q:assert int(z['count'])==cells[z['scope'],z['pattern']]
    for z in g:
        s=z['scope'];p=z['P']+z['B'];t=[cells[s,p+f'{i:02b}'] for i in range(4)]
        assert [int(z[a]) for a in ['n','S_wins','S_losses','R_wins','R_losses','R_rescue_S','R_loss_S']]==[sum(t),sum(t[2:]),sum(t[:2]),t[1]+t[3],t[0]+t[2],t[1],t[2]]
    names={'R17':'R','R16':'S','BS2-42':'B','P42':'P'}
    for z in w:
        a,b=(wl[z['scope'],names[z['model']],names[z['ref']],v] for v in (1,-1))
        assert [int(z[col]) for col in ['W','L','net']]==[a,b,a-b]
    for z in net:
        s=z['scope'];m=names[z['model']]
        a,d,x,y=[int(z[col]) for col in ['A','D','X','Y']]
        def count(pb,bit):return sum(cells[s,v] for v in (f'{i:04b}' for i in range(16)) if v[:2]==pb and v['PBSR'.index(m)]==bit)
        assert [a,d,x,y]==[count('00','1'),count('11','0'),count('10','1'),count('01','1')]
        assert a+d==(int(z['d_MP'])+int(z['d_MB'])-int(z['d_PB']))/2
        for ref in 'PB':assert (a-d)+(x+y-int(z[ref+'_only']))==sums[s,m]-sums[s,ref]==int(z['net_vs_'+ref])
    assert {idx(z) for z in records('unanimous_flips')}=={k for k,z in eps.items() if z['P']==z['B']==z['S']!=z['R']}
    return dict(episodes=len(keys),pair_records=len(pairs),scopes=len(scopes),cells={v:cells['all',v] for v in (f'{i:04b}' for i in range(16))},
                success_long={m:[sums['all',m],sums['Long',m]] for m in 'PBSR'},R_WL={m:[wl['all','R',m,v] for v in (1,-1)] for m in 'PBS'})
def measures(masks):
    n=len(masks);g=[int(u!='P42') for u in masks];k=sum(g)
    dif=[v-u for u,v in zip(g,g[1:])]
    jumps=sum(x*y<0 for x,y in zip(dif,dif[1:]))
    block=sum(a!=b and 'P42' not in (a,b) for a,b in zip(masks,masks[1:]))
    ret=sum(a==c!=b and 'P42' not in (a,b) for a,b,c in zip(masks,masks[1:],masks[2:]))
    changes=sum(u!=v for u,v in zip(masks,masks[1:]))
    assert changes==sum(map(abs,dif))+block
    return dict(requests=n,adjacent=n-1,triples=max(0,n-2),splits=k,opens=dif.count(1),closes=dif.count(-1),gate_changes=sum(map(abs,dif)),mask_changes=changes,block_changes=block,block_returns=ret,jumps=jumps)
def route(eps):
    paths=['P42']+[''.join(p) for p in itertools.combinations('123456',3)]
    original=defaultdict(dict)
    for z in C(BASE/'results/requests.csv'):
        k=byid(z);j=int(z['replan'])
        assert j not in original[k] and 1<=int(z['proposal_id'])<=20
        first,second=[list(map(int,z[f].split())) for f in ['step1','step2']]
        p=''.join(str(i-2) for i in first if 3<=i<=8) or 'P42'
        assert p==z['U']==(paths[int(z['proposal_id'])] if float(z['gate'])>0 else 'P42')
        assert len(first)+len(second)==42 and len(second) in [27,30]
        assert sorted(first+second)==sorted(list(range(30))+list(range(3))+list(range(21,30)))
        original[k][j]=p
    pre={idx(z):z for z in records('prefix_episodes')};time={idx(z):z for z in records('timelines')}
    assert set(pre)==set(eps) and set(time)=={k for k,z in eps.items() if z['group'] in ['A','D']} and len(time)==22
    events=defaultdict(dict)
    for z in records('events_requests'):
        j=int(z['replan']);k=idx(z)
        assert k in eps and j not in events[k] and (z['wave'],z['slot'])==(eps[k]['wave'],eps[k]['slot'])
        events[k][j]=z
    assert len(original)==len(events)==len(eps)
    total=Counter();steps=0;matched=defaultdict(list)
    for k,z in eps.items():
        seq=z['masks'].split();n=len(seq);obs=original[byid(z)]
        assert len(events[k])==len(obs)==int(z['requests'])==n and [obs[i] for i in range(n)]==seq
        whole=measures(seq);total.update(whole)
        for p,t in whole.items():assert t==int(pre[k][p])
        if n>=8:
            m=measures(seq[:8])
            for p,t in m.items():assert t==int(pre[k]['p8_'+p])
            a=m['jumps']/6;b=m['splits']*(8-m['splits'])/56
            m.update(jump_rate=a,excess=a-b,expected=b,gate_rate=m['gate_changes']/7,block_rate=m['block_changes']/7,block_return_rate=m['block_returns']/6,mask_rate=m['mask_changes']/7,split_rate=m['splits']/8,distinct=len(set(seq[:8])))
            matched[k[:2],z['group']].append(m)
        splits=[int(u!='P42') for u in seq]
        cnt=0
        for j,u in enumerate(seq):
            x=events[k][j];assert x['group']==z['group'] and x['mask']==u and int(x['split'])==splits[j]
            assert int(x['start_step'])==cnt==8*j
            cnt+=int(x['executed_steps']);assert cnt==int(x['stop_exclusive'])
            assert x['bounce']==('NA' if j<2 else str(int(splits[j-2]==splits[j]!=splits[j-1])))
        assert cnt==int(z['steps']);steps+=cnt
        if k in time:
            assert unpack(time[k]['masks_rle'])==seq and unpack(time[k]['events_rle'])==[events[k][i]['event'] for i in range(n)]
    assert [total[t] for t in ('requests','splits','mask_changes','adjacent','jumps','triples')]==[40451,8489,5762,38451,824,36451]
    for z in records('prefix_metrics'):
        name=z['metric']
        if name not in ('jump_rate','excess','expected','gate_rate','block_rate','block_return_rate','mask_rate','split_rate','distinct'):continue
        vals=[];controls=0
        for task in {k[:2] for k in eps}:
            f,s=matched[task,'D'],matched[task,'11_success']
            if not f or not s:continue
            controls+=len(s)
            vals.extend(x[name]-fmean(y[name] for y in s) for x in f)
        assert len(vals)==int(z['n_failure']) and controls==int(z['n_control'])
        double(fmean(vals)*(1 if name=='distinct' else 100),z['difference'])
    event_cells=defaultdict(Counter);ej=defaultdict(set)
    for k,items in events.items():
        for j,x in items.items():
            flag=x['event'] in ['close','open','multi']
            for group in [x['group'],'ALL']:
                for name in [x['event'],'change' if flag else 'nochange','all']:
                    c=event_cells[group,name];ej[group,name].add(k)
                    c['plans']+=1;c['splits']+=int(x['split']);c['bounces']+=x['bounce']=='1';c['bounce_opps']+=j>=2
                name='near' if any(items[v]['event'] in ['close','open','multi'] for v in [j-1,j,j+1] if v in items) else 'outside'
                c=event_cells[group,name];ej[group,name].add(k)
                c['plans']+=1;c['splits']+=int(x['split']);c['bounces']+=x['bounce']=='1';c['bounce_opps']+=j>=2
    for z in records('events_stats'):
        if z['window']=='on':name=z['event']
        elif z['event']=='change' and z['window'] in ['near','outside']:name=z['window']
        else:continue
        k=z['group'],name;c=event_cells[k]
        assert int(z['episodes'])==len(ej[k])
        for col in ('plans','splits','bounces','bounce_opps'):assert c[col]==int(z[col])
        for col,a,b in [('split_rate','splits','plans'),('bounce_rate','bounces','bounce_opps')]:
            if not c[b]:assert z[col]=='NA'
            else:double(c[a]/c[b],z[col])
    assert steps==J('checks/fields.json')['denominator']['control_steps']
    return dict(total,control_steps=steps,timelines=len(time),event_series=len(events),prefix_D=len(records('prefix_matched')),prefix_tasks=sum(int(z['matched']) for z in records('prefix_tasks')))
def development():
    tri=records('dev_triples');keys=set();cells=Counter();cnt=Counter();root=Counter()
    lab={r['branch_key']:r for r in C(BASE/'results/labels.csv') if r['split']=='dev'}
    assert len(lab)==len(tri)==1920
    for z in tri:
        k=z['root_key'],int(z['step']),z['state']
        assert k not in keys;keys.add(k);root[k[0]]+=1
        a=lab.pop(z['branch_key'])
        assert all(z[t]==a[t] for t in ['root_key','step','state','u','mask','R0','R123','key123','y','y123']) and z['RU']==a['R']
        t,u,b=map(int,[z['R0'],z['RU'],z['R123']]);cells[str(t)+str(u)+str(b)]+=1
        assert (z['mask']=='123')==(z['branch_key']==z['key123'])==bool(int(z['reuse123']))
        if z['mask']=='123':assert u==b
        cnt['reuse']+=z['mask']=='123';cnt['u_win']+=u>t;cnt['u_loss']+=u<t
        cnt['fixed_win']+=b>t;cnt['fixed_loss']+=b<t
        for m in ('16','17'):
            assert int(z['accept'+m])==(float(z['gate'+m])>0)
            if int(z['accept'+m]):
                cnt[m+'_win']+=u>t;cnt[m+'_loss']+=u<t
    assert not lab and len(root)==640 and set(root.values())=={3}
    assert [cnt[k] for k in ('reuse','u_win','u_loss','fixed_win','fixed_loss','17_win','17_loss')]==[322,10,15,11,16,2,5]
    assert records('dev_discordant')==[z for z in tri if z['R0']!=z['RU']]
    summ=J(OUT/'dev_summary.json')
    assert cells==Counter({k:z['n'] for k,z in summ['cells'].items()})
    return dict(cnt,anchors=len(keys),roots=len(root),cells=cells)
def main(verify):
    v=records('episodes');ep={idx(z):z for z in v}
    assert len(ep)==len(v)
    checks=dict(official=quartet(ep),requests=route(ep),dev=development())
    print('independent raw recount passed',checks['official'],checks['requests'],checks['dev'],flush=True)
    if '--counts' in sys.argv:return
    from signature18 import manifest
    lock=manifest()
    assert J('plans/analysis.json')==lock
    outputs=sorted(list(OUT.glob('*'))+[R for R in map(Path,['RETURN.md','plans/analysis.json','checks/fields.json','checks/dev_sources.json','checks/sources.json'])])
    hashes={os.path.relpath(p):sha(p) for p in outputs}
    audit=dict(status='PASS',analysis_signature=lock['signature'],independent_recount=checks,sha256=hashes,read_only_command='bash reproduce_commands.sh --verify')
    dump('checks/verify.json',audit,verify)
    dump('DONE',dict(verified=sha('checks/verify.json'),signature=lock['signature'],report=sha('RETURN.md')),verify)
    print('PASS',lock['signature'],str(Path('RETURN.md').resolve()))
if __name__=='__main__':main('--verify' in sys.argv)
