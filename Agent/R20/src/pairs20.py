"""Independent CPU validator and paired GR1 analysis.

python src/pairs20.py selftest    # synthetic samples, no test inputs
python src/pairs20.py publish     # seal and complete formal ledger required
python src/pairs20.py verify      # read-only recomputation, including both CSV streams
"""
import argparse, csv, hashlib, itertools, json, math, os, re, runpy, tempfile
from pathlib import Path
from contextlib import contextmanager
from collections import Counter, defaultdict
import numpy as np

R=Path(__file__).resolve().parents[1]
A=R.parent/'R19A/v2/gr1_fresh'
D='robocasa_gr1'
BASE=A/'results'/D
WEIGHT='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
STATS='4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
REF={'BS2-42':655,'P42':630,'F60':629,'U36':623}
METHODS=('R20',*REF)
BLOCKS=dict(R20=42,P42=42,F60=60,U36=36,**{'BS2-42':42})
RANGES=('All','Close','Novel')
UID=['P42']+[''.join(t) for t in itertools.combinations('123456',3)]
FIELDS='benchmark task condition trial env_seed noise_seed limit valid_ordinal slot B scene_seed instruction initial_id initial_obs'.split()
DIMS={'left_arm':7,'right_arm':7,'left_hand':6,'right_hand':6,'waist':3}
STATS19=A/'analysis19/stats19.py'
STATS_SHA='111033301430139196c6ed19a93cc1b5c44287404758e65568585d7920f5d737'
DRAW=20000
SEED=42
KEYS=[f'{i:03d}-{j:03d}' for i in range(24) for j in range(50)]
FORMAL=R/'collection/formal'
SHA_PATTERN=re.compile('[a-f0-9]{64}')
def check(b,msg):
    if not b: raise ValueError(str(msg))
def read(path): return json.loads(Path(path).read_bytes())
def canon(a): return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)
def hash_bytes(x): return hashlib.sha256(x).hexdigest()
def sig(x): return hash_bytes(canon(x).encode())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def sha_ok(v):return isinstance(v,str) and SHA_PATTERN.fullmatch(v) is not None
def signed(path):
    check(path.is_file() and not path.is_symlink(),path)
    record=read(path)
    check(sig(record['data'])==record['sha256'],f'invalid payload {path}')
    return record['data']
def fref(p):return dict(path=str(p),sha256=sha(p))
def group(task):
    if 'PosttrainPnPNovelFrom' in task:return 'Novel'
    check('PnP' in task and 'Close' in task,task)
    return 'Close'
def shorttask(task):
    return task.split('/')[-1].split('_GR1ArmsAndWaist')[0].removeprefix('PosttrainPnPNovelFrom')
def stats19():
    check(sha(STATS19)==STATS_SHA,'R19A stats19 source changed')
    return runpy.run_path(str(STATS19))

def preconditions():
    # Never inspect the archived outcome or scene ledgers before the deployment seal.
    seal=read(R/'checks/seal.json')
    check(seal['status']=='PASS' and seal['weight']==sha(R/'weights/router.pt'),'missing or invalid deployment seal')
    import torch
    from router20 import load_router
    torch.set_num_threads(1)
    router=load_router(R/'weights/router.pt')
    protocol=read(R/'plans/protocol.json')
    check(protocol['domain']==D and protocol['weight']['checkpoint_sha256']==WEIGHT and
          protocol['weight']['stats_sha256']==STATS,'wrong E protocol')
    check(sha(protocol['weight']['checkpoint'])==WEIGHT and sha(protocol['weight']['stats'])==STATS,'model signature')
    check(protocol['paths']==[[]]+[list(x) for x in itertools.combinations(range(1,7),3)],'candidate order')
    check(sorted(p.stem for p in FORMAL.glob('*.json'))==KEYS,'expected 1,200 unique formal episodes')
    noise=torch.randn((1,32,29),generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32)
    identity=dict(weight=seal['weight'],deployment=sha(R/'plans/deployment.json'),protocol=sha(R/'plans/protocol.json'))
    check(all(seal.get(k)==v for k,v in identity.items()),'seal and protocol mismatch')
    return router,hash_bytes(noise.numpy().tobytes()),identity

def reference():
    receipt=BASE/'closed_loop.acceptance.json'
    old=signed(receipt)
    check(old['campaign']=='gr1_fresh' and old['status']=='ACCEPTED' and old['scope']=='closed_loop_only' and
          old['new']==4800 and old['matched']==1200 and old['reused']==0 and old['domain']==D,'R19A closure')
    check(old['protocol']==fref(A/D/'protocol.json') and old['release']==fref(A/'control/RELEASE.json'),'R19A protocol stamp')
    for f in ('summary.json','summary.md','paired.jsonl'):
        check(old['files'][f]==fref(BASE/f),'R19A export '+f)
    proto=read(A/D/'protocol.json')
    check([proto[k] for k in ['B','H','E','N','Kv','d']]==[1,32,12,2,4,.5],'R19A ABI')
    x=proto['layout']
    check(sha(x['path'])==x['sha256'],'layout drift')
    layout=signed(Path(x['path']))
    check(len(layout)==1200,'R19A layout')
    rows={}
    for c,w in REF.items():
        folder=BASE/c; p=folder/'acceptance.json'; src=folder/'episodes.jsonl'
        check(old['cases'][c]==fref(p),p)
        a=read(p)
        stamp=a.pop('signature_sha256')
        check(stamp==sig(a) and a['status']=='ACCEPTED' and a['method']=='E-'+c and a['domain']==D and
              a['valid']==a['new']==a['denominator']==1200 and a['reused']==0 and a['successes']==w and
              a['episodes']==fref(src) and a['protocol_sha256']==old['protocol']['sha256'] and
              a['weight_sha256']==WEIGHT and a['weight']['stats_sha256']==STATS,'R19A acceptance '+c)
        values=list(map(json.loads,src.read_bytes().splitlines()))
        check(len(values)==1200 and sorted(x['id'] for x in values)==KEYS and
              len(set(x['pairing_key'] for x in values))==1200 and sum(x['success'] for x in values)==w,'R19A summary '+c)
        rows[c]={x['id']:x for x in values}
    return rows,layout,proto['approved_devices'],sha(receipt)

def scene_check(row,key,base):
    cell,idx=map(int,key.split('-'))
    s=signed(BASE/'scenes'/(key+'.json'))
    check(base['benchmark']=='gr1' and base['condition']=='tabletop' and base['cell']==cell and
          base['trial']==base['valid_ordinal']==idx and base['limit']==720 and base['env_seed']==0 and
          base['B']==1 and base['slot']==0 and base['noise_seed']==42 and s['scene_seed']==0 and
          s['ordinal']==idx,'seed, protocol or reset order '+key)
    t=dict(base,**{k:s[k] for k in ('scene_seed','instruction','initial_id','initial_obs')})
    check(sha_ok(t['initial_obs']) and sha_ok(t['initial_id']),'missing initial digests')
    expected=dict(id=key,trial=t,task=t['task'],trial_index=idx,cell=cell,scene_digest=sig(s),
                  pairing_key=sig(dict(scene=sig(s),trial={k:t[k] for k in FIELDS})),queries=60,steps=720,termination='horizon')
    check(all(row.get(k)==v for k,v in expected.items()),'new trial identity '+key)
    return expected

def archive_check(c,x,expected,first):
    k=x['id']
    check(all(x.get(f)==v for f,v in expected.items()) and x['mode']=='tabletop' and x['domain']==D
          and type(x['success']) is bool and x['route']=='E-'+c,'unpaired reference '+k+' '+c)
    src=BASE/c/'rows'/(k+'.json')
    check(x['file']==str(src) and x['file_sha256']==sha(src),'reference row SHA '+k)
    raw=signed(src)
    check({a:b for a,b in raw.items() if a not in ('plans','commands')}=={a:b for a,b in x.items() if a not in ('file','file_sha256')},'R19A episodes table drift')
    check(len(raw['plans'])==60 and len(raw['commands'])==720 and raw['graph_replays']==60,'archived coverage')
    p=raw['plans'][0]
    check(all(p[f]==first[f] for f in ('image','state','noise','raw_sha256')),'first request mismatch '+k+' '+c)
    # On a shared identical prefix, an equal path must issue identical commands.
    return raw

def tensor(x,shape,dtype='torch.float32'):
    check(x['shape']==shape and x['dtype']==dtype and sha_ok(x['sha256']),'request tensor')
def route_check(p,router):
    scores=p['scores']; u=p['u']; gate=p['gate']; route=p['route']; hidden=p['h']
    check(len(scores)==20 and len(hidden)==64 and all(math.isfinite(x) for x in [*scores,*hidden,gate,p['score'],p['gap']]),'nonfinite decision')
    ordered=sorted(scores,reverse=True)
    check(type(u) is int and u==1+scores.index(ordered[0]) and p['score']==ordered[0] and
          p['gap']==float(np.float32(ordered[0]-ordered[1])),'Selector order, tie or margin')
    if router is not None:
        import torch
        with torch.inference_mode():
            value=router.gate[2](torch.tensor([hidden],dtype=torch.float32)).item()
        check(math.isfinite(value) and value==gate,'serialized gate replay')
    check(type(route) is int and route==(u if gate>0 else 0) and
          p['depths']==([15,27] if route else [12,30]),'Gate or block count')
def verify_plans(row,router,noise):
    key=row['id']
    trace_hash=row['sim_trace']
    check(sha_ok(trace_hash),'sim trace id')
    tr=signed(R/'collection/traces'/(trace_hash+'.json'))
    check(sig(tr)==trace_hash and tr['cell']==row['cell'] and tr['trial']==row['trial_index'] and tr['mode']=='fast'
          and tr['termination']=='horizon' and tr['steps']==720 and tr['poses']['0']['initial_id']==row['trial']['initial_id'],'trace '+key)
    steps=tr['controls']
    check(len(steps)==len(row['commands'])==720 and len(tr['plans'])==len(row['plans'])==60,'incomplete trace')
    check([s['command'] for s in steps]==row['commands'] and all(sha_ok(h) for h in row['commands']),'command mismatch')
    rewards=[float.fromhex(s['reward_hex']) for s in steps]
    check(all(math.isfinite(x) for x in rewards),'nonfinite reward')
    first_reward=next((i+1 for i,x in enumerate(rewards) if x>0),0)
    check(tr['success'] is row['success'] is bool(first_reward),'native any-step success '+key)
    check(row['plans'][0]['raw_sha256']==row['trial']['initial_obs'],'raw initial '+key)
    for j,p in enumerate(row['plans']):
        w=p['witness']; n=12*j
        check(w['remaining']==720-n and w['clock'][0]==n and w['prefix_success'] is bool(0<first_reward<=n)
              and w['recent']==sig(steps[max(0,n-12):n]),'clock or cumulative success')
        check(all(sha_ok(w[f]) for f in ('phys','controller','rng','wrapper')),'missing state')
        check(p['step']==n and p['replay'] is False and p['executed']==12 and p['t5_calls']==1 and p['noise']==noise and p['seconds']>0 and
              math.isfinite(p['seconds']) and sha_ok(p['raw_sha256']),'request protocol')
        tensor(p['image'],[3,256,256],'torch.bfloat16')
        tensor(p['state'],[29]);tensor(p['chunk'],[32,29])
        check(set(p['action'])=={'action.'+k for k in DIMS},'action keys')
        for name,width in DIMS.items():tensor(p['action']['action.'+name],[1,12,width])
        route_check(p,router)
    check(math.isclose(row['planning_s'],sum(p['seconds'] for p in row['plans']),rel_tol=1e-10),'request accounting')
    return first_reward

def duration(x):
    a,b=x['episode_s'],x['setup_s']
    check(a>0 and b>=0 and math.isfinite(a+b),'episode timing')
    return a+b

def audit_ledger(episode,request,ctx):
    router,noise,identity=ctx
    old,layout,devices,source=reference()
    seen=set();gate_docs={};rows=[];shared=Counter()
    for i,k in enumerate(KEYS):
        file=FORMAL/(k+'.json'); new=signed(file)
        expected=scene_check(new,k,layout[i])
        check(new['domain']==D and new['stage']=='formal' and new['route']=='R20' and new['mode']=='tabletop'
              and new['split']=='official' and new['ordinal']==new['trial_index'] and new['graph_replays']==60 and
              new['render_mode']=='fast' and new['seal']==sha(R/'checks/seal.json'),'formal identity')
        check(new['pairing_key'] not in seen,'duplicate paired key')
        seen.add(new['pairing_key'])
        dev=new['hardware']; idx=dev['id']
        check(dev in devices and all(new[key]==value for key,value in identity.items()),'device or deployment drift')
        for field,tag in [('gate','gpu'),('formal_gate','formal')]:
            p=R/f'checks/{tag}-{idx}.json'
            if p not in gate_docs:
                doc=read(p)
                require=dict(status='PASS',uuid=dev['uuid'],protocol=identity['protocol'])
                if tag=='formal':require.update(identity)
                check(all(doc.get(k)==v for k,v in require.items()),'hardware admission '+str(p))
                gate_docs[p]=sha(p)
            check(new[field]==gate_docs[p],'hardware receipt '+str(p))
        record={'R20':new}
        for c in REF:
            x=record[c]=old[c][k]
            ref=archive_check(c,x,expected,new['plans'][0])
            if c in ('P42','BS2-42'):
                for j,(p,q) in enumerate(zip(new['plans'],ref['plans'])):
                    if p['route']!=int(c=='BS2-42'):break
                    check(all(p[m]==q[m] for m in ('image','state','noise','action','chunk','raw_sha256')) and
                          new['commands'][j*12:j*12+12]==ref['commands'][j*12:j*12+12],'matching prefix drift '+k+' '+c)
                    shared[c]+=1
                else:check(new['success']==ref['success'],'identical action trajectory outcome drift')
        first=verify_plans(new,router,noise)
        ok={c:x['success'] for c,x in record.items()}
        times={c:duration(x) for c,x in record.items()}
        counts=route_counts(new['plans'])
        tr=new['trial']
        common=dict(id=k,cell=new['cell'],trial_index=new['trial_index'],task=new['task'],group=group(new['task']),
                    pairing_key=new['pairing_key'],scene_digest=new['scene_digest'],initial_id=tr['initial_id'],
                    initial_obs=tr['initial_obs'],gpu=idx)
        entry=dict(**common,success=ok,times=times,route_counts=counts,setup_s=new['setup_s'],episode_s=new['episode_s'],
                   first_positive_step=first,planning_s=new['planning_s'],file_sha256=sha(file))
        rows.append(entry)
        episode.add(dict(**common,**{c:int(ok[c]) for c in METHODS},**{c+'_total_s':times[c] for c in METHODS},
                     setup_s=new['setup_s'],episode_s=new['episode_s'],planning_s=new['planning_s'],first_positive_step=first,
                     splits=counts['splits'],switches=counts['switches'],gate_switches=counts['gate_switches'],
                     steps=720,plans=60,trace=new['sim_trace'],file_sha256=entry['file_sha256'],router_sha256=identity['weight']))
        prev=None
        for j,p in enumerate(new['plans']):
            route=p['route'];w=p['witness']
            request.add(dict(id=k,cell=new['cell'],trial_index=new['trial_index'],task=new['task'],pairing_key=new['pairing_key'],
                         gpu=idx,plan=j,control_start=j*12,executed=12,prefix_success=int(w['prefix_success']),
                         proposal=p['u'],proposal_blocks=UID[p['u']],score=p['score'],gap=p['gap'],gate=p['gate'],
                         route=route,blocks=UID[route],accepted=int(route>0),switched=int(prev is not None and route!=prev),
                         depth_0=p['depths'][0],depth_1=p['depths'][1],seconds=p['seconds'],t5_calls=p['t5_calls'],
                         raw_sha256=p['raw_sha256'],image=p['image']['sha256'],state=p['state']['sha256'],noise=p['noise'],
                         chunk=p['chunk']['sha256'],command_digest=sig(new['commands'][12*j:12*j+12]),
                         scores=canon(p['scores']),h=canon(p['h'])))
            prev=route
        if (i+1)%100==0:print('verified',i+1,'formal episodes and',4*(i+1),'references',flush=True)
    check(len(seen)==1200 and request.n==72000 and episode.n==1200,'ledger coverage')
    return rows,dict(**identity,noise=noise,seal=sha(R/'checks/seal.json'),archive=source,archive_wins=REF,
            admissions={str(p.relative_to(R)):v for p,v in gate_docs.items()},same_path_prefix_requests=dict(shared),
            formal_file_hashes=sig([x['file_sha256'] for x in rows]),source=sha(__file__),stats_source=STATS_SHA)

def route_counts(plans):
    u=[p['u'] for p in plans]; v=[p['route'] for p in plans]
    prop=Counter(u); act=Counter(v)
    transitions=list(zip(v,v[1:]))
    return dict(decisions=len(v),splits=len(v)-act[0],switches=sum(a!=b for a,b in transitions),
                gate_switches=sum(bool(a)!=bool(b) for a,b in transitions),
                split_switches=sum(a!=b and a>0 and b>0 for a,b in transitions),
                proposal_switches=sum(a!=b for a,b in zip(u,u[1:])),transitions=len(transitions),
                proposal_counts=[prop[i] for i in range(21)],route_counts=[act[i] for i in range(21)])

def routing(rows):
    all_counts=[r['route_counts'] for r in rows]
    obj={k:sum(x[k] for x in all_counts) for k in ('decisions','splits','switches','gate_switches','split_switches','proposal_switches','transitions')}
    for k in ('proposal_counts','route_counts'):
        obj[k]={name:sum(x[k][i] for x in all_counts) for i,name in enumerate(UID)}
    obj.update(split_rate=obj['splits']/obj['decisions'],switch_rate=obj['switches']/obj['transitions'],
               coverage=sum(obj['route_counts'][key]>0 for key in UID[1:]),
               proposal_coverage=sum(obj['proposal_counts'][key]>0 for key in UID[1:]),
               p42_only_episodes=sum(x['splits']==0 for x in all_counts),bs2_only_episodes=sum(x['route_counts'][1]==60 for x in all_counts),
               all_accepted_episodes=sum(x['splits']==60 for x in all_counts),mixed_gate_episodes=sum(0<x['splits']<60 for x in all_counts))
    check(obj['gate_switches']+obj['split_switches']==obj['switches'],'inconsistent transitions')
    return obj

def aggregate(rows):
    # Mirror R19A stats19._draw_counts: task order sorted by task name, then native ordinal.
    ref=stats19()
    check(ref['SEED']==SEED and ref['BOOT']==DRAW,'wrong R19A draw settings')
    rng=np.random.default_rng(SEED)
    summary={};pairs={};tasks=[]
    data=defaultdict(list)
    for task,grouped in itertools.groupby(sorted(rows,key=lambda x:(x['task'],x['trial_index'])),key=lambda x:x['task']):
        sample=list(grouped)
        check(len(sample)==50 and [r['trial_index'] for r in sample]==list(range(50)),'missing task ordinals')
        x=np.array([[r['success'][c] for r in sample] for c in METHODS],dtype=np.int8)
        # All five methods and all comparisons share the same sampled indices.
        inds=rng.integers(50,size=(DRAW,50),dtype=np.int32)
        counts=np.stack([v[inds].sum(axis=1,dtype=np.int32) for v in x])
        groupname=group(task)
        for name in ('All',groupname):
            data[name].append((x,counts,sample))
        tasks.append(dict(cell=sample[0]['cell'],task=task,group=groupname,
                          summary=method_summary(sample),pairs=comparisons(x,counts,ref),routing=routing(sample)))
    check(len(data['Close'])==6 and len(data['Novel'])==18 and len(tasks)==24,'wrong task coverage')
    for name in RANGES:
        sample=[r for _,_,items in data[name] for r in items]
        summary[name]=method_summary(sample)
        pairs[name]=comparisons(np.concatenate([x for x,_,_ in data[name]],axis=1),sum(c for _,c,_ in data[name]),ref)
    return dict(summary=summary,pairs=pairs,tasks=sorted(tasks,key=lambda x:x['cell']),routing=routing(rows),
                routing_by_outcome={k:routing(sample) for k,sample in (
                    ('win',[x for x in rows if x['success']['R20']]),('loss',[x for x in rows if not x['success']['R20']])) if sample},
                primary='BS2-42',draws=DRAW,seed=SEED,
                point_win=summary['All']['R20']['wins']>summary['All']['BS2-42']['wins'])

def method_summary(sample):
    result={}
    for c in METHODS:
        wins=sum(int(r['success'][c]) for r in sample)
        t=[r['times'][c] for r in sample]
        good=[r['times'][c] for r in sample if r['success'][c]]
        bad=[r['times'][c] for r in sample if not r['success'][c]]
        result[c]=dict(n=len(t),wins=wins,losses=len(t)-wins,rate=wins/len(t),blocks=BLOCKS[c],mean_s=math.fsum(t)/len(t),
                       total_s=math.fsum(t),median_s=float(np.median(t)),p95_s=float(np.percentile(t,95)),
                       mean_win_s=math.fsum(good)/len(good) if good else None,mean_fail_s=math.fsum(bad)/len(bad) if bad else None)
    return result

def comparisons(x,counts,ref):
    result={};n=x.shape[1]
    for idx,c in enumerate(METHODS[1:],start=1):
        delta=x[0]-x[idx]
        w,l=int((delta>0).sum()),int((delta<0).sum());both=int((x[0]*x[idx]).sum())
        exact=ref['_mcnemar'](w,l)
        check(w-l==int(x[0].sum()-x[idx].sum()),'pair count')
        result[c]=dict(W=w,L=l,net=w-l,n=n,delta_pp=(w-l)*100/n,both_success=both,both_failure=n-both-w-l,
                       ci95_pp=ref['_ci']((counts[0]-counts[idx])*100./n),**exact)
    return result

def markdown(x):
    s=x['summary']; r=x['routing']; main=x['pairs']['All']['BS2-42']
    def fmt(p):return f'{p*100:.2f}%'
    def value(t):return '—' if t is None else f'{t:.2f}'
    def keypair(z):return f"{z['W']}/{z['L']}"
    def pct(c):return f"{c['wins']}/{c['n']} ({fmt(c['rate'])})"
    label={'All':'全量','Close':'Close','Novel':'Novel'}
    lo,hi=main['ci95_pp']
    decision='超过' if x['point_win'] else '与之持平' if main['net']==0 else '低于'
    if main['net']==0:outcome='与 BS2-42 持平'
    else:outcome=decision+' BS2-42'
    interval='区间跨过或接触零，数据未能确认总体差异。' if lo<=0<=hi else '区间高于零。' if lo>0 else '区间低于零。'
    lines=['## 正式闭环与配对检验','',
           f"R20 成功 {s['All']['R20']['wins']} 局，点估计{outcome}。主比较净差 {main['net']:+d} 局，差值 {main['delta_pp']:+.2f} 个百分点。{interval}",
           '', '五路使用同一批初态。配对逐局校验任务、原生顺序、场景摘要、初始状态、首帧与 seed 42 动作噪声。每局执行 720 个控制步，任一步原生奖励大于零即记为成功。', '',
           '| 范围 | R20 | BS2-42 | P42 | F60 | U36 |','|---|---:|---:|---:|---:|---:|']
    for scope in RANGES:
        lines.append('| '+label[scope]+' | '+' | '.join(pct(s[scope][c]) for c in METHODS)+' |')
    lines+=['','W 为仅 R20 成功，L 为仅参照成功。固定任务，在每个任务内对 50 个配对初态有放回抽样 20,000 次，随机种子 42。五路共用抽样索引，报告百分位区间和双侧精确 McNemar 检验。全量相对 BS2-42 为主比较，其他比较和分组用于辅助分析。', '',
            '| 范围 | R20 减参照 | W/L | 双胜 | 双败 | 净局数 | 差值（百分点） | 95% 区间（百分点） | p |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope in RANGES:
        for c in REF:
            z=x['pairs'][scope][c];a,b=z['ci95_pp']
            lines.append(f"| {label[scope]} | {c} | {keypair(z)} | {z['both_success']} | {z['both_failure']} | {z['net']:+d} | {z['delta_pp']:+.2f} | [{a:+.2f}, {b:+.2f}] | {z['p_text']} |")
    lines+=['','## 正式路由覆盖与切换','',
        f"共 {r['decisions']:,} 次重新决策，接受 {r['splits']:,} 次，拆分率 {fmt(r['split_rate'])}。20 个非空集合中，Selector 提出 {r['proposal_coverage']} 种，实际执行 {r['coverage']} 种。每次规划调用 42 个动作块，共 {42*r['decisions']:,} 次。",
        '',f"只统计同一局中的相邻规划。在 {r['transitions']:,} 次过渡中，实际路径切换 {r['switches']:,} 次（{fmt(r['switch_rate'])}），其中 Gate 开关变化 {r['gate_switches']:,} 次，连续接受时集合变化 {r['split_switches']:,} 次。提案变化 {r['proposal_switches']:,} 次。",
        '', f"全局拒绝 {r['p42_only_episodes']} 局，全局接受 {r['all_accepted_episodes']} 局，同局既有接受又有拒绝 {r['mixed_gate_episodes']} 局。全程固定 123 的局数为 {r['bs2_only_episodes']}。", '',
        '| 路径 | 提案次数 | 执行次数 | 占全部决策 |','|---|---:|---:|---:|']
    for name in UID:
        proposal=r['proposal_counts'][name] if name!='P42' else '—'
        lines.append(f"| {name} | {proposal} | {r['route_counts'][name]} | {fmt(r['route_counts'][name]/r['decisions'])} |")
    lines+=['','## 逐任务结果','',
            '每项各 50 局。五路单元格给出成功率和平均整局秒数，均含失败局。整局耗时为环境准备与本局执行时间之和，包含共享设备的排队时间。任务名省略共同前后缀，完整名称见逐局表。',
            '', '| 任务 | R20 | BS2-42 | P42 | F60 | U36 | 对 BS2-42 W/L | 对 P42 W/L | 拆分率 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for item in x['tasks']:
        cells=[f"{m['rate']:.0%} / {m['mean_s']:.2f}" for m in (item['summary'][c] for c in METHODS)]
        lines.append(f"| {shorttask(item['task'])} | "+' | '.join(cells)+f" | {keypair(item['pairs']['BS2-42'])} | {keypair(item['pairs']['P42'])} | {fmt(item['routing']['split_rate'])} |")
    lines+=['','## 失败与耗时','',
            '| 方法 | 失败局数 | 全部局平均秒数 | 成功局平均秒数 | 失败局平均秒数 | 整局 p50 秒 | 整局 p95 秒 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for c in METHODS:
        m=s['All'][c]
        lines.append(f"| {c} | {m['losses']} | {m['mean_s']:.2f} | {value(m['mean_win_s'])} | {value(m['mean_fail_s'])} | {m['median_s']:.2f} | {m['p95_s']:.2f} |")
    if len(x['routing_by_outcome'])==2:
        win=x['routing_by_outcome']['win'];loss=x['routing_by_outcome']['loss']
        lines+=['',f"按整局最终结果汇总，成功局的拆分率为 {fmt(win['split_rate'])}，失败局为 {fmt(loss['split_rate'])}。统计包含已经成功之后的规划，这一关联无法识别某次路由选择的因果效应。"]
    lines+=['', '逐局证据见 [episodes.csv](results/episodes.csv)，逐请求分数、提案、Gate、执行路径和输入输出摘要见 [requests.csv](results/requests.csv)。[pairs.json](results/pairs.json) 保留各任务的配对统计、覆盖、切换与耗时。','']
    return '\n'.join(lines)

class Output:
    """The verify path compares the byte stream without creating any files."""
    def __init__(self,path,write):
        self.path=path.resolve(); self.write=write; self.h=hashlib.sha256(); self.n=0;self.f=None
        check(self.path.is_relative_to(R),path)
        if write:
            self.path.parent.mkdir(exist_ok=True,parents=True)
            self.f=tempfile.NamedTemporaryFile(dir=self.path.parent,prefix='.pairs-',delete=False)
    def emit(self,buf):
        self.h.update(buf)
        if self.f is not None:self.f.write(buf)
    def add(self,row):
        if not self.n:
            self.writer=csv.DictWriter(CsvSink(self),fieldnames=list(row),lineterminator='\n')
            self.writer.writeheader()
        self.writer.writerow(row)
        self.n+=1
    def __enter__(self):return self
    def __exit__(self,kind,*_):
        try:
            if self.f:
                self.f.flush();os.fsync(self.f.fileno());self.f.close()
                if kind is None:
                    try:os.link(self.f.name,self.path)
                    except FileExistsError:pass
            if kind is None:check(sha(self.path)==self.h.hexdigest(),'publication mismatch '+str(self.path))
        finally:
            if self.f:Path(self.f.name).unlink(missing_ok=True)

class CsvSink:
    def __init__(self,out):self.out=out
    def write(self,s):
        data=s.encode('utf-8')
        self.out.emit(data)
        return len(s)

def publish(write):
    # No output before the seal and 1,200 committed keys have been checked.
    ctx=preconditions()
    target=R/'results'
    with Output(target/'episodes.csv',write) as episodes,Output(target/'requests.csv',write) as requests:
        rows,proof=audit_ledger(episodes,requests,ctx)
        obj=aggregate(rows)
        check(obj['routing']['decisions']==72000 and obj['routing']['transitions']==70800,'formal request total')
        check({c:obj['summary']['All'][c]['wins'] for c in REF}==REF,'reference wins')
        obj['evidence']=proof
    for path,buf in [(target/'pairs.json',(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()),
                     (target/'pairs.md',markdown(obj).encode())]:
        with Output(path,write) as stream:stream.emit(buf)
    receipt=dict(status='PASS',domain=D,reference_episodes=4800,episodes=1200,requests=72000,steps=864000,
                 evidence=proof,sha256={p:sha(target/p) for p in ['episodes.csv','requests.csv','pairs.json','pairs.md']})
    with Output(R/'checks/pairs.json',write) as stream:stream.emit((canon(receipt)+'\n').encode())
    print('PASS','publish' if write else 'verify',canon(obj['summary']['All']),canon(obj['pairs']['All']),flush=True)

def selftest():
    # Purely fabricated examples with a known outcome; never touch the formal ledger or archive.
    sample=[]
    for i in range(1200):
        cell,j=divmod(i,50)
        task='gr1_unified/'+('PnPSyntheticClose' if cell<6 else 'PosttrainPnPNovelFromSynthetic')+f'{cell:02}'
        ok=dict(zip(METHODS,[j<27,2<=j<26,False,True,j<27]))
        plans=[dict(route=[0,2,3,0][a%4],u=[1,2,3,4][a%4]) for a in range(60)]
        sample.append(dict(cell=cell,trial_index=j,task=task,success=ok,times=dict.fromkeys(METHODS,1.25),route_counts=route_counts(plans)))
    x=aggregate(sample); z=x['pairs']['All']['BS2-42']
    check(z['W']==72 and z['L']==0 and z['net']==72 and z['delta_pp']==6. and
          math.isclose(z['p_exact'],2**(-71),rel_tol=1e-12),'exact paired statistic')
    check(x['summary']['Close']['R20']['wins']==162 and x['summary']['Novel']['R20']['wins']==486 and
          x['pairs']['All']['U36']['ci95_pp']==[0.,0.] and x['pairs']['All']['U36']['p_exact']==1.,'stratification')
    check(x['routing']['switches']==54000 and x['routing']['splits']==36000 and x['routing']['coverage']==2,'switching')
    p=dict(scores=[-1.0]*20,score=-1.,gap=0.,gate=0.,route=0,u=1,h=[0.]*64,depths=[12,30])
    route_check(p,None)
    route_check(dict(p,gate=0.1,route=1,depths=[15,27]),None)
    for bad in [dict(gate=float('nan')),dict(u=2),dict(route=1),dict(gap=.2)]:
        try:route_check(dict(p,**bad),None)
        except ValueError:continue
        raise ValueError('invalid decision accepted')
    with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='demo-pairs-') as td:
        t=Path(td)
        for write in (True,False):
            with Output(t/'episodes.csv',write) as stream:
                for r in sample:stream.add(dict(task=r['task'],trial=r['trial_index'],pairs=canon(r['success'])))
            with Output(t/'summary.md',write) as stream:stream.emit(markdown(x).encode())
        check(len((t/'episodes.csv').read_bytes().splitlines())==1201 and '双侧精确' in (t/'summary.md').read_text(),'CSV or report')
    print('PASS synthetic paired tests. No formal data accessed.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['selftest','publish','verify'])
    mode=cli.parse_args().action
    if mode=='selftest':selftest()
    else:publish(mode=='publish')
