"""Independent C audit of one completed four-slot run. Read-only, stdlib only.
Caller can inspect statistical differences without confusing them with corrupt records.
"""
import ast
from collections import Counter, defaultdict
import datetime
import hashlib
import json
import math
from pathlib import Path as P
import re

ROOT=P(__file__).resolve().parents[1]
B=ROOT.parent/'R08B_32x10'
SUITES=('spatial','object','goal','long')
IDS=('D0','D1','D2','D3')
NATIVE=('libero_spatial','libero_object','libero_goal','libero_10')
OUTCOME=('suite','task_id','init_state','wave','slot','stabilized_state_hash','first_frame_hash',
         'planning_hashes','actions_hash','terminal','steps','success','requests','batches',
         'first_action_hash','command_hashes','noise_seed','noise_hash')
FIELDS=('stabilized_state_hash','first_frame_hash','noise_hash','noise_seed','first_plan_hash','planning_hashes',
        'first_action_hash','command_hashes','actions_hash','success','steps','terminal','requests','batches')
HEX=re.compile('[0-9a-f]{64}').fullmatch
SINGLE={'42':'dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5',
        '43':'120a9590914ccc63d33cb60ce8db742ae67fe4efaf3ac4f6ccaa4e127c642f23'}

def need(ok,*why):
    if not ok:raise ValueError(why)
def unique(kv):
    result=dict(kv)
    need(len(kv)==len(result),'duplicate JSON key')
    return result
def loads(b):return json.loads(b,object_pairs_hook=unique)
def read(p):return loads(P(p).read_bytes())
def lines(p):
    with P(p).open('rb') as f:
        for b in f:yield loads(b)
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def h(x):return sha(enc(x))
def digest(p):
    m=hashlib.sha256()
    with P(p).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):m.update(part)
    return m.hexdigest()
def valid(s):return isinstance(s,str) and HEX(s) is not None
def same(a,b,keys):return all(a[k]==b[k] and type(a[k])==type(b[k]) for k in keys)
def outcome(r):return {k:r[k] for k in OUTCOME}

def prepare(i):
    need(i in IDS and P.cwd()==ROOT,'id/root',i)
    j=IDS.index(i)
    k=4 if j%2==0 else 2
    base='A'+str(j%2)
    seed=42+j//2
    spec=dict(id=i,vision='E',action='E',kv=4,n=2,d=.5,ka=[k,k],read=[list(range(5-k,5))]*2,
              vision_blocks=30,action_blocks=12+12*k,base=base,env_seed=42,noise_seed=seed)
    diag=read('plans/diagnostic.json')
    need((diag['H'],diag['E'],diag['B'])==(32,10,4) and diag['queue'][j]==spec,'diagnostic plan')
    need(diag['deadline']==read('deadline.json'),'deadline')
    ready=read('plans/ready.json')
    for f,s in ready.items():
        need(P(f).resolve().is_relative_to(ROOT) and digest(f)==s,'C changed',f)
    ref=read('plans/source_code.json')
    need(ref==read(B/'plans/code.json') and all(digest(B/f)==s for f,s in ref.items()),'B code changed')
    meta=read('plans/history.json');audit=read('checks/history.json');pre=read('checks/preflight.json')
    need(audit['passed'] and audit['history_hash']==h(meta) and pre['status']=='PASS','preflight/history')
    g=read('checks/g0.json')
    need(g['wiring']==ready['plans/expected_paths.json'] and set(g['recovery'])=={'after','before','control','half','written'}
         and len(set(g['recovery'].values()))==1 and valid(g['recovery']['control']),'G0 recovery')
    need(g['masks']==dict(steps=[1,10,11,400],requests=[1,1,2,40],mismatch_detected=True) and
         g['stats']==dict(full=2000,long=500,family=8,p0=1,p3=.25),'G0 masks and statistics')
    pl=list(lines('plans/episodes.jsonl'));top=read('plans/topology.json');prot=read('plans/protocol.json')
    need(len(pl)==2000 and len(top)==7 and top==prot['devices']==meta['topology'],'shards')
    need([d['index'] for d in top]==list(range(1,8)) and len({d['uuid'] for d in top})==7,'GPU 1-7')
    need(digest('plans/episodes.jsonl')==digest(B/'plans/episodes.jsonl'),'manifest')
    env=prot['environment']
    tasks={(x['suite'],x['task_id']):x['name'] for x in env['tasks']}
    need(len(tasks)==len(env['tasks'])==40,'task names')
    for p,r in enumerate(pl):
        w,slot=divmod(p,4);suite=p//500;t=p//50%10
        device=top[w%7]
        need((r['suite'],r['task_id'],r['init_state'],r['task_name'])==
             (SUITES[suite],t,p%50,tasks[NATIVE[suite],t]),'task',p)
        need(r['worker']==w%7==device['worker'] and r['wave']==w and r['slot']==slot and
             r['uuid']==r['egl']==device['uuid']==device['egl_uuid'],'binding',p)
    assets=read('plans/assets.common.json')
    for key in ('harness','versions','imports','sources','python','system','executable','tasks','affine','text_cache_sha256','prompts','prompt_template'):
        need(assets['environment'][key]==env[key],key)
    need(pre['versions']==env['versions'] and pre['harness']==env['harness'] and
         pre['harness']['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8','versions')
    weight=read('weights/'+base+'.json')
    for key in ('E','stats','VAE','text'):
        need(pre['files'][key]==assets['files'][key]==meta['sources'][key] and
             weight['sources'][key]['sha256']==pre['files'][key]['sha256'],'locked source',key)
    need(weight['roles']==dict(action='E',vision='E',proprio='E',step_condition='E',vae='VAE'),'weights')
    path=lambda a:[0,1,2]+[3,4,5,6,7,8]*a+[9,10,11]
    step=dict(action=path(k),vision=path(k),slots=[0,1,2]+list(range(27-6*k,30)))
    trace=dict(vision=path(4),steps=[step]*2)
    need(trace==weight['trace']==read('plans/expected_paths.json')[base],'KV trace')
    old=read(B/'checkpoints'/base/'signature.json')
    need(old==meta['groups'][base]['signature'] and old['protocol']==pre['protocol']==h(prot)
         and old['plan']==pre['plan']==h(pl) and old['topology']==h(top) and old['code']==h(ref)
         and old['weights']==h(weight) and old['config']==h(weight['spec']),'history signature')
    need(dict(weight['spec'],id=i,base=base,env_seed=42,noise_seed=seed)==spec,'historical route')
    pins=read('plans/noise.json')
    need(pins==pre['noise'] and {q:v['sha256'] for q,v in pins.items()}==SINGLE and
         pins['42']['reference']==meta['noise_B4_G1'],'noise fingerprint')
    pin=pins[str(seed)]
    sig=dict(old,id=i,config=h(spec),source_code=h(ref),code=h(ready),base=base,noise=pin['sha256'])
    window=diag['deadline']
    if i=='D3' and P('D3_supplement/frozen.json').is_file():
        folder=P('D3_supplement')
        need(digest(folder/'frozen.json')=='08c020bc18c773cc11500a2c067b07601b49f8c46e1a3ea881d89be62064cd91','D3 manifest')
        for f,v in read(folder/'frozen.json').items():
            need(digest(f)==v,'supplementary launcher',f)
        for f,v in read(folder/'first_manifest.json').items():
            need(digest(f)==v,'first window archive',f)
        window=read(folder/'deadline.json')
        need(window==read(folder/'run.lock') and window['prior_run_id']==diag['deadline']['run_id']
             and window['start']>diag['deadline']['deadline'] and window['deadline']-window['start']==9000
             and window['mono_deadline']-window['mono']==9000 and window['boot_id']==diag['deadline']['boot_id'],'D3 timebox')
        if (folder/'transfer.json').is_file():
            need(digest(folder/'evaluation_guard.json')=='7128aaf4017f1cd713760d5e6f30e11a9e2ea9a0e3a196cc1b5e2e8d82673d6f','evaluation guard manifest')
            for f,v in read(folder/'evaluation_guard.json').items():need(digest(f)==v,'evaluation guard',f)
            move=read(folder/'transfer.json')
            need(move['run_id']==window['run_id'] and move['commits']==dict(D0=2000,D1=2000,D2=2000,D3=8),'transfer cursor')
            starts=[x for x in lines('logs/eval_share.jsonl') if x['utc']>=move['utc']]
            need(starts and all(x['R08_worker_count']==7 and x['headroom_mib']>=15360 and x['priority']=='R08' for x in starts),'R08 priority')
        prior=read(folder/'first_window/STATUS.json')
        need(prior['state']=='TIMEBOX_PARTIAL' and prior['by_config']==dict(D0=2000,D1=2000,D2=2000,D3=0),'D3 eligibility')
        fresh=read(folder/'preflight.json')
        need(fresh==dict(pre,utc=fresh['utc']),'D3 asset or environment drift')
        old=read(folder/'first_window/checks/D3/structure.json')
        new=read('checks/D3/structure.json')
        need(old['signature']==new['signature']==sig and old['examples']==new['examples'],'D3 step-0 drift')
    return dict(i=i,base=base,spec=spec,signature=sig,trace=trace,path_hash=h(trace),numeric=prot['numeric'],pin=pin,
                top=top,plan=pl,history=meta,env=env,ck=P('checks')/i,start=window['start'],
                deadline=window['start']+8700,run_id=window['run_id'])

def worker_env(ctx,j,data):
    env=data['environment']
    need(env['uuid']==ctx['top'][j]['uuid'] and same(env,ctx['numeric'],ctx['numeric']),'CUDA/backend',j)
    need(data['id']==ctx['i'] and data['worker']==j,'worker id',j)

def structure(ctx):
    s=read(ctx['ck']/'structure.json')
    b=read(B/'checks'/ctx['base']/'structure.json')
    worker_env(ctx,IDS.index(ctx['i'])+2,s)
    need(s['stage']=='structure' and s['signature']==ctx['signature'] and
         s['historical_input']==digest('checks/b1_inputs.npz')==read(B/'checks/b1_source.json')['archive']==b['observations'],'G1 observations')
    trace=ctx['trace'];seed=ctx['spec']['noise_seed']
    hook=[['v',v,4] for v in trace['vision']]+[['a',v,4] for st in trace['steps'] for v in st['action']]
    masks=[[True]*4,[True,False,True,False],[False,True,False,True]]
    for a,r,m in zip(s['examples'],b['examples'],masks,strict=True):
        need(a['mask']==m and a['trace']==trace and a['hook']==r['hook']==hook and a['shapes']==dict(vision=4,action=[4,4]),'G2 hook')
        need(a['time']==[1000.,500.] and a['dt']==[-.5]*2 and a['d']==[.5]*2,'Euler')
        need(a['reference'].keys()==r['reference'].keys(),'G1 fields')
        for x,y,delta in [*a['reference'].values(),a['repeat'],a['command']]:
            need(valid(x) and x==y and delta==0.,'G1 equal')
        need(a['reference']['noise'][0]==ctx['pin']['reference'],'G1 noise')
        need(a['output']==a['reference']['full'][0]==a['repeat'][0] and
             a['velocity']==[a['reference'][f'speed{j}'][0] for j in range(2)] and
             a['after']==[a['reference'][f'updated{j}'][0] for j in range(2)],'G1 per step')
        refkeys=r['reference'].keys() if seed==42 else ('images','state','text','mask','time','delta','latents','context')
        need(all(a['reference'][k]==r['reference'][k] for k in refkeys),'G1 historical inputs')
    return dict(inputs=s['historical_input'],examples=3,reference_fields=len(s['examples'][0]['reference']),
                vision_blocks=len(trace['vision']),action_blocks=sum(len(st['action']) for st in trace['steps']),
                noise_reference=ctx['pin']['reference'],sha256=h(s))

def episode(ctx,r,j):
    need(same(r,ctx['plan'][j],ctx['plan'][j]) and r['id']==ctx['i'] and r['protocol_hash']==ctx['signature']['protocol'],'episode key',j)
    need(r['noise_hash']==ctx['pin']['sha256'] and r['noise_seed']==ctx['spec']['noise_seed'],'episode noise',j)
    n=r['steps'];q=r['requests'];cap=700 if j>=1500 else 400
    need(type(n) is int and type(q) is int and 0<n<=cap and q==(n+9)//10,'steps',j)
    need(type(r['success']) is bool and (r['success'] or n==cap) and r['terminal']==('success' if r['success'] else 'timeout'),'termination',j)
    need(r['command_shape']==[7] and r['command_dtype']=='<f4' and len(r['command_hashes'])==n and
         all(map(valid,r['command_hashes'])) and r['first_action_hash']==r['command_hashes'][0],'dispatched action',j)
    need(len(r['planning_hashes'])==q and all(map(valid,r['planning_hashes'])) and r['batches']==[4]*q,'plan hashes',j)
    need(all(valid(r[k]) for k in ('actions_hash','first_frame_hash','stabilized_state_hash')),'hash',j)
    need(math.isfinite(r['wall_s']) and r['wall_s']>0 and len(r['boundary'])==q-1 and
         all(len(z)==3 and z[2] in (0,1) and all(math.isfinite(v) and v>=0 for v in z) for z in r['boundary']),'slot log',j)

def verify_wave(ctx,base,w):
    record=read(base/f'wave-{w:04d}.json')
    b=record['body'];rows=b['results'];batches=b['batches']
    need(record['sha256']==h(b) and b['signature']==ctx['signature'] and b['wave']==w and
         len(rows)==4 and list(map(h,rows))==b['slot_hashes'],'commit or slot digest',base,w)
    for t,r in enumerate(rows):
        episode(ctx,r,4*w+t)
        need(read(base/f'seen-{w:04d}-{t}.json')==outcome(r),'partial evidence',w,t)
    need(len(batches)==max(r['requests'] for r in rows),'wave count',w)
    for j,a in enumerate(batches):
        active=[j<r['requests'] for r in rows]
        need(a['active']==active and a['padding']==4-sum(active) and a['size']==4 and
             a['measured_shapes']==dict(vision=4,action=[4,4]),'B4',w,j)
        need(a['noise_hash']==ctx['pin']['sha256'] and a['trace_hash']==ctx['path_hash'],'noise/trace',w,j)
        ms=a['latency_ms']
        need(ms>0 and math.isfinite(ms) and len(a['requests_ms'])==4 and
             all((v is None if not act else v is not None and math.isfinite(v) and v>=ms)
                 for act,v in zip(active,a['requests_ms'])),'request timing',w,j)
    return record

def compare(a,b):
    """Field differences only over records actually containing both values."""
    num=Counter();diff=Counter();first={};long=Counter();den=Counter()
    for x,y in zip(a,b,strict=True):
        need(same(x,y,('suite','task_id','init_state','wave','slot')),'unaligned comparison')
        for key in FIELDS:
            attr='planning_hashes' if key=='first_plan_hash' else key
            if attr not in x or attr not in y:continue
            num[key]+=1
            if x['suite']=='long':den[key]+=1
            eq=(x[attr][0]==y[attr][0]) if key=='first_plan_hash' else (x[attr]==y[attr])
            if not eq:
                first.setdefault(key,[x['wave'],x['slot']]);diff[key]+=1;long[key]+=int(x['suite']=='long')
    return dict(n=len(a),compared={k:num[k] for k in FIELDS},differences={k:diff[k] if num[k] else None for k in FIELDS},
                long_compared={k:den[k] for k in FIELDS},long_differences={k:long[k] if den[k] else None for k in FIELDS},
                first_mismatch=first,unavailable=[k for k in FIELDS if not num[k]])

def proof_index(ctx):
    records={}
    for row in lines('logs/workers.jsonl'):
        if row['id']!=ctx['i']:continue
        p=P(row['job'])
        need(p not in records and p.resolve().is_relative_to((ROOT/'checks').resolve()),'duplicate worker',p)
        records[p]=row
    pids={r['pid'] for r in records.values()}
    need(len(pids)==len(records),'pid reuse within configuration')
    egl=defaultdict(dict)
    groups={r['pid'] for r in lines('logs/children.jsonl') if r['script']=='run_c'}
    for path in P('checks/egl').glob('*.jsonl'):
        with path.open('rb') as f:
            first=f.readline()
            if not first.endswith(b'\n'):continue
            head=loads(first);pid=head['parent']
            if pid not in pids:continue
            slot=head['slot']
            need(slot in range(4) and slot not in egl[pid] and head['group'] in groups,'EGL process',path)
            need(path.stem.endswith(f"-{head['pid']}-{slot}"),'EGL filename',path)
            body={}
            for line in f:
                # A terminated, uncommitted wave may leave a partial final line.
                if not line.endswith(b'\n'):break
                z=loads(line);w=z['wave']
                need(w not in body and z['slot']==slot,'duplicate GL record',path,w)
                body[w]=z
            egl[pid][slot]=(head,body)
    return records,egl

def state_hash(fields):
    """Independent byte serialization of the dict of simulator substate digests."""
    def pack(tag,b=b''):return tag+len(b).to_bytes(8,'little')+b
    data=pack(b'{')
    for key in sorted(fields):
        data+=pack(b's',key.encode())+pack(b's',fields[key].encode())
    return sha(data+pack(b'}'))

def worker(ctx,index,jobpath,stage,j,expected):
    records,egl=index
    path=P(jobpath)
    row=records[path];job=read(path);d=ctx['top'][j];uid=d['uuid']
    need(job['signature']==ctx['signature'] and job['spec']==ctx['spec'] and job['id']==ctx['i'] and
         job['stage']==row['stage']==stage and job['worker']==row['worker']==j and row['uuid']==uid and
         P(job['output'])==path.with_suffix('.json') and P(job['trial'])/stage==path.parent,'job',path)
    log=path.with_suffix('.log').read_text(errors='replace')
    match=re.search(r'GPU ready (\{[^\r\n]*\})',log)
    need(match and 'loaded '+ctx['i'] in log,'CUDA log',path)
    env=ast.literal_eval(match[1])
    need(env['uuid']==uid and same(env,ctx['numeric'],ctx['numeric']),'GPU UUID/log',path)
    finished=path.with_suffix('.json')
    data=read(finished) if finished.exists() else None
    if data:
        worker_env(ctx,j,data)
        need(data['stage']==stage and data['environment']==env,'inconsistent worker',path)
    if stage!='formal':need(data,'missing worker result',path)
    if stage=='structure':return data
    need('harness ready' in log,'harness start',path)
    slots=egl[row['pid']]
    need(set(slots)==set(range(4)),'EGL slots',path)
    for slot,(head,body) in slots.items():
        need(head['uuid']==uid and head['index']==d['index'] and head['egl']==d['index'] and
             head['cores']==[d['cores'][1+slot]],'EGL binding',path,slot)
        harness=ctx['env']['harness']
        need(head['python']==ctx['env']['executable'] and head['commit']==harness['commit'] and
             head['imports'][:2]==[harness['root']+'/src/vla_eval/benchmarks/'+s for s in ('base.py','libero/benchmark.py')] and
             head['imports'][-1]==str(ROOT/'src/adapter/harness.py'),'harness',path,slot)
        need(set(expected)<=body.keys(),'EGL evidence gap',path,slot)
        for w,z in body.items():
            need(w in range(j,500,7) and z['gl_uuid']==uid and valid(z['r08_flat_hash']) and
                 set(z['state'])=={'physics','model','task','controllers','rng'} and
                 all(valid(v) for v in z['state'].values()),'GL UUID or state',path,w)
        if data:need(set(expected)==set(body),'extra reset',path,slot)
        if stage=='formal':
            states=ctx['states']
        else:
            states={r['wave']*4+r['slot']:r['stabilized_state_hash'] for r in data['evidence']}
        for w in expected:
            need(state_hash(body[w]['state'])==states[w*4+slot],'EGL state',path,w,slot)
    return data

def g3(ctx,index):
    gate=read(ctx['ck']/'gates.json');d=read(ctx['ck']/'determinism.json')
    need(all(gate[f'G{j}']=='PASS' for j in range(4)) and gate['signature']==ctx['signature']==d['signature'],'gate signatures')
    trial=P(gate['trial'])
    need(trial.name==ctx['i'] and str(trial)==d['trial'] and read(trial/'determinism.json')==d,'G3 trial')
    for path,row in index[0].items():
        if trial in path.parents and row['stage'] in ('pass1','pass2','structure','formal'):
            need(ctx['start']<=datetime.datetime.fromisoformat(row['ts']).timestamp()<=ctx['deadline'],'gate timebox',path)
    need(d['workers']==7 and d['episodes']==112 and d['mismatches']==0 and not d['differences'],'G3 denominator')
    s=read(ctx['ck']/'structure.json')
    matches=[]
    for path,rec in index[0].items():
        if rec['stage']=='structure' and path.with_suffix('.json').exists():
            js=read(path.with_suffix('.json'))
            if js=={k:v for k,v in s.items() if k not in ('signature','historical_input')}:matches.append(path)
    need(matches,'structure job link')
    worker(ctx,index,matches[-1],'structure',s['worker'],[])
    evidence=[];padwaves=0;workers={}
    for j in range(7):
        waves=[next(r['wave'] for r in ctx['plan'] if r['worker']==j and r['suite']==suite) for suite in SUITES]
        recovered=trial/f'recovery-{j}'
        need(read(recovered/'signature.json')==ctx['signature'] and len(list(recovered.glob('wave-*.json')))==4,'G3 recovery count',j)
        expected=[];digests={}
        for w in waves:
            commit=verify_wave(ctx,recovered,w)
            expected.extend(outcome(r) for r in commit['body']['results'])
            digests[str(w)]=commit['sha256']
            padwaves+=int(any(a['padding']>0 for a in commit['body']['batches']))
        cursor={str(waves[0]):digests[str(waves[0])]}
        workers[j]=[]
        for stage in ('pass1','pass2'):
            path=trial/stage/f'worker-{j}.job'
            data=worker(ctx,index,path,stage,j,waves)
            need(data['evidence']==expected,'G3 evidence mismatch',stage,j)
            need((data['prior'],data['recovered'])==(({},cursor) if stage=='pass1' else (cursor,digests)),'G3 cursor mismatch',stage,j)
            workers[j].append(index[0][path]['pid'])
        evidence.extend(expected)
    keys=[[r['wave'],r['slot']] for r in evidence]
    old=read(B/'checks'/ctx['base']/'determinism.json')
    need(keys==old['keys']==d['keys'] and d['first']==d['second']==h(evidence),'G3 replay')
    if ctx['i']=='D3' and P('D3_supplement/frozen.json').is_file():
        x=read('checks/D3/cross_window.json')
        need(x['passed'] and x['episodes']==112 and x['old_sha']==x['new_sha']==d['first'],'G3 cross-window')
        need(x['original_pass1']==read('D3_supplement/first_window/STATUS.json')['session'],'G3 original session')
        for session in (x['original_pass1'],x['supplement_pass1']):
            previous=[r for j in range(7) for r in read(P(session,'D3','pass1',f'worker-{j}.json'))['evidence']]
            need(previous==evidence,'G3 session evidence',session)
    need(d['padding_waves']==padwaves>0,'G3 mixed slots')
    return evidence,dict(episodes=len(keys),workers=7,pids=workers,mismatches=0,padding_waves=padwaves,hash=d['first'],trial=str(trial))

def formal_workers(ctx,index,digests):
    records,egl=index
    selected={};interrupted=[];claims=defaultdict(list);finished=set()
    for path,row in records.items():
        if row['stage']!='formal':continue
        j=row['worker']
        job=read(path)
        candidates=job['todo']
        need(candidates==sorted(set(candidates)) and all(w in range(j,500,7) for w in candidates),'formal shard',path)
        out=path.with_suffix('.json')
        logfile=path.with_suffix('.log')
        log=logfile.read_text(errors='replace') if logfile.exists() else ''
        emitted=[int(w) for w in re.findall('committed '+ctx['i']+r' (\d+) ',log)]
        if out.exists():
            data=read(out)
            need(data['commits']=={str(w):digests[w] for w in candidates},'commit list',path)
            need(emitted==candidates,'commit logs',path,len(emitted),len(candidates))
            finished.add(path)
        else:
            interrupted.append(dict(pid=row['pid'],job=str(path),announced=len(emitted)))
            need(emitted==candidates[:len(emitted)],'partial log',path)
        for w in candidates:claims[w].append((path,w in emitted))
    need(set(claims)==set(range(500)),'job coverage')
    no_clock=[];without_print=[];bypath=defaultdict(list)
    for w in range(500):
        choices=claims[w]
        printed=[path for path,ok in choices if ok]
        need(len(printed)<=1,'duplicate commit log',w)
        # Recovery reconstructs every known wave before launch. The last job whose
        # todo contains it is the owner, including crashes just after atomic install.
        owner=choices[-1][0]
        need(not printed or owner==printed[0],'reissued committed wave',w)
        if not printed:
            need(owner not in finished,'missing log for completed worker',owner,w)
            without_print.append(w)
        clk=P('checkpoints')/ctx['i']/f'clock-{w:04d}.json'
        if clk.exists():
            clock=read(clk)
            need((clock['wave'],clock['worker'],clock['hash'])==(w,w%7,digests[w]),'commit clock',w)
            launched=datetime.datetime.fromisoformat(records[owner]['ts']).timestamp()
            need(ctx['start']<=launched<=clock['started']<=clock['ended']<=ctx['deadline'],'clock bounds',w)
        else:
            need(not printed,'missing committed wave clock',w)
            no_clock.append(w)
        bypath[owner].append(w)
    for path,waves in bypath.items():
        row=records[path]
        worker(ctx,index,path,'formal',row['worker'],waves)
        selected[str(row['pid'])]=dict(worker=row['worker'],uuid=row['uuid'],waves=len(waves),job=str(path))
    need(sum(d['waves'] for d in selected.values())==500,'formal EGL')
    return dict(formal=selected,formal_slot_waves=2000,g3_slot_waves=224,interrupted=interrupted,
                missing_clock_on_interruption=no_clock,missing_final_print=without_print,
                worker_index='logs/workers.jsonl',renderer_index='checks/egl')

def formal(ctx):
    i=ctx['i']
    dst=P('checkpoints')/i
    sig=ctx['signature']
    need(read(dst/'signature.json')==sig,'formal signature')
    need(len(list(dst.glob('wave-*.json')))==500 and len(list(dst.glob('seen-*.json')))==2000,'formal coverage')
    fp=P('results')/i/'episodes.jsonl'
    audit=read(ctx['ck']/'formal.json')
    rows=[];commits=[];count=0;pad=0;digestor=hashlib.sha256()
    with fp.open('rb') as f:
        for w in range(500):
            commit=verify_wave(ctx,dst,w)
            commits.append(commit['sha256'])
            batches=commit['body']['batches']
            count+=len(batches);pad+=sum(z['padding'] for z in batches)
            for r in commit['body']['results']:
                raw=f.readline()
                need(raw==enc(dict(r,signature=sig,commit_hash=commit['sha256']))+b'\n','raw vs commit',w,r['slot'])
                digestor.update(raw)
                rows.append(r)
        need(not f.read(1),'duplicate/trailing episode')
    need(audit['rows']==len(rows)==2000 and audit['hash']==digestor.hexdigest(),'raw count/hash')
    need(audit['batches']==count and audit['pad']==pad and sum(r['requests'] for r in rows)+pad==count*4,'request coverage')
    ctx['states']=[r['stabilized_state_hash'] for r in rows]
    return rows,commits,audit

def cross(ctx,rows):
    result={}
    for i in IDS:
        if i==ctx['i']:continue
        ck=P('checks')/i/'formal.json'
        if not ck.exists():continue
        raw=P('results')/i/'episodes.jsonl'
        info=read(ck)
        need(info['rows']==2000 and digest(raw)==info['hash'],'other group hash',i)
        def other():
            for j,r in enumerate(lines(raw)):
                need(r['id']==i and r['protocol_hash']==ctx['signature']['protocol'] and
                     same(r,ctx['plan'][j],ctx['plan'][j]),'other group plan',i,j)
                yield r
        result[i]=compare(rows,other())
    return result

def history(ctx,rows,audit):
    ref=ctx['history']['groups'][ctx['base']]
    src=B/ref['file']
    need(digest(src)==ref['sha256'],'historical raw changed')
    hist=list(lines(src))
    fields=['stabilized_state_hash','first_frame_hash']
    same_seed=ctx['spec']['noise_seed']==42
    if same_seed:fields+=['planning_hashes','actions_hash','steps','terminal','success']
    expected=[]
    for j,(x,y) in enumerate(zip(rows,hist,strict=True)):
        need(y['id']==ctx['base'] and y['signature']==ref['signature'] and y['protocol_hash']==ctx['signature']['protocol']
            and same(y,ctx['plan'][j],ctx['plan'][j]),'historical assignment',j)
        diff=[key for key in fields if x[key]!=y[key]]
        if diff:expected.append(dict(wave=j//4,slot=j%4,fields=diff))
    need(expected==audit['differences'],'differences log')
    result=compare(rows,hist)
    result.update(control=ctx['base'],same_noise_seed=same_seed,formal_field_mismatch_episodes=len(expected),
                  success=sum(y['success'] for y in hist),
                  current_only=sum(x['success'] and not y['success'] for x,y in zip(rows,hist)),
                  history_only=sum(y['success'] and not x['success'] for x,y in zip(rows,hist)))
    return result

def check(i):
    """Require a completed formal group. Do not update checkpoints, status, or controls."""
    ctx=prepare(i)
    tested=structure(ctx)
    link=proof_index(ctx)
    evidence,replay=g3(ctx,link)
    rows,commits,report=formal(ctx)
    egl=formal_workers(ctx,link,commits)
    if i=='D3' and P('checks/D3/interruption_0752.json').exists():
        early=read('checks/D3/interruption_0752.json')
        need(early['prior_signature']==ctx['signature'] and early['prior_g3']['first']==replay['hash'],'resume D3 gate')
        for file,hh in {**early['committed'],**early['uncommitted']}.items():
            need(digest(P('checkpoints/D3')/file)==hh,'prior evidence changed',file)
        replay['recovery']=dict(original_wave_files=sorted(early['committed']),unchanged_replayed_slots=sorted(early['uncommitted']),mismatches=0)
    subset=[rows[4*r['wave']+r['slot']] for r in evidence]
    replay['vs_formal']=compare(evidence,subset)
    hist=history(ctx,rows,report)
    peers=cross(ctx,rows)
    pairing=all(r['differences'][f]==0 for r in [hist,*peers.values()] for f in ('stabilized_state_hash','first_frame_hash'))
    matched=hist['formal_field_mismatch_episodes']==0 if hist['same_noise_seed'] else None
    requests=sum(r['requests'] for r in rows);steps=sum(r['steps'] for r in rows)
    coverage={k:2000 for k in ('stabilized_state_hash','first_frame_hash','first_action_hash','actions_hash','noise_hash','first_plan_hash')}
    coverage.update(command_hashes=steps,planning_hashes=requests,noise_batches=report['batches'])
    return dict(id=i,passed=True,episodes=len(rows),waves=len(commits),steps=steps,requests=requests,
                run_id=ctx['run_id'],earliest_allowed=ctx['start'],gpu_cutoff=ctx['deadline'],
                success=sum(r['success'] for r in rows),by_suite={s:sum(r['success'] for r in rows if r['suite']==s) for s in SUITES},
                batches=report['batches'],padding=report['pad'],sha256=report['hash'],commit_index_hash=h(commits),
                signature=ctx['signature'],trace_hash=ctx['path_hash'],noise=ctx['pin'],noise_seed=ctx['spec']['noise_seed'],
                structure=tested,g3=replay,egl=egl,coverage=coverage,history_sha256=ctx['history']['groups'][ctx['base']]['sha256'],
                historical=hist,cross_group=peers,pairing_ok=pairing,historical_replay_ok=matched,
                scope='Structural validation only. Replay and cross-group comparisons are reported separately. '
                      'First command checked against actual command index 0. No command bytes archived for rehashing. '
                      'B has no historical per-command or episode noise digest.')

