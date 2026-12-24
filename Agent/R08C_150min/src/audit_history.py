"""R08-C historical evidence check. Offline stdlib only, no loading B modules or model assets."""
from collections import Counter
from pathlib import Path
from itertools import product
import hashlib, json, os
C=Path(__file__).resolve().parents[1]
B=C.parent/'R08B_32x10'
SUITES=('spatial','object','goal','long')
NATIVE=('libero_spatial','libero_object','libero_goal','libero_10')
KEYS=list(product(SUITES,range(10),range(50)))
LOCK={'E':'1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8',
      'stats':'d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'}
def require(ok,*detail):
    if not ok:raise ValueError(detail)
def source(rel):
    f=(B/rel).resolve(strict=True)
    require(f.is_relative_to(B) and f.is_file() and f.stat().st_size<32*2**20,rel)
    return f
def objects(kv):
    row=dict(kv);require(len(row)==len(kv),'duplicate JSON key')
    return row
def read(rel):return json.loads(source(rel).read_bytes(),object_pairs_hook=objects)
def lines(rel):
    with source(rel).open('rb') as f:return [json.loads(line,object_pairs_hook=objects) for line in f]
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(rel):return sha(source(rel).read_bytes())
def h(x):return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
def valid(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def output(rel,row):
    data=json.dumps(row,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()+b'\n'
    p=C/rel
    if p.exists():
        require(p.read_bytes()==data,'changed evidence',rel)
    else:
        with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
def pair(d0,d1,lo,hi):
    x=d0[lo:hi];y=d1[lo:hi]
    u=sum(r['success'] for r in x);v=sum(r['success'] for r in y)
    c=Counter((a['success'],b['success']) for a,b in zip(x,y,strict=True))
    result=dict(n=len(x),A0=u,A1=v,both_success=c[True,True],both_failure=c[False,False],
                A0_only=c[True,False],A1_only=c[False,True])
    require(u-v==result['A0_only']-result['A1_only'],'direction')
    return result
def gate(i,sig,trace,raw,topo,numeric):
    ck='checks/'+i+'/'
    gates=read(ck+'gates.json');g=read(ck+'determinism.json');s=read(ck+'structure.json')
    require(gates['signature']==g['signature']==s['signature']==sig and all(gates[f'G{k}']=='PASS' for k in range(4)),i,'gate')
    require(all(s['environment'][k]==v for k,v in numeric.items()),i,'numeric')
    hooks=[['v',n,4] for n in trace['vision']]+[['a',n,4] for step in trace['steps'] for n in step['action']]
    noise=set()
    for a in s['examples']:
        require(a['trace']==trace and a['hook']==hooks and a['time']==[1000,500] and a['dt']==[-.5,-.5] and a['d']==[.5,.5],i,'trace')
        for x,y,err in list(a['reference'].values())+[a['repeat'],a['command']]:
            require(valid(x) and x==y and err==0,i,'equivalence')
        noise.add(a['reference']['noise'][0])
    require(len(noise)==1 and len(s['examples'])==3,i,'G1 noise')
    trial=g['trial']
    require(trial==gates['trial'] and read(trial+'/determinism.json')==g,i,'G3 path')
    require(g['episodes']==112 and g['workers']==7 and g['mismatches']==0 and not g['differences'],i,'G3')
    passes=[]
    for stage in ('pass1','pass2'):
        evidence=[]
        for j,t in enumerate(topo):
            a=read(f'{trial}/{stage}/worker-{j}.json')
            require(a['id']==i and a['worker']==j and a['stage']==stage and a['environment']['uuid']==t['uuid'],i,stage,j)
            require(all(a['environment'][k]==v for k,v in numeric.items()),i,'backend')
            require(len(a['prior'])==(0 if stage=='pass1' else 1) and len(a['recovered'])==(1 if stage=='pass1' else 4),i,'restart')
            require(len(a['evidence'])==16 and {(r['suite'],r['slot']) for r in a['evidence']}==set(product(SUITES,range(4))),i,'G3 coverage')
            for r in a['evidence']:
                old=raw[r['wave']*4+r['slot']]
                require(old['worker']==j and all(old[k]==v for k,v in r.items()),i,'G3 vs formal',r['wave'],r['slot'])
            evidence.extend(a['evidence'])
        passes.append(evidence)
    require(passes[0]==passes[1] and g['first']==g['second']==h(passes[0]),i,'G3 repeat')
    require([[r['wave'],r['slot']] for r in passes[0]]==g['keys'],i,'G3 keys')
    return dict(gates={k:gates[k] for k in ('G0','G1','G2','G3')},evidence_sha256={k:digest(ck+k+'.json') for k in ('structure','determinism','gates')},
                noise_B4_G1=next(iter(noise)),G1_examples=len(s['examples']),G3_trial=trial,G3_episodes=len(passes[0]),G3_workers=len(topo),
                G3_replay_mismatches=0,G3_formal_mismatches=0,G3_sha256=h(passes[0]))
def examine(i,common,assets,env,topo,plan,protocol,matrix,archive,tensors):
    ka=4 if i=='A0' else 2
    spec=dict(id=i,vision='E',action='E',kv=4,n=2,d=.5,ka=[ka,ka],read=[list(range(5-ka,5))]*2,vision_blocks=30,action_blocks=12+12*ka)
    require([x for x in matrix['queue'] if x['id']==i]==[spec],i,'matrix')
    weight=read('weights/'+i+'.json')
    require(weight['spec']==spec and weight['roles']==dict(vision='E',action='E',step_condition='E',proprio='E',vae='VAE'),i,'weight roles')
    require(weight['tables']['E']['sha256']==digest('weights/E.tensors.jsonl') and weight['tables']['E']['tensors']==len(tensors),i,'table')
    require(weight['text_cache_sha256']==env['text_cache_sha256'],i,'cache')
    for k in ('E','stats','VAE','text'):
        f=weight['sources'][k]
        require(f['sha256']==assets[k] and all(assets['files'][k][field]==val for field,val in f.items()),i,k,'asset')
    path=lambda k:[0,1,2]+[3,4,5,6,7,8]*k+[9,10,11]
    step=dict(action=path(ka),vision=path(ka),slots=[0,1,2]+list(range(27-6*ka,30)))
    trace=dict(vision=path(4),steps=[step]*2)
    require(trace==weight['trace']==read('plans/expected_paths.json')[i],i,'trace plan')
    sig=dict(common,id=i,weights=h(weight),config=h(spec))
    base=f'checkpoints/{i}/'
    require(read(base+'signature.json')==sig,i,'signature')
    fp=f'results/{i}/episodes.jsonl'
    raw=lines(fp);raw_hash=digest(fp)
    require(raw_hash==archive['raw_sha256'][i],i,'historical validation digest')
    require(len(raw)==2000 and len(list((B/base).glob('wave-*.json')))==500,i,'size')
    counts=Counter();commits=[];nb=0;npad=0
    fields=['stabilized_state_hash','first_frame_hash','actions_hash','commit_hash','protocol_hash']
    for w in range(500):
        commit=read(base+f'wave-{w:04d}.json');b=commit['body'];wave=b['results'];times=b['batches']
        require(commit['sha256']==h(b) and b['signature']==sig and b['wave']==w and len(wave)==4,i,w,'commit')
        require([h(r) for r in wave]==b['slot_hashes'],i,w,'slot hash')
        commits.append(commit['sha256'])
        for slot,r in enumerate(wave):
            j=w*4+slot;combined=raw[j]
            require(h(combined)==h(dict(r,signature=sig,commit_hash=commit['sha256'])),i,j,'raw')
            require(all(r[k]==v for k,v in plan[j].items()) and r['id']==i and r['protocol_hash']==sig['protocol'],i,j,'assignment')
            need_steps=700 if j>=1500 else 400
            require(type(r['success']) is bool and r['terminal']==('success' if r['success'] else 'timeout'),i,j,'terminal')
            require(0<r['steps']<=need_steps and (r['success'] or r['steps']==need_steps),i,j,'steps')
            q=(r['steps']+9)//10
            require(q==r['requests']==len(r['planning_hashes']) and r['batches']==[4]*q,i,j,'request')
            for k in fields:counts[k]+=int(valid(combined.get(k)))
            counts['first_plan']+=int(valid(r['planning_hashes'][0]))
            counts['all_plans']+=int(all(valid(v) for v in r['planning_hashes']))
            counts['noise_hash']+=int(any('noise' in k for k in combined))
            counts['planning_hashes']+=sum(valid(v) for v in r['planning_hashes'])
            counts['requests']+=q
        require(len(times)==max(r['requests'] for r in wave),i,w,'request length')
        for j,t in enumerate(times):
            active=[r['requests']>j for r in wave]
            require(t['size']==4 and t['active']==active and t['padding']==4-sum(active),i,w,'mask')
            require(t['measured_shapes']['vision']==4 and t['measured_shapes']['action']==[4,4] and t['trace_hash']==h(trace),i,w,'shapes')
            require(not any('noise' in k for k in t),i,w,'check available noise data')
            nb+=1;npad+=t['padding']
    require(all(counts[k]==2000 for k in fields+['first_plan','all_plans']) and counts['requests']==counts['planning_hashes']==4*nb-npad,i,'coverage')
    evidence=gate(i,sig,trace,raw,topo,protocol['numeric'])
    meta=dict(file=fp,sha256=raw_hash,signature=sig,spec=spec,roles=weight['roles'],trace_hash=h(trace),wave_commit_index_hash=h(commits),
              gates=evidence,waves=500,episodes=len(raw),success=sum(r['success'] for r in raw),batches=nb,padding=npad,
              hash_coverage={k:dict(available=v,denominator=counts['requests'] if k in ('planning_hashes','requests') else 2000) for k,v in counts.items()},
              by_suite={s:dict(episodes=sum(r['suite']==s for r in raw),success=sum(r['success'] and r['suite']==s for r in raw)) for s in SUITES})
    return raw,meta

def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only')
    plan=lines('plans/episodes.jsonl');protocol=read('plans/protocol.json');matrix=read('plans/matrix.json')
    topo=read('plans/topology.json');assets=read('plans/assets.json');code=read('plans/code.json')
    archive=read('checks/b4_validation.json');env=protocol['environment']
    require(len(plan)==2000 and len(topo)==7 and topo==protocol['devices'],'topology')
    require({x['index'] for x in topo}==set(range(1,8)) and len({x['uuid'] for x in topo})==7,'UUID')
    require(all(digest(f)==v for f,v in code.items()) and all(code[f]==v for f,v in protocol['environment_code'].items()),'code hashes')
    require(all(assets['environment'][k]==v for k,v in env.items()),'environment')
    require(env['harness']['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8' and not env['harness']['changes'],'harness')
    require(all(assets[k]==v for k,v in {**LOCK,**protocol['constants']}.items()) and assets['stats']==LOCK['stats'],'asset hashes')
    spec=protocol['spec']
    require(spec['horizon']==matrix['H']==32 and spec['execute']==matrix['E']==10 and spec['seed']==42 and spec['settle_steps']==30,'protocol')
    require(spec['control_budgets']==[400,400,400,700] and spec['batching']['size']==4 and spec['batching']['waves']==500,'batch')
    noise=spec['rng']['noise']
    require(noise['device']=='cpu' and noise['dtype']=='float32' and noise['seed']==42 and noise['shape']==[1,32,7],'noise')
    tasks={(r['suite'],r['task_id']):r for r in env['tasks']}
    require(len(tasks)==len(env['tasks'])==40,'tasks')
    for j,r in enumerate(plan):
        suite,tid,init=KEYS[j];t=tasks[NATIVE[j//500],tid]
        require((r['suite'],r['task_id'],r['init_state'])==KEYS[j] and r['task_name']==t['name'] and all(valid(z) for z in (t['bddl_sha256'],t['init_sha256'],t['cache']['sha256'])),j,'task')
        w=(j//4)%7
        require(divmod(j,4)==(r['wave'],r['slot']) and r['worker']==w==topo[w]['worker'] and r['egl']==r['uuid']==topo[w]['uuid']==topo[w]['egl_uuid'],j,'slot')
    common=dict(code=h(code),plan=h(plan),protocol=h(protocol),topology=h(topo))
    require(archive['passed'] and all(archive[k]==v for k,v in common.items()),'B4 check cross reference')
    tensors=lines('weights/E.tensors.jsonl')
    require(all(t['result']=='strict_exact' and all(t[k]==t['loaded'][k] for k in ('shape','dtype','sha256')) and t['used']==(t['role']!='parent_action') for t in tensors),'tensor rows')
    data={};meta={}
    for i in ['A0','A1']:
        data[i],meta[i]=examine(i,common,assets,env,topo,plan,protocol,matrix,archive,tensors)
    x,y=data['A0'],data['A1']
    require(meta['A0']['gates']['noise_B4_G1']==meta['A1']['gates']['noise_B4_G1'],'gate noise')
    matched={k:sum(r[k]==s[k] for r,s in zip(x,y)) for k in ('stabilized_state_hash','first_frame_hash','task_name','uuid','worker','wave','slot','protocol_hash')}
    require(set(matched.values())=={2000},'pairing')
    stats={'all':pair(x,y,0,2000),**{s:pair(x,y,j*500,(j+1)*500) for j,s in enumerate(SUITES)}}
    require(stats['all']==dict(n=2000,A0=1933,A1=1933,both_success=1894,both_failure=28,A0_only=39,A1_only=39),'historical reference mismatch',stats)
    sources={k:assets['files'][k] for k in ['E','stats','VAE','text']}
    frozen=dict(root=str(B),ids={'slow':'A0','fast':'A1'},signatures=common,
        source_sha256={p:digest(p) for p in ['plans/matrix.json','plans/assets.json','plans/code.json','plans/episodes.jsonl','plans/topology.json','plans/protocol.json','checks/b4_validation.json','weights/E.tensors.jsonl','weights/A0.json','weights/A1.json']},
        code_files=code,sources=sources,text_cache_sha256=env['text_cache_sha256'],task_manifest_hash=h(env['tasks']),task_count=40,
        topology=topo,backend=protocol['backend'],numeric=protocol['numeric'],spec=spec,
        environment={k:env[k] for k in ('python','system','executable','harness','upstream','versions')},
        environment_hash=h(env),environment_imports_hash=h(env['imports']),environment_sources_hash=h(env['sources']),
        noise_B4_G1=meta['A0']['gates']['noise_B4_G1'],noise_hash_rule='src/policy.py th: SHA256(str((str(dtype),list(shape))).encode() + contiguous raw bytes), torch.float32 [4,32,7]',
        noise_sources=['src/proof.py:18-20','src/waves.py:36-40','src/policy.py:160'],groups=meta)
    report=dict(status='PASS',passed=True,scope='Historical records only. No current-runtime equivalence test or asset byte rehash.',history_hash=h(frozen),
                pairs=stats,matched_keys=matched,groups=meta,episode_files=2,episodes=4000,waves=1000,duplicates=0,missing=0,
                checked_code_files=len(code),checked_tensor_rows=len(tensors),roles=Counter(t['role'] for t in tensors),source_sha256={k:v['sha256'] for k,v in sources.items()},
                historical_asset_manifests_match=True,large_asset_bytes_rehashed=False,noise_per_request_available=False,
                limitations=['历史逐局文件及正式波次未保存独立噪声哈希。已核验两组 G1 的 B4 噪声哈希、固定种子和调用源码，不能代替逐请求噪声比对。',
                             '历史环境指纹来自锁定清单。未加载模型、读取权重文件或扫描数据集，当前资产及环境由独立预检验证。'])
    output('plans/history.json',frozen)
    output('checks/history.json',report)
    print(json.dumps(stats));print(json.dumps({i:r['hash_coverage'] for i,r in meta.items()}))
if __name__=='__main__':main()
