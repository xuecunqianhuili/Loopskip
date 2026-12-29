#!/usr/bin/env python3
"""Read-only audit of the five GR1 routes. --write publishes only the pair table and its certificate.

The R19A reader is history24.run(), with all acceptance and reward checks enabled.
R24 uses only the standard library and does not import producer, scheduler or policy code.
A partial snapshot has 1,200 rows, with missing trials empty. --complete requires all 3,600 new terminals.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import history24

W = Path(__file__).resolve().parents[1]
G = W.parent / 'R19A/v2/gr1_fresh'
T = W.parent / 'R20'
R = W.parent / 'R22'
PAIRED, CERT = W/'results/paired.csv', W/'checks/audit.json'
SIGNATURE = '09d556accd4647c7fe75f64a0f587dc9d1bd0ea989995ef27dd3b20636ed55db'
HARN = 'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
NOISE = '599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba'
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
NEW, ALL = 'SFD', 'PBSFD'
S12 = [0,1,2,21,22,23,24,25,26,27,28,29]
S15 = [0,1,2,3,4,5,21,22,23,24,25,26,27,28,29]
S18 = [0,1,2,3,4,5,6,7,8,21,22,23,24,25,26,27,28,29]
S27 = [0,1,2,*range(6,30)]
S30 = list(range(30))
SLOTS = dict(P=[S12,S30], B=[S15,S27], S=[S15,S30], F=[S12,S27], D=[S18,S30])
CALLS = dict(P=42,B=42,S=45,F=39,D=48)
CORE = dict(P=[5]*6, B=[5]*6, S=[6,6,6,5,5,5], F=[4,4,4,5,5,5], D=[6]*6)
PHYS = [0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
STEPS = ('velocity_0','update_0','velocity_1','update_1')
DIMS = {'action.'+k:[1,12,v] for k,v in dict(left_arm=7,right_arm=7,left_hand=6,right_hand=6,waist=3).items()}
DELTA = ('B-S','F-P','S-P','B-F','D-S','B-P')
FIELD = ('id','cell','trial_index','task','group','pairing_key')
FILES = ('first_positive','source','verified','row','trace','row_sha256','sim_trace',
         'positive_steps','last_positive','plans','steps','calls','hardware','token','graph_id','attempt','restored')
REF = T/'collection/engineering/mother/000-engineering-000.json'

def need(ok,*message):
    if not ok:
        raise ValueError(' '.join(map(str,message)))

def same(got,ref,fields,*context):
    for k in fields.split():
        need(got[k]==ref[k],*context,k,'mismatch',sig(got[k]),sig(ref[k]))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def hashfile(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def sig(d):
    return sha(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode())

def read(p,h=None):
    buf=Path(p).read_bytes()
    need(not h or sha(buf)==h,p,'file digest')
    return json.loads(buf)

def unseal(p,h=None):
    x=read(p)
    need(x['sha256']==sig(x['data']) and (not h or x['sha256']==h),p,'payload digest')
    return x['data']

def atomic(p,buf):
    need(p in (PAIRED,CERT) and p.resolve().is_relative_to(W),p)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        try:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name,p)
            fd=os.open(p.parent,os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(f.name).unlink(missing_ok=True)
    need(p.read_bytes()==buf,p,'readback')

def history(workers):
    rows,buf,summary=history24.run(workers)
    need(summary==read(W/'checks/history.json') and buf==(W/'results/history.jsonl').read_bytes(),
         'R19A history output differs from signed records')
    return rows,summary

def protocol(h):
    x=read(W/'plans/protocol.json',SIGNATURE)
    prior=h['inputs']
    need(x['shared_protocol']==read(prior['protocol']['path'],x['shared_sha256'])
         and x['weight']==prior['weights'] and x['slots']==SLOTS
         and x['shared_sha256']==prior['protocol']['sha256'] and x['reuse']=={'P':'P42','B':'BS2-42'}
         and x['new']==list(NEW) and x['primary']=='B-S' and x['contrasts']==list(DELTA)
         and x['stats']['reps']==20000 and x['stats']['seed']==42
         and not any(x[k] for k in ('selector','gate','budget_head')),'protocol')
    need(read(W/'checks/assets.json')==dict(signature=SIGNATURE,verified=x['assets']),'asset admission')
    need(read(W/'plans/shards.json',x['shards'])==[list(range(i,24,16)) for i in range(16)],'shard plan')
    host=x['harness']
    need(host['commit']==HARN and host['source']=='/home/shared/RoboSIM/vla-evaluation-harness' and
         host['dispatch']=='PredictModelServer.predict' and host['max_batch_size']==1,'harness entry')
    for f,digest in host['sources_sha256'].items():
        need(hashfile(Path(host['source'])/f)==digest,'harness source',f)
    return x

def roots(h):
    fingers={}
    for cell in range(24):
        f=unseal(T/f'plans/sim_fingerprints_v2/{cell:03}-official.json')
        need(f['bind']==dict(worker=hashfile(T/'src/simfinger20.py'),cell=cell,official=h['inputs']['initial_states']['sha256'],
                             seed=0,n=50,split='official') and len(f['items'])==50,'official resets',cell)
        for i,item in enumerate(f['items']):
            need((item['cell'],item['ordinal'],item['seed'])==(cell,i,0),'reset ordinal',cell,i)
            fingers[f'{cell:03}-{i:03}']=item
    return fingers

def path_spec(m):
    physical=[[PHYS[s] for s in row] for row in SLOTS[m]]
    counts=[sum(step.count(i) for step in physical) for i in range(12)]
    need(counts==[2]*3+CORE[m]+[2]*3 and sum(counts)==CALLS[m],m,'slot oracle')
    return dict(route=m,slots=SLOTS[m],depths=list(map(len,SLOTS[m])),physical=physical,core_calls=CORE[m],
                calls=CALLS[m],budget=CALLS[m],execution='cuda_graph')

SPEC={m:path_spec(m) for m in ALL}

def gpu_proof(token,gate,doc):
    f=W/'checks/proofs'/(token+'.json')
    proof=read(f,gate['proof'])
    ref22=read(R/'checks/model-collect.json','c39a33c947ff67020147107d0291476d5f8791e4f9b2d3f98f9b315d32118e0d')
    ref20=read(T/'checks/engineering_ref.json','778efb19199b3c23e9ee3b178ac97ab00b51a66ffee8bbea5a994f4ee7873939')
    pins=proof['pins']
    need(proof['status']=='PASS' and pins['protocol']==SIGNATURE and
         pins['weight']==doc['weight'] and pins['harness']==doc['harness'] and
         pins['paths19']==hashfile(G/'src/paths19.py') and
         all(gate['code'][f'src/{k}24.py']==v for k,v in pins['code'].items()) and
         not any(proof[k] for k in ('selector','gate','budget_head')),token,'proof')
    same(proof,ref22,'visual scene image state noise',token)
    same(proof,ref20,'scene image state noise',token)
    need(proof['noise']['sha256']==NOISE and set(proof['paths'])==set(ALL),token,'path set')
    graphs={}
    for m in ALL:
        x=proof['paths'][m]
        same(x,SPEC[m],' '.join(SPEC[m]),token,m)
        reads=[[[idx,PHYS[idx]] for idx in row] for row in SLOTS[m]]
        need(x['reads']==reads and x['visual_kv_checked'] and x['step2_input']=='update_0' and
             x['schedule']==dict(times=[1000.,500.],deltas=[-.5,-.5]) and len(x['steps'])==4 and
             x['tensors']==dict(zip(STEPS,x['steps'])) and x['output']==x['steps'][3],token,m,'solver')
        out={k:x[k] for k in ('steps','output','command','controls','chunk')}
        graphs[m]=sig(dict(pins=pins,route=m,reads=reads,schedule=x['schedule'],outputs=out))
        need(x['graph_id']==graphs[m],token,m,'graph binding')
        if m!='D':
            idx=dict(P='0',B='1',F='21',S='41')[m]
            same(x,ref22['paths'][idx],'steps output command controls chunk reads',token,m,'R22')
            if m in 'PB':
                same(x,ref20['paths'][idx],'command controls reads output',token,m,'R20')
                need(x['tensors']==ref20['paths'][idx]['R19A'],token,m,'R19A solver')
    need(len(set(graphs.values()))==5 and len(proof['dispatch'])==6,token,'graphs')
    for i,(r,m) in enumerate(zip(proof['dispatch'],'SFDPBS')):
        need((r['route'],r['graph_id'],r['calls'],r['harness_step'],r['episode_id'])==
             (m,graphs[m],CALLS[m],i if i<5 else 0,'engineering' if i<5 else 'reset') and
             r['graph_replays']==r['t5_calls']==r['prefills']==1,token,'switch/reset',i)
    return graphs

def render_gates(doc,ref):
    render={}
    approved={v['uuid']:v for v in doc['shared_protocol']['approved_devices']}
    for path in (W/'checks/render').glob('*.json'):
        x=read(path)
        if x.get('status')!='PASS':
            continue
        dev=approved[x['pins']['uuid']]
        expected=dict(uuid=dev['uuid'],protocol=SIGNATURE,bridge=hashfile(W/'src/bridge24.py'),
                      script=hashfile(W/'src/render24.py'),simulation=hashfile(W/'src/sim24.py'),source=hashfile(REF))
        need(x['pins']==expected and path.name==f"{dev['id']}-{sig(expected)}.json" and
             (x['steps'],x['observations'],x['policy_calls'])==(720,60,0),path,'render gate')
        tr=unseal(W/'results/traces'/(x['trace']+'.json'),x['trace'])
        same(tr,ref,'controls plans poses mode cell trial steps success termination',path,'renderer')
        render[hashfile(path)]=dev
    return render

def text_evidence():
    """Check T5 requests against the server's own log, including the caller and one-use nonce."""
    reference=read(T/'checks/t5-2.json')['proof']
    source=hashfile(G/'src/textserver19.py')
    headers,records={},{}
    for path in sorted((W/'logs').glob('text-*.log')):
        current=None
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    continue
                if line.startswith(b'T5_READY '):
                    header=json.loads(line[9:])
                    token=header['token']
                    need(path.stem==token and header['entry']==source and header['r24']==SIGNATURE and
                         header['B']==1 and header['proof']==reference and header['resident'],path,'T5 header')
                    receipt=read(W/'checks/text'/(token+'.json'))
                    same(header,receipt,'uuid proof token r24 idx resident',path,'T5 admission')
                    current=header['instance']
                    need(current not in headers,path,'duplicate T5 instance')
                    headers[current]=header
                elif line.startswith(b'T5 '):
                    _,ix,pid,nonce,elapsed,prompt,out=line.split()
                    k=current,int(ix)
                    need(current and k not in records,path,'duplicate T5 server request',k)
                    records[k]=(int(pid),nonce.decode(),int(elapsed),prompt.decode(),out.decode())
    return headers,records

def engineering():
    ready=read(W/'checks/ready.json')
    eng=W/'checks/engineering/P/000-engineering-000.json'
    need(ready['status']=='PASS' and not ready['scored'] and ready['signature']==SIGNATURE and
         ready['engineering']==str(eng) and ready['files'][str(eng)]==hashfile(eng) and
         all(hashfile(W/f)==v for f,v in ready['files'].items()),'engineering receipt')
    native=read(W/'checks/native.json')
    source=G/'checks/robocasa_gr1/pilot/native-fast-01'
    pf=unseal(source/'pass.json')
    need(native['status']==pf['status']=='PASS' and native['signature']==SIGNATURE and not pf['scored']
         and hashfile(source/'pass.json')==native['checks'] and native['runs']==pf['runs'],'native receipt')
    for mode in ('native','fast'):
        p=source/(mode+'.json')
        x=unseal(p)
        tr=x['trace']
        row=x['trajectory']
        need(not x['scored'] and hashfile(p)==pf['runs'][mode] and tr['mode']==mode
             and tr['steps']==row['steps']==len(tr['controls'])==720 and len(tr['plans'])==len(row['plans'])==60
             and [v['command'] for v in tr['controls']]==row['commands'] and
             any(float.fromhex(v['reward_hex'])>0 for v in tr['controls'])==tr['success']==row['success'],
             mode,'native rollout')
        if mode=='native':
            ref=x
        else:
            same(tr,ref['trace'],'controls plans poses steps termination success','native/fast')
            for i,pair in enumerate(zip(row['plans'],ref['trajectory']['plans'])):
                same(*pair,'raw_sha256 noise image state action chunk','native/fast',i)
    return eng

def context(rows,h):
    doc=protocol(h)
    old=unseal(REF)
    reference=unseal(T/'collection/traces'/(old['sim_trace']+'.json'),old['sim_trace'])
    render=render_gates(doc,reference)
    gates={}
    for f in (W/'checks/admissions').glob('*.json'):
        gate=read(f)
        if gate.get('status')!='PASS':
            continue
        need(gate['token']==f.stem and gate['signature']==SIGNATURE and gate['pid']>1 and gate['birth']
             and gate['uuid']==render[gate['render']]['uuid'] and gate['device']==render[gate['render']]['id'],
             f,'model admission')
        for path,digest in gate['code'].items():
            need(hashfile(W/path)==digest,f,'code drift',path)
        gates[f.stem]=(hashfile(f),gate,gpu_proof(f.stem,gate,doc))
    layout=unseal(h['inputs']['layout']['path'])
    fingers=roots(h)
    known={}
    for i,r in enumerate(rows):
        ident=r['id']
        fp=fingers[ident]
        need(fp['task']==r['task'] and fp['initial_id']==r['initial_id'] and r['noise']==NOISE and
             fp['rng_sha256']==unseal(r['scene'],r['scene_digest'])['rng_sha256'],ident,'initial reset')
        trial=dict(layout[i],scene_seed=0,**{k:r[k] for k in ('instruction','initial_id','initial_obs')})
        pair=sig(dict(scene=r['scene_digest'],trial={k:trial[k] for k in doc['shared_protocol']['pairing_fields']}))
        need(pair==r['pairing_key'],ident,'R19A pair')
        known[ident]=(fp,r,trial)
    return dict(render=render,gates=gates,old=old,reference=reference,doc=doc,known=known)

def provenance(d):
    k,token,attempt=d['id'],d['token'],d['attempt']
    need(re.fullmatch(r'[a-zA-Z0-9_-]+',attempt) and attempt.startswith(token+'-'), k,'attempt')
    h,g,graphs=CTX['gates'][token]
    need(d['admission']==h and d['producer_pid']==g['pid'] and d['birth']==g['birth'] and
         d['graph_id']==graphs[d['route']] and d['model_device']==CTX['render'][g['render']]
         and d['renderer']==CTX['render'][d['render_receipt']],k,'device or graph admission')
    a=read(W/'control/attempts'/(attempt+'.json'))
    child=read(W/'state/child'/(attempt+'.json'))
    same(d,a,'token attempt route split cell shard signature',k,'dispatch')
    indices=a['indices']
    need(d['trial_index'] in indices and indices==list(range(indices[0],indices[-1]+1))
         and d['shard']==d['cell']%16 and a['renderer']==d['renderer']['id']
         and a['pid']==child['model']==g['pid'] and d['sim_pid']==child['pid']
         and child['renderer']==d['renderer'] and child['args'][-6:]==
         ['gr1',d['task'],'tabletop',str(indices[-1]+1),str(indices[0]),'full'],k,'simulator linkage')
    need(d['episode_id']==attempt+'/'+k and d['episode_s']>0 and d['finished']>=d['started']>=a['started'],
         k,'episode identity or timestamps')

def terminal(job):
    m,k,path=job
    tag=m+' '+k
    raw=path.read_bytes()
    x=json.loads(raw)
    d=x['data']
    need(sig(d)==x['sha256'] and d['signature']==SIGNATURE and d['id']==k and d['route']==m
         and re.fullmatch('[a-f0-9]{64}',d['sim_trace']),tag,'row signature')
    tracefile=W/'results/traces'/(d['sim_trace']+'.json')
    tr=unseal(tracefile,d['sim_trace'])
    controls=tr['controls']
    need(d['steps']==tr['steps']==len(controls)==720 and d['termination']==tr['termination']=='horizon'
         and tr['mode']=='fast' and tr['cell']==d['cell'] and tr['trial']==d['ordinal']==d['trial_index']
         and tr['counts']==dict(real=60,deferred=660) and not any(v['done'] for v in controls[:-1])
         and d['queries']==len(d['plans'])==len(tr['plans'])==60,tag,'native horizon')
    provenance(d)
    if m=='P':
        old=CTX['old']
        need(d['split']=='engineering' and d['scene_digest']==old['scene_digest'] and d['id']==old['id'],
             tag,'engineering identity')
        same(tr,CTX['reference'],'controls plans poses steps success termination',tag,'P reference')
        for i,(p,q) in enumerate(zip(d['plans'],old['plans'])):
            same(p,q,'witness image noise raw_sha256 state action chunk',tag,'P reference',i)
        instruction=old['initial']['instruction']
    else:
        fp,r,trial=CTX['known'][k]
        same(d,r,'cell task trial_index pairing_key scene_digest',tag,'R19A')
        need(d['trial']==trial and d['split']=='official' and tr['plans'][0]==r['frame_sha256'] and
             d['plans'][0]['raw_sha256']==r['initial_obs'],tag,'scene or raw first frame')
        same(d['plans'][0],r,'image state noise',tag,'first model input')
        pose=tr['poses']['0']
        same(pose,fp,'body initial_id layout movable rng_sha256',tag,'reset fingerprint')
        need(pose['initial_id_match'] and pose['rng_match'] and pose['scene_seed_match'],tag,'reset checks')
        instruction=trial['instruction']
    prompt=sha(PROMPT.format(task=instruction).encode())
    rewards=[float.fromhex(c['reward_hex']) for c in controls]
    pos=[i for i,v in enumerate(rewards,1) if v>0]
    first=pos[0] if pos else None
    need(all(map(math.isfinite,rewards)) and d['success'] is tr['success'] is bool(pos)
         and d['first_positive']==first and [c['command'] for c in controls]==d['commands'],tag,'outcome')
    ids=[]
    last,previous=0,0
    calls=0
    for j,p in enumerate(d['plans']):
        same(p,SPEC[m],' '.join(SPEC[m]),tag,j,'path')
        same(p,d,'birth episode_id graph_id',tag,j,'request')
        need(p['harness']==CTX['doc']['harness']['signature'] and p['pid']==d['producer_pid']
             and p['session_id']==d['plans'][0]['session_id'] and p['harness_step']==j and
             p['noise']==NOISE and p['step']==12*j and p['executed']==12 and
             p['seconds']>0 and p['service_s']>0 and p['prepare_text_s']>0 and
             all(p[f]==1 for f in ('B','action_executions','t5_calls','prefills','graph_replays','visual_replays')),
             tag,j,'B1')
        w=p['witness']
        need(w['clock'][0]==12*j and w['remaining']==720-12*j
             and w['prefix_success'] is (first is not None and first<=12*j),tag,j,'clock or prefix reward')
        need(p['state']['shape']==[29] and p['image']['shape']==[3,256,256] and
             p['image']['dtype']=='torch.bfloat16' and p['chunk']['shape']==[32,29] and
             {a:v['shape'] for a,v in p['action'].items()}==DIMS and
             all(q['dtype']=='torch.float32' and re.fullmatch('[0-9a-f]{64}',q['sha256'])
                 for q in [p['state'],p['chunk'],*p['action'].values()]) and
             p['sent_hashes']==d['commands'][j*12:(j+1)*12],tag,j,'continuous control')
        req=p['request_id']
        idx=int(req.rsplit('-',1)[-1])
        need(req==f"{p['pid']}-{p['birth']}-{idx}" and idx>last and p['replay_index']>previous,tag,j,'request ID')
        last,previous=idx,p['replay_index']
        rt=p['remote_text']
        tk=rt['instance'],rt['request_id']
        same(rt,CTX['headers'][tk[0]],'entry pid uuid birth instance',tag,j,'T5')
        need(rt['prompt_sha256']==prompt and rt['encode_s']>0 and
             CTX['texts'][tk]==(p['pid'],rt['nonce'],round(rt['encode_s']*1e9),prompt,rt['output_sha256']),
             tag,j,'T5 log')
        ids.append((req,tk,rt['nonce'],(d['token'],m,p['replay_index'])))
        calls+=sum(len(step) for step in p['slots'])
    need(calls==60*CALLS[m],tag,'total calls')
    detail=dict(success=int(bool(pos)),first_positive=first,source=CTX['doc']['run_id'],verified=True,
                row=str(path),trace=str(tracefile),row_sha256=sha(raw),sim_trace=d['sim_trace'],
                positive_steps=len(pos),last_positive=rewards[-1]>0,plans=len(d['plans']),steps=len(controls),
                calls=calls,hardware=d['model_device']['uuid'],token=d['token'],graph_id=d['graph_id'],
                attempt=d['attempt'],restored=d['restored'])
    return m,k,detail,ids,d['started'],d['finished']

def snapshot(write,complete):
    base=W/'results/rows'
    current={}
    for p in sorted(base.rglob('*.json')):
        q=p.parent.name,p.stem
        need(p.parent.parent==base and q[0] in NEW and len(q[0])==1 and p.stem in CTX['known']
             and not p.is_symlink() and q not in current,'unknown or duplicate formal terminal',p)
        current[q]=p
    if complete:
        need(len(current)==3600,'incomplete formal set',len(current),'of 3600')
    if not write:
        cert=read(CERT)
        need(cert['paired_sha256']==hashfile(PAIRED),'pair table digest')
        if not complete and cert['status']=='PARTIAL':
            # Validate the saved cutoff even if later commits have arrived.
            keys={(m,k) for m in NEW for k in CTX['known'] if k not in set(cert['missing'][m])}
            need(keys<=current.keys(),'archived terminal missing')
            print('Checking published subset. Additional terminals since snapshot:',len(current)-len(keys),flush=True)
            current={q:p for q,p in current.items() if q in keys}
    return [(m,k,current[m,k]) for m in NEW for k in sorted(CTX['known']) if (m,k) in current]

def pair_table(rows):
    identity=('scene','scene_digest','initial_id','initial_obs','reset_sha256','instruction','frame_sha256','noise')
    extras=('processed_image_sha256','processed_state_sha256','five_way_verified')
    fields=[*FIELD,*ALL,*identity,*extras,*[f'{m}_{name}' for m in ALL for name in FILES]]
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for row in rows:
        line={k:row[k] for k in FIELD+identity}
        line.update(five_way_verified=int(all(m in row for m in ALL)),
                    processed_image_sha256=row['image']['sha256'],processed_state_sha256=row['state']['sha256'])
        for m in ALL:
            if m not in row:
                continue
            detail=row[m]
            line[m]=detail['success']
            line.update({f'{m}_{f}':detail.get(f) for f in FILES})
        writer.writerow(line)
    return buf.getvalue().encode()

def contrasts(rows):
    paired=[row for row in rows if all(m in row for m in ALL)]
    records={d:[] for d in (*DELTA,'I')}
    if not paired:
        return dict(n=0,contrasts={},net={},via_S=None,via_F=None,I=None)
    for row in paired:
        v={m:row[m]['success'] for m in ALL}
        d={k:v[k[0]]-v[k[2]] for k in DELTA}
        d['I']=d['B-S']-d['F-P']
        need(d['B-P']==d['S-P']+d['B-S']==d['F-P']+d['B-F'] and d['I']==d['B-F']-d['S-P'],
             row['id'],'per-trial decomposition')
        for k in records:
            records[k].append(d[k])
    net={k:sum(v) for k,v in records.items()}
    via_s=net['S-P']+net['B-S']
    via_f=net['F-P']+net['B-F']
    need(via_s==via_f==net['B-P'] and net['I']==net['B-S']-net['F-P']==net['B-F']-net['S-P'],
         'aggregate decomposition')
    counts={}
    for k in DELTA:
        winners=records[k].count(1)
        losers=records[k].count(-1)
        both=sum(row[k[0]]['success']*row[k[2]]['success'] for row in paired)
        counts[k]=dict(W=winners,L=losers,both=both,neither=len(paired)-winners-losers-both,
                       net=net[k],pp=100*net[k]/len(paired))
    return dict(n=len(paired),net=net,contrasts=counts,via_S=via_s,via_F=via_f,I=net['I'],
                interaction_pp=100*net['I']/len(paired),interaction_histogram=dict(Counter(records['I'])))

def certify(rows,h,jobs,workers,eng):
    ids=[set() for _ in range(4)]
    def register(batch,m,k):
        for keys in batch:
            for i,(seen,v) in enumerate(zip(ids,keys)):
                need(v not in seen,m,k,'duplicate',('request','T5 request','nonce','graph replay')[i],v)
                seen.add(v)
    _,_,engineering_row,batch,_,finish=terminal(('P',eng.stem,eng))
    register(batch,'engineering',eng.stem)
    by_id={row['id']:row for row in rows}
    for r in rows:
        for m in 'PB':
            r[m]['calls']=CALLS[m]*r[m]['plans']
    starts,ends=[],[]
    tokens,attempts,instances=set(),set(),set()
    def collect(items):
        for i,(m,k,detail,batch,start,end) in enumerate(items,1):
            need(m not in by_id[k] and start>=finish,'duplicate or premature',m,k)
            register(batch,m,k)
            tokens.add(detail['token'])
            attempts.add(detail['attempt'])
            instances.update(x[1][0] for x in batch)
            by_id[k][m]=detail
            starts.append(start)
            ends.append(end)
            if i%300==0:
                print('Verified',i,'of',len(jobs),'new episodes',flush=True)
    if workers>1 and jobs:
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool:
            collect(pool.map(terminal,jobs,chunksize=4))
    else:
        collect(map(terminal,jobs))
    counts={m:sum(m in row for row in rows) for m in ALL}
    missing={m:[r['id'] for r in rows if m not in r] for m in NEW}
    def sums(name):
        return {m:sum(row[m][name] for row in rows if m in row) for m in ALL}
    successes=sums('success')
    plans,controls,calls=sums('plans'),sums('steps'),sums('calls')
    for m in ALL:
        need(plans[m]==counts[m]*60 and controls[m]==counts[m]*720 and calls[m]==plans[m]*CALLS[m],
             m,'route totals')
    total=lambda vals:sum(vals[m] for m in NEW)
    new_count=total(counts)
    nrequest=total(plans)
    need(new_count==len(jobs) and all(len(s)-60==nrequest for s in ids),'formal request counts')
    decomposition=contrasts(rows)
    five=decomposition['n']
    need(five==1200-len(set().union(*missing.values())),'common keys')
    if new_count==3600:
        need(five==1200 and nrequest==216000 and total(controls)==2592000 and total(calls)==9504000
             and [calls[m] for m in NEW]==[3240000,2808000,3456000] and
             decomposition['net']['B-P']==25 and decomposition['contrasts']['B-P']['W']==165
             and decomposition['contrasts']['B-P']['L']==140,'final accounting')
    by_task={}
    for c in range(24):
        subset=[r for r in rows if r['cell']==c]
        need(len(subset)==50 and len({r['task'] for r in subset})==1,'task manifest',c)
        by_task[f'{c:03}']=dict(task=subset[0]['task'],group=subset[0]['group'],
            counts={m:sum(m in r for r in subset) for m in ALL},
            successes={m:sum(r[m]['success'] for r in subset if m in r) for m in ALL},
            five_way=sum(all(m in r for m in ALL) for r in subset))
    table=pair_table(rows)
    receipt=dict(status='PASS' if new_count==3600 else 'PARTIAL',run_id=CTX['doc']['run_id'],signature=SIGNATURE,
        history_sha256=hashfile(W/'checks/history.json'),history_index_sha256=h['index_sha256'],
        script_sha256=hashfile(__file__),paired_sha256=sha(table),first_positive_step_base=1,
        new_episodes=new_count,new_plans=nrequest,new_controls=total(controls),new_calls=total(calls),
        counts=counts,successes=successes,plans=plans,controls=controls,calls=calls,five_way=five,
        missing=missing,by_task=by_task,decomposition=decomposition,unique_requests=len(ids[0])-60,
        unique_text_requests=len(ids[1])-60,unique_text_nonces=len(ids[2])-60,unique_graph_replays=len(ids[3])-60,
        unique_pairing_keys=len({r['pairing_key'] for r in rows}),request_ledger_sha256=sig(sorted(ids[0])),
        engineering_excluded=engineering_row,first_start=min(starts,default=None),last_finish=max(ends,default=None),
        model_admissions={t:CTX['gates'][t][0] for t in sorted(tokens)},attempts=len(attempts),
        text_instances=sorted(instances),restored={m:[r['id'] for r in rows if m in r and r[m]['restored']] for m in NEW},
        positive_before_zero_final={m:sum(r[m]['success'] and not r[m]['last_positive'] for r in rows if m in r)
                                    for m in ALL})
    return table,receipt

def main():
    global CTX
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Atomically publish the verified current snapshot')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--complete',action='store_true',help='Require 3,600 new episodes and 1,200 matched keys')
    args=parser.parse_args()
    need(args.workers>0,'positive worker count')
    rows,h=history(args.workers)
    CTX=context(rows,h)
    jobs=snapshot(args.write,args.complete)
    eng=engineering()
    CTX['headers'],CTX['texts']=text_evidence()
    table,summary=certify(rows,h,jobs,args.workers,eng)
    if args.complete:
        need(summary['status']=='PASS','incomplete evaluation')
    data=(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n').encode()
    if args.write:
        atomic(PAIRED,table)
        atomic(CERT,data)
    need(PAIRED.read_bytes()==table and CERT.read_bytes()==data,'published audit differs from original receipts')
    print(json.dumps({k:summary[k] for k in ('status','new_episodes','five_way','counts','successes','new_calls',
          'unique_requests','unique_text_requests','decomposition','paired_sha256')},sort_keys=True))

if __name__=='__main__':
    main()
