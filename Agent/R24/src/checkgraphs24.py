"""Read-only independent R24 admission, graph dispatch and one-use T5 log reconciliation.

python -B src/checkgraphs24.py [--complete] > checks/graphaudit.json
Reads a snapshot of committed rows only. Engineering request counts are kept separate.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

W = Path(__file__).resolve().parents[1]
G = W.parent/'R19A/v2/gr1_fresh'
R20 = W.parent/'R20/checks/engineering_ref.json'
R22 = W.parent/'R22/checks/model-collect.json'
A = W/'checks/admissions'
PROTOCOL = W/'plans/protocol.json'
NOISE = '599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba'
NAMES = ['velocity_0','update_0','velocity_1','update_1']


def check(condition, *info):
    if not condition:
        raise ValueError(info)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sig(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()


def signed(path):
    rec = read(path)
    check(rec['sha256'] == sig(rec['data']), 'original digest', str(path))
    return rec['data']


def subset(src, names):
    return {k:src[k] for k in names.split()}


def spec(route):
    early = {'P':0,'B':3,'S':3,'F':0,'D':6}[route]
    full = list(range(30))
    rows = [full[:3+early]+full[-9:], full[:3]+full[6:] if route in 'BF' else full]
    physical = [[s if s < 3 else 3+(s-3)%6 if s <= 26 else s-18 for s in row] for row in rows]
    reads = [[[s,p] for s,p in zip(row,b)] for row,b in zip(rows,physical)]
    counts = [sum(x.count(i) for x in physical) for i in range(12)]
    check(counts[3:9] == dict(P=[5]*6,B=[5]*6,S=[6]*3+[5]*3,F=[4]*3+[5]*3,D=[6]*6)[route],
          'core block counts',route)
    return dict(slots=rows, physical=physical, reads=reads, counts=counts, calls=sum(counts),
                budget=sum(counts), core_calls=counts[3:9], depths=list(map(len,rows)))


def proof(token, protocol, signature, r20, r22):
    gatefile = A/(token+'.json')
    gate = read(gatefile)
    f = W/'checks/proofs'/(token+'.json')
    doc = read(f)
    pins = doc['pins']
    check(gate['token']==token and doc['status']==gate['status']=='PASS' and gate['proof']==sha(f)
          and pins['protocol']==gate['signature']==signature and gate['birth'] and gate['pid']>1,
          'model admission',token)
    check(pins['harness']==protocol['harness'] and pins['weight']==protocol['weight']
          and all(doc[k] is False for k in ('selector','gate','budget_head')), 'policy signature',token)
    for module in ('engine','paths','service'):
        path = 'src/'+module+'24.py'
        check(pins['code'][module]==gate['code'][path]==sha(W/path), 'model code',token,module)
    check(pins['R20_engineering']==sha(R20)=='778efb19199b3c23e9ee3b178ac97ab00b51a66ffee8bbea5a994f4ee7873939'
          and pins['R22_engineering']==sha(R22)=='c39a33c947ff67020147107d0291476d5f8791e4f9b2d3f98f9b315d32118e0d'
          and pins['paths19']==sha(G/'src/paths19.py')
          and pins['elastic']==sha(W.parents[1]/'third_git/LoopedWAM/src/loopedwam/models/elastic.py'),
          'references',token)
    for k in ('scene','image','state','noise'):
        check(doc[k]==r20[k]==r22[k], 'engineering observation', token, k)
    check(doc['visual']==r22['visual'] and doc['noise']['sha256']==NOISE,
          'engineering prefill and noise',token)
    paths = doc['paths']
    check(set(paths)==set('PBSFD'), 'five path engineering table', token)
    for route, value in paths.items():
        for k,v in spec(route).items():
            check(value[k]==v, 'graph', token, route, k)
        check(value['slots']==protocol['slots'][route] and value['schedule']==dict(times=[1000,500],deltas=[-.5,-.5])
              and value['visual_kv_checked'] is True and value['step2_input']=='update_0'
              and value['execution']=='cuda_graph', 'solver and cache', token, route)
        outputs = subset(value, 'steps output command controls chunk')
        check(value['tensors']==dict(zip(NAMES,value['steps'])) and len(value['steps'])==4 and
              value['steps'][-1]==value['output'] and value['controls']['shape']==[12,29] and
              value['chunk']['shape']==[32,29], 'solver output', token, route)
        graph = sig(dict(pins=pins, route=route, reads=value['reads'], schedule=value['schedule'], outputs=outputs))
        check(value['graph_id']==graph, 'graph digest', token, route)
        code = {'P':'0','B':'1','S':'41','F':'21','D':None}[route]
        check(code==value['R22_reference'], 'reference id',route)
        if code is not None:
            archived = r22['paths'][code]
            for k in [*outputs,'reads']:
                check(value[k]==archived[k], 'R22 engineering',token,route,k)
        if route in 'PB':
            ref = r20['paths'][code]
            check(ref['R19A']==value['tensors'], 'R19A steps on R20 engineering',token,route)
            for k in ('reads','output','command','controls'):
                check(ref[k]==value[k], 'R20 engineering',token,route,k)
    check(len(doc['dispatch'])==6,'dispatch length',token)
    for i,(r,test) in enumerate(zip('SFDPBS',doc['dispatch'])):
        check(test['route']==r and test['graph_id']==paths[r]['graph_id'] and test['calls']==paths[r]['calls']
              and test['harness_step']==i%5 and test['episode_id']==('reset' if i==5 else 'engineering')
              and test['prefills']==test['graph_replays']==test['t5_calls']==1, 'route and reset',token,i)
    return gate, sha(gatefile), paths


def text_logs(signature):
    """Use actual sender PIDs and the original T5 server's nonce, sequence and payload hash."""
    expected = read(W.parent/'R20/checks/t5-2.json')['proof']
    logs = {}
    for path in sorted((W/'logs').glob('text-*.log')):
        record = None
        with path.open() as lines:
            for line in lines:
                if not line.endswith('\n'):
                    continue  # a live log may have an incomplete, uncommitted suffix
                if line.startswith('T5_READY '):
                    check(record is None, 'multiple text instances in one log',path)
                    record = json.loads(line.split(' ',1)[1])
                    token = record['token']
                    check(token == path.stem and record['r24']==signature and record['B']==1 and
                          record['entry']==sha(G/'src/textserver19.py') and record['resident'] and
                          record['proof']==expected, 'text server pin',token)
                    for k,v in read(W/'checks/text'/(token+'.json')).items():
                        check(record[k]==v, 'T5 signed parameters',token,k)
                    instance = record['instance']
                    check(instance not in logs,'T5 duplicate instance',token)
                    logs[instance] = record, {}
                elif line.startswith('T5 '):
                    check(record is not None, 'T5 identity before request',path)
                    _, seq, sender, nonce, ns, prompt, out = line.split()
                    items = logs[instance][1]
                    check(int(seq) not in items,'duplicate text sequence',path,seq)
                    items[int(seq)] = (int(sender),nonce,int(ns),prompt,out)
    return logs


def text_check(data, logs, used, prompt_ref, location):
    t = data['remote_text']
    instance = t['instance']
    seq = t['request_id']
    server, requests = logs[instance]
    check((instance,seq) not in used, 'T5 reuse', location)
    used.add((instance,seq))
    check(all(server[k]==t[k] for k in ('uuid','pid','birth','entry')), 'T5 origin', location)
    check(seq in requests and requests[seq]==(data['pid'],t['nonce'],round(t['encode_s']*1e9),
                                              t['prompt_sha256'],t['output_sha256']),
          'T5 sender, log or tensor mismatch', location)
    check((t['prompt_sha256'],t['output_sha256']) == prompt_ref, 'T5 historical output', location)


def prompt_for(row, reference):
    if row['split']=='engineering':
        check(row['scene_digest']==reference['scene'],'engineering scene')
        p = row['plans'][0]
        check(all(p[k]==reference[k] for k in ('image','state')),'engineering representation')
        return p['remote_text']['prompt_sha256'], reference['text_sha256']
    key = row['id']
    src = signed(G/'results/robocasa_gr1/P42/rows'/(key+'.json'))
    check(all(row[k]==src[k] for k in ('id','trial','scene_digest','pairing_key')), 'initial state',key)
    phrase = row['trial']['instruction']
    prompt = "A video recorded from a robot's point of view executing the following instruction: "+phrase
    p = src['plans'][0]
    t = p['remote_text']
    check(phrase.startswith('unlocked_waist') and hashlib.sha256(prompt.encode()).hexdigest()==t['prompt_sha256']
          and all(p[k]==row['plans'][0][k] for k in ('image','state','raw_sha256','noise')),
          'first frame or prompt',key)
    return t['prompt_sha256'],t['output_sha256']


def example(d, path, logs):
    """Open the 720 native controls and demonstrate one complete chain per new route."""
    file = W/'results/traces'/(d['sim_trace']+'.json')
    trace = signed(file)
    commands = [c['command'] for c in trace['controls']]
    positive = [n+1 for n,c in enumerate(trace['controls']) if float.fromhex(c['reward_hex'])>0]
    first = positive[0] if positive else None
    check(sig(trace)==d['sim_trace'] and len(commands)==720 and
          commands==d['commands']==sum([m['sent_hashes'] for m in d['plans']],[]) and
          first==d['first_positive'] and bool(positive)==d['success']==trace['success'],
          'episode trace',path)
    requests = []
    for m in d['plans']:
        text = m['remote_text']
        source = logs[text['instance']][0]['token']
        requests.append(dict(harness_step=m['harness_step'], id=m['request_id'], replay=m['replay_index'],
                             T5_log='logs/'+source+'.log', T5_seq=text['request_id'],
                             chunk=m['chunk']['sha256'], controls_1_based=[m['step']+1,m['step']+12],
                             commands_sha256=sig(m['sent_hashes'])))
    return dict(row=str(path.relative_to(W)), row_sha256=sha(path),
                trace=str(file.relative_to(W)), trace_sha256=sha(file),
                trial=d['trial'], pairing_key=d['pairing_key'], graph_id=d['graph_id'],
                process=d['producer_pid'], simulator=d['sim_pid'], shard=d['shard'],
                dispatch='control/attempts/'+d['attempt']+'.json',
                requests=requests, steps=len(commands), first_positive_1_based=first,
                success=bool(positive), termination=trace['termination'])


def audit(complete=False):
    files = sorted((W/'checks/engineering/P').glob('*.json'))
    files += sorted((W/'results/rows').glob('*/*.json'))
    protocol = read(PROTOCOL)
    signature = sha(PROTOCOL)
    check(sha(W/'plans/shards.json')==protocol['shards'], 'sharding file')
    shards = read(W/'plans/shards.json')
    h = protocol['harness']
    check(h['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8' and
          h['source']=='/home/shared/RoboSIM/vla-evaluation-harness' and h['max_batch_size']==1
          and h['dispatch']=='PredictModelServer.predict','harness')
    for k,v in h['sources_sha256'].items():
        check(sha(Path(h['source'])/k)==v, 'harness source',k)
    r20, r22 = read(R20), read(R22)
    admission = {f.stem:proof(f.stem,protocol,signature,r20,r22) for f in sorted(A.glob('*.json'))}
    check(admission and len({g['proof'] for g,_,_ in admission.values()})==1, 'no common engineering proof')
    reference = read(W/'checks/proofs'/(next(iter(admission))+'.json'))
    logs = text_logs(signature)
    model_ids, replay_ids, text_ids, keys = set(),set(),set(),set()
    counts, calls, by_model, by_text = Counter(),Counter(),Counter(),Counter()
    examples = {}
    for path in files:
        d = signed(path)
        route, key, token = d['route'],d['id'],d['token']
        location = (route,key)
        check(location not in keys and path.stem==key and path.parent.name==route, 'duplicate key', location)
        keys.add(location)
        gate, digest, paths = admission[token]
        graph = paths[route]
        check(d['signature']==signature and d['admission']==digest and d['producer_pid']==gate['pid']
              and d['birth']==gate['birth'] and d['model_device']['uuid']==gate['uuid'] and
              d['graph_id']==graph['graph_id'], 'wrong admission',location)
        dispatch = read(W/'control/attempts'/(d['attempt']+'.json'))
        check(dispatch['pid']==d['producer_pid'] and d['trial_index'] in dispatch['indices']
              and d['cell'] in shards[d['shard']] and d['episode_id']==d['attempt']+'/'+key
              and all(dispatch[k]==d[k] for k in ('route','signature','attempt','split','token','cell','shard')),
              'dispatch to harness',location)
        check((route=='P' and d['split']=='engineering' and key=='000-engineering-000') or
              (route in ('S','F','D') and d['split']=='official' and 0<=d['trial_index']<50 and
               key==f"{d['cell']:03d}-{d['trial_index']:03d}"), 'scope', location)
        check(len(d['plans'])==d['queries']==60 and d['steps']==720,'incomplete',location)
        prompt_ref = prompt_for(d,reference)
        counts[route]+=1
        by_model[token]+=60
        for n,m in enumerate(d['plans']):
            point = (*location,n)
            check(m['episode_id']==d['episode_id'] and m['pid']==d['producer_pid'] and
                  m['birth']==d['birth'] and m['harness']==h['signature'] and m['harness_step']==n and
                  m['step']==12*n and m['executed']==12 and m['session_id']==d['plans'][0]['session_id'],
                  'model request',point)
            check(all(m[k]==1 for k in ('B','prefills','visual_replays','action_executions','t5_calls','graph_replays'))
                  and m['execution']=='cuda_graph' and m['noise']==NOISE and
                  not {'router','u','gate','scores','adaptive','selector','budget_head'}.intersection(m),
                  'single fixed invocation',point)
            for k in ('route','graph_id','physical','slots','calls','depths','budget','core_calls'):
                check(m[k]==graph[k],'wrong graph at replay',point,k)
            rid = m['request_id']
            replay = (token,route,m['replay_index'])
            check(rid not in model_ids and replay not in replay_ids and
                  rid.startswith(f"{d['producer_pid']}-{d['birth']}-"), 'model reuse',point)
            model_ids.add(rid)
            replay_ids.add(replay)
            text_check(m,logs,text_ids,prompt_ref,point)
            by_text[m['remote_text']['instance']]+=1
            calls[route]+=m['calls']
        if route!='P' and route not in examples:
            examples[route]=example(d,path,logs)
    check(len(text_ids)==len(model_ids)==len(replay_ids)==len(files)*60,'global counts')
    if complete:
        check(counts==Counter(P=1,S=1200,F=1200,D=1200)
              and calls==Counter(P=2520,S=3240000,F=2808000,D=3456000),'required complete counts',counts,calls)
    return dict(status='PASS' if complete else 'SNAPSHOT', signature=signature, source=sha(Path(__file__)),
                admission_files={k:digest for k,(_,digest,_) in admission.items()},
                common_proof=next(iter(admission.values()))[0]['proof'],
                graph_id={k:path['graph_id'] for k,path in reference['paths'].items()},
                rows={r:counts[r] for r in 'SFD'}, formal_calls={r:calls[r] for r in 'SFD'},
                formal_plans=sum(counts[r]*60 for r in 'SFD'), engineering_P_plans=counts['P']*60,
                unique_predict=len(model_ids), unique_action_replays=len(replay_ids), unique_T5=len(text_ids),
                model_requests_including_engineering=by_model, text_requests_including_engineering=by_text,
                harness=h['signature'], examples=examples, protocols_checked=['graph binding','R19A trial and text output',
                'R22 forced engineering bytes and D oracle receipt','T5 log nonce, payload and caller PID'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--complete',action='store_true',help='require 3600 formal episodes and one engineering P')
    print(json.dumps(audit(cli.parse_args().complete), indent=2,sort_keys=True))
