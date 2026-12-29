"""R22 train/dev journal. A committed episode, including failure, owns its branch key.

`index` checks the signed labels and exact queue geometry without a simulator.
`pack` checks every physical receipt and its trajectory before publishing a training set.
"""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import common22 as c
import sim22 as sim
from common22 import D, check, canon, read, sha, sig, signed

AUDIT = D/'checks/audit.json'
ANCHORS = D/'collection/anchors.jsonl'
QUEUE = D/'collection/queue.jsonl'
RECORDS = D/'collection/records.jsonl'
CERT = D/'checks/records.json'
PREFLIGHT = D/'checks/preflight.json'
PROOF = D/'checks/model-collect.json'
BUDGET = {'F':39, 'S':45}


def root_for(a):
    split, cell, index = a['split'], a['task'], a['index']
    check(split in ('train','dev') and 0<=cell<24 and 0<=index<(48 if split=='train' else 16),
          'invalid train/dev root')
    row = sim.r.roots(cell, split)[index]
    j = a['j']
    check(0<=j<3 and row['root_key']==a['root'] and row['anchors'][j]==a['t']
          and sim.r.key(row)+'-'+str(j)==a['key'] and row['seed']==a['seed']
          and row['ordinal']==a['ordinal'] and row['initial_id']==a['initial_id']
          and row['task']==a['task_name'], 'unregistered root '+str(a['key']))
    return row


def index():
    audit = read(AUDIT)
    check(audit['status']=='PASS' and audit['anchors_sha256']==sha(ANCHORS)
          and audit['queue_sha256']==sha(QUEUE) and audit['source_sha256']==sha(D/'src/audit22.py')
          and audit['router']==c.ROUTER and audit['E']==c.E_SHA, 'anchor index has changed')
    anchors, expected, coverage = {}, {}, Counter()
    for line in ANCHORS.read_bytes().splitlines():
        a = json.loads(line)
        row = root_for(a)
        key, t, proof = a['key'], a['t'], a['proof']
        check(key not in anchors and t//20==a['j'] and canon(a).encode()==line, 'duplicate or noncanonical '+key)
        check(all(type(a[k]) is int and a[k] in (0,1) for k in ('A','B','R42')) and
              a['R42']==(a['B'] if a['g']>0 else a['A']) and len(a['h'])==64 and
              all(math.isfinite(v) for v in [a['g'],*a['h']]) and 1<=a['u']<=20 and
              a['U']==list(c.PATHS[a['u']]), 'frozen router '+key)
        first = a['first_success_step']
        before = first is not None and first<12*t
        check((first is None or 0<=first<720) and a['A']==(first is not None) and
              proof['noise']==audit['noise'] and proof['verified_controls']==12*t and
              proof['witness']['prefix_success'] is before and a['inherited_prefix'] is before,
              'invalid cumulative-success proof '+key)
        if before:
            check(a['A']==a['B']==a['R42']==a['F']==a['S']==1 and proof['first_u_success_step']==first
                  and float.fromhex(proof['reward_hex'])>0, 'inherited labels '+key)
        else:
            check(a['F'] is None and a['S'] is None, 'premature labels '+key)
            for mode,b in BUDGET.items():
                expected[key,mode] = dict(budget=b,anchor_sha256=sig(a))
        anchors[key] = a
        coverage[row['root_key']] += 1
    check(len(anchors)==audit['anchors']==4608 and len(coverage)==1536 and set(coverage.values())=={3},
          'root coverage')
    for line in QUEUE.read_bytes().splitlines():
        job = json.loads(line)
        key, mode = job['key'], job['branch']
        check((key,mode) in expected, 'duplicate or unexpected job '+key)
        check(all(job[k]==v for k,v in expected.pop((key,mode)).items()) and
              all(job[k]==anchors[key][k] for k in ('root','task','split','ordinal','index','t','j','u')),
              'job drift '+key)
    check(not expected and audit['queued']==2*sum(not a['inherited_prefix'] for a in anchors.values()),
          'missing jobs')
    return anchors


def admission(d):
    token = d['token']
    check(isinstance(token,str) and re.fullmatch('[A-Za-z0-9_.-]+',token), 'unsafe admission token')
    p = D/'checks/admissions'/(token+'.json')
    check(p.resolve().is_relative_to(D/'checks/admissions') and sha(p)==d['admission'], 'admission digest')
    gate = read(p)
    check(gate['status']=='PASS' and gate['phase']=='collect' and gate['token']==token
          and gate['collection']==d['collection'] and gate['uuid']==d['hardware']['uuid']
          and gate['device']==d['hardware']['id'] and gate['proof']==sha(PROOF)
          and gate['pid']==d['producer_pid'] and gate['birth']==d['birth'], 'admission mismatch')
    return gate


def validate(a, mode, quick=False):
    """Return a verified real receipt. Quick progress checks defer full trace replay to pack()."""
    check(mode in sim.FORK and (mode not in BUDGET or not a['inherited_prefix']), 'branch scope')
    row = root_for(a)
    key, t, j, proof = a['key'], a['t'], a['j'], a['proof']
    path = sim.file_for(mode,row,j)
    d = signed(path)
    check(d['mode']==mode and d['t']==t and d['j']==j and d['root']==a['root'] and
          d['anchor_sha256']==sig(a) and d['collection']==c.ident() and
          d['mother_digest']==proof['mother_sha256'] and d['u_digest']==proof['u_sha256'] and
          d['scene_digest']==proof['scene_digest'] and d['steps']==len(d['commands'])==720 and
          d['queries']==60-t and len(d['plans'])==60 and d['termination']=='horizon' and
          type(d['success']) is bool and d['episode_s']>0 and sim.tracefile(d['sim_trace']).is_file(),
          'incomplete or foreign receipt '+str(path))
    if mode in BUDGET:
        check(d['preflight']==sha(PREFLIGHT), 'preflight changed')
    gate = admission(d)
    p = d['plans'][t]
    check(p['witness']==proof['witness'] and p['state']==proof['state'] and p['image']==proof['image']
          and p['noise']==proof['noise'] and p['raw_sha256']==proof['raw_sha256'] and
          p['calls']==p['budget']==BUDGET.get(mode,42), 'state / budget '+key)
    if mode!='null':
        check(p['gate']==a['g'] and p['u']==a['u'] and p['h']==a['h'] and
              p['features']['sha256']==proof['x_sha256'], 'gate features '+key)
    if quick:
        return d
    trace = signed(sim.tracefile(d['sim_trace']))
    check(sig(trace)==d['sim_trace'] and sig(trace['controls'][:12*t])==proof['prefix_sha256'],
          'prefix digest '+key)
    sim.check_trace(d,trace,row)
    sim.compare(d,trace,row,a)
    approved = sim.r.protocol()['approved_devices']
    import render22
    check(d['hardware']==d['model_device'] and d['hardware'] in approved and d['renderer'] in approved,
          'unregistered model or renderer UUID')
    for device, receipt in ((d['model_device'],gate['render']),(d['renderer'],d['render_receipt'])):
        check(render22.passed(device) and sha(render22.receipt(device))==receipt,'render gate '+key)
    for i,plan in enumerate(d['plans'][t:],start=t):
        check(plan['prefills']==plan['action_executions']==1 and plan['physical_calls']==plan['calls']
              and plan['calls']==(BUDGET.get(mode,42) if i==t else 42), 'physical counts '+key)
    return d


def preflight(anchors):
    p = read(PREFLIGHT)
    check(p['status']=='PASS' and p['collection']==c.ident() and len(p['receipts'])==6, 'missing preflight')
    strata = Counter()
    for name,digest in p['receipts'].items():
        key, mode = Path(name).stem, Path(name).parent.name
        check(mode in ('null','U') and key in anchors, 'unexpected preflight receipt')
        a = anchors[key]
        path = sim.file_for(mode,root_for(a),a['j'])
        check(name==str(path.relative_to(D)) and sha(path)==digest, 'preflight evidence')
        validate(a,mode)
        strata[mode,a['j']] += 1
    check(strata==Counter((m,j) for m in ('null','U') for j in range(3)), 'preflight coverage')


def summary(rows):
    inherited = sum(r['inherited_prefix'] for r in rows)
    def delta(k,ref):
        changes = [r for r in rows if r[k]!=r[ref]]
        return dict(positive=sum(r[k]>r[ref] for r in changes), negative=sum(r[k]<r[ref] for r in changes),
                    zero=len(rows)-len(changes),nonzero_roots=len({r['root'] for r in changes}))
    nonzero = [r for r in rows if r['A']!=r['F'] or r['A']!=r['S']]
    return dict(anchors=len(rows),roots=len({r['root'] for r in rows}),inherited_prefix=inherited,
                inherited_bits=2*inherited,real_branches=2*(len(rows)-inherited),
                nonzero_anchors=len(nonzero),nonzero_roots=len({r['root'] for r in nonzero}),
                **{k+'_minus_'+ref:delta(k,ref) for k in BUDGET for ref in ('A','R42')})


def pack():
    with c.lock('journal22') as acquired:
        check(acquired,'another R22 packer is active')
        c.phase_check()
        anchors = index()
        expected = {mode:{k for k,a in anchors.items() if not a['inherited_prefix']} for mode in BUDGET}
        for mode,keys in expected.items():
            present = {p.stem for p in (D/'collection'/mode).glob('*.json')}
            check(present==keys, (mode,'missing',len(keys-present),sorted(keys-present)[:3],
                                  'unexpected',len(present-keys),sorted(present-keys)[:3]))
        preflight(anchors)
        rows, tokens = [], set()
        for key,a in anchors.items():
            r = dict(a)
            if not a['inherited_prefix']:
                receipts = {}
                for mode in BUDGET:
                    d = validate(a,mode)
                    path = sim.file_for(mode,root_for(a),a['j'])
                    r[mode] = int(d['success'])
                    receipts[mode] = dict(path=str(path.relative_to(D)),sha256=sha(path),
                                          trace=d['sim_trace'],admission=d['admission'])
                    for plan in d['plans'][a['t']:]:
                        info = plan['remote_text']
                        token = info['instance'],info['request_id']
                        check(token not in tokens,'duplicate T5 request '+key)
                        tokens.add(token)
                r['receipts'] = receipts
            rows.append(r)
            if len(rows)%192==0:
                print('validated',len(rows),'anchors',len(tokens),'live queries',flush=True)
        data = b''.join((canon(r)+'\n').encode() for r in rows)
        report = dict(status='PASS',schema=1,sha256=hashlib.sha256(data).hexdigest(),
                      collection_sha256=c.ident(),anchors_sha256=sha(ANCHORS),queue_sha256=sha(QUEUE),
                      audit_sha256=sha(AUDIT),preflight_sha256=sha(PREFLIGHT),source_sha256=sha(__file__),
                      anchors=len(rows),queries=len(tokens),real_branches=sum(map(len,expected.values())),
                      **{s:summary([r for r in rows if r['split']==s]) for s in ('train','dev')})
        report['signature'] = sig(report)
        c.phase_check()
        c.put(RECORDS,data,True)
        c.put(CERT,report,True)
        check(sha(RECORDS)==report['sha256'] and read(CERT)==report,'pack readback')
        print(json.dumps(report,indent=2))
        return report


if __name__=='__main__':
    if sys.argv[1:]==['index']:
        a=index()
        print('PASS',len(a),'anchors',2*sum(not x['inherited_prefix'] for x in a.values()),'real jobs')
    elif sys.argv[1:]==['pack']:
        pack()
    else:
        raise SystemExit('usage: journal22.py index|pack')
