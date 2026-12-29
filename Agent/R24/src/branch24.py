#!/usr/bin/env python3
"""Recheck only original-U=123 single interventions. No simulator or policy imports."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

W = Path(__file__).resolve().parents[1]
OUT = W / 'checks/branches'
T, R = W.parent / 'R20', W.parent / 'R22'
ROUTE = dict(A=0, B=1, F=21, S=41)
PHYS = list(range(3)) + list(range(3,9))*4 + [9,10,11]
SLOTS = {m:[list(range(6 if m in 'BS' else 3)) + list(range(21,30)),
            [0,1,2]+list(range(6 if m in 'BF' else 3,30))] for m in ROUTE}
INPUTS = {}
TOKENS = set()

def check(test, tag):
    if not test:
        raise ValueError(tag)

def sig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def pinned(path, expected=None):
    raw=path.read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    k=str(path.relative_to(W.parent))
    check(INPUTS.setdefault(k,h)==h and (expected is None or h==expected), 'file digest '+k)
    return raw

def read(path, expected=None, signed=False):
    d=json.loads(pinned(path,expected))
    if signed:
        check(sig(d['data'])==d['sha256'], 'record digest '+str(path))
        d=d['data']
    return d

def indexes():
    cert=read(R/'checks/records.json','e28ac3b520938f0eb4e941843cc1b874f9fd36c22e862f8b2ec9ba3a34c03084')
    check(cert.pop('signature')==sig(cert) and cert['status']=='PASS','collection certificate')
    audit=read(R/'checks/audit.json',cert['audit_sha256'])
    manifest=read(R/'plans/collection.json',cert['collection_sha256'])
    for f in ('src/audit22.py','src/journal22.py','src/sim22.py','src/model22.py'):
        pinned(R/f,manifest[f])
    seal=read(T/'checks/seal.json',audit['r20_seal'])
    for f in ('model20','sim20'):
        pinned(T/'src'/(f+'.py'),seal['sources'][f])
    pack=read(T/'checks/sim_pack.json',audit['r20_sim_pack'],True)
    roots={r['root_key']:r for r in read(T/'plans/sim_roots.json',audit['r20_roots'],True)
           if r['split'] in ('train','dev')}
    check(seal['status']==audit['status']==pack['status']=='PASS' and len(roots)==audit['roots']
          and pack['roots']==audit['r20_roots'], 'parent provenance')
    proof=read(R/'checks/model-collect.json')
    old=read(T/'checks/engineering_ref.json',proof['R20_engineering']['engineering'])
    check(proof['status']=='PASS' and audit['noise']==old['noise']['sha256'],'engineering reference')
    for mode,route in ROUTE.items():
        expected=[[[s,PHYS[s]] for s in step] for step in SLOTS[mode]]
        check(proof['paths'][str(route)]['reads']==expected,'R22 slots '+mode)
        if mode in 'AB':
            check(old['paths'][str(route)]['reads']==expected,'R20 slots '+mode)
    def rows(name, h):
        return map(json.loads,pinned(R/'collection'/(name+'.jsonl'),h).splitlines())
    anchors={}
    for a in rows('anchors',audit['anchors_sha256']):
        k=a['key']
        root=roots[a['root']]
        check(k not in anchors and root['anchors'][a['j']]==a['t'] and
              all(root[n]==a[n] for n in ('ordinal','seed','split','index','initial_id')) and
              root['cell']==a['task'] and root['task']==a['task_name'] and
              (a['U']==[1,2,3])==(a['u']==1), 'anchor identity '+k)
        anchors[k]=a
    queue={}
    for q in rows('queue',audit['queue_sha256']):
        k=q['key']
        a=anchors[k]
        pair=(k,q['branch'])
        check(pair not in queue and all(a[x]==q[x] for x in ('root','split','task','ordinal','index','t','j','u'))
              and q['budget']=={'F':39,'S':45}[q['branch']] and q['anchor_sha256']==sig(a),'queue '+k)
        queue[pair]=q
    check(set(queue)=={(k,m) for k,a in anchors.items() if not a['inherited_prefix'] for m in 'FS'}
          and len(queue)==cert['real_branches']==audit['queued'],'queue coverage')
    records={}
    for r in rows('records',cert['sha256']):
        k=r['key']
        check(k not in records and all(r[x]==v for x,v in anchors[k].items() if x not in ('F','S')),'record '+k)
        records[k]=r
    check(records.keys()==anchors.keys() and len(records)==cert['anchors']==audit['anchors']==pack['N']
          and len({(a['root'],a['t']) for a in anchors.values()})==len(records),'anchor coverage')
    return anchors,records,queue,roots,pack,seal,cert,audit

def verify(a,r,root,pack,seal,cert,audit):
    k=a['key']
    ident=k.rsplit('-',1)[0]
    t=a['t']
    proof=a['proof']
    n=12*t
    element={x:a[x] for x in ('key','root','initial_id','task','task_name','split','t','j','ordinal','seed','U','g','inherited_prefix')}
    element.update(prefix_controls=n, suffix_P42_plans=59-t, prefix_sha256=proof['prefix_sha256'],
                   scene_digest=proof['scene_digest'], witness_sha256=sig(proof['witness']),
                   gate_accept=a['g']>0, R42_route=1 if a['g']>0 else 0, R42=a['R42'], branches={})
    check(a['R42']==(a['B'] if a['g']>0 else a['A']) and n==proof['verified_controls']
          and a['U']==[1,2,3] and a['u']==1, 'selection '+k)
    if a['split']=='dev':
        reuse=T/'collection/reuse123'/(k+'.json')
        check(read(reuse,signed=True)==dict(root_key=a['root'],u=1,j=a['j'],source=proof['u_sha256']),
              'same-anchor reuse '+k)
        element['dev_alias']=str(reuse.relative_to(W.parent))
    for m in ROUTE:
        if a['inherited_prefix'] and m in 'FS':
            check(r[m]==1 and a[m]==1 and 'receipts' not in r,'inherited label '+k)
            continue
        where = {'A':T/'collection/mother'/(ident+'.json'),'B':T/'collection/u'/(k+'.json'),
                 'F':R/'collection/F'/(k+'.json'),'S':R/'collection/S'/(k+'.json')}[m]
        label=k+' '+m
        if m in 'AB':
            h=proof['mother_sha256' if m=='A' else 'u_sha256']
            check(h==pack['sources'][str(where.relative_to(T))], 'packed hash '+label)
            d=read(where,h,True)
            gate=read(T/'checks'/f"gpu-{d['hardware']['id']}.json",d['gate'])
            check(d['root_key']==a['root'] and d['stage']==('mother' if m=='A' else 'u')
                  and d['protocol']==gate['protocol']==seal['protocol'] and d['worker']==seal['sources']['sim20']
                  and gate['model']==seal['sources']['model20'] and gate['status']=='PASS'
                  and gate['uuid']==d['hardware']['uuid'] and gate['ref']==INPUTS['R20/checks/engineering_ref.json']
                  and d['sim_trace']==proof['mother_trace' if m=='A' else 'u_trace'], 'R20 provenance '+label)
            if m=='A':
                mother=d
                check(d['anchors']==root['anchors'] and sig(d['initial'])==d['scene_digest']
                      and d['initial']['initial_id']==a['initial_id'] and d['archive']==proof['archive'], 'mother '+k)
            else:
                proposal=d['plans'][t]
                check(d['anchor']==t and d['j']==a['j'] and d['verified_controls']==n
                      and d['mother_digest']==proof['mother_sha256'] and d['weight']==pack['initial']
                      and d['prefix_success']==a['inherited_prefix'] and proposal['u']==1
                      and proposal['scores'].index(max(proposal['scores']))==0,'forced U '+k)
        else:
            rr=r['receipts'][m]
            h=rr['sha256']
            d=read(where,h,True)
            adm=read(R/'checks/admissions'/(d['token']+'.json'),d['admission'])
            check(rr['path']==str(where.relative_to(R)) and rr['trace']==d['sim_trace']
                  and rr['admission']==d['admission'] and adm['status']=='PASS'
                  and adm['phase']=='collect' and adm['token']==d['token']
                  and adm['pid']==d['producer_pid'] and adm['birth']==d['birth']
                  and adm['uuid']==d['hardware']['uuid'] and adm['proof']==INPUTS['R22/checks/model-collect.json']
                  and adm['collection']==d['collection']==cert['collection_sha256']
                  and d['preflight']==cert['preflight_sha256'],'R22 admission '+label)
            p=d['plans'][t]
            check(d['mode']==m and d['t']==t and d['j']==a['j'] and d['root']==a['root']
                  and d['anchor_sha256']==sig(a) and d['mother_digest']==proof['mother_sha256']
                  and d['u_digest']==proof['u_sha256'] and p['U']==[1,2,3] and p['gate']==a['g']
                  and p['r42']==element['R42_route'] and p['h']==a['h']
                  and p['features']['sha256']==proof['x_sha256']
                  and all(p[x]==proposal[x] for x in ('u','scores','h','x','gap','score')), 'R22 anchor '+label)
        trace=where.parent.parent/'traces'/(d['sim_trace']+'.json')
        tr=read(trace,signed=True)
        check(sig(tr)==d['sim_trace'] and d['cell']==tr['cell']==a['task'] and d['task']==a['task_name']
              and d['scene_digest']==proof['scene_digest'] and d['split']==a['split'] and d['id']==ident
              and tr['trial']==d['ordinal']==a['ordinal'] and tr['mode']=='fast'
              and all(tr['poses']['0'][x]==root[x] for x in ('initial_id','rng_sha256','layout','movable','body')),
              'root '+label)
        controls=tr['controls']
        check(tr['termination']==d['termination']=='horizon' and tr['steps']==d['steps']==len(controls)==720
              and len(d['plans'])==len(tr['plans'])==60 and d['commands']==[c['command'] for c in controls]
              and d['queries']==(60 if m=='A' else 60-t),'trajectory '+label)
        if m=='A':
            base=tr
        check(controls[:n]==base['controls'][:n] and sig(controls[:n])==proof['prefix_sha256']
              and tr['plans'][:t+1]==base['plans'][:t+1]
              and all(d['plans'][t][x]==proof[x] for x in ('witness','state','image','noise','raw_sha256')),
              'prefix '+label)
        rewards=[float.fromhex(c['reward_hex']) for c in controls]
        first=next((i for i,v in enumerate(rewards) if v>0),None)
        check(all(map(math.isfinite,rewards)) and (first is not None)==d['success']==tr['success']==r[m]
              and (first is not None and first<n)==a['inherited_prefix'],'rewards '+label)
        if m in 'AB':
            check(first==(a['first_success_step'] if m=='A' else proof['first_u_success_step']), 'first '+label)
        for j,p in enumerate(d['plans']):
            ref=mother['plans'][j]
            tag=f'{label} planning={j}'
            path=m if j==t else 'A'
            slots=SLOTS[path]
            check(p['route']==ROUTE[path] and p['depths']==list(map(len,slots))
                  and p['step']==p['witness']['clock'][0]==12*j and p['executed']==12
                  and p['witness']['prefix_success']==(first is not None and first<12*j)
                  and p['witness']['remaining']==720-12*j and p['noise']==audit['noise']
                  and p['replay']==(j<t and m!='A'), 'policy '+tag)
            if j<=t:
                check(all(p[x]==ref[x] for x in ('witness','state','image','noise','raw_sha256')), 'input '+tag)
            if p['replay']:
                check(p['action']==ref['action'] and p['chunk']==ref['chunk'],'command replay '+tag)
                continue
            rt=p['remote_text']
            token=rt['instance'],rt['request_id']
            check(p['t5_calls']==1 and token not in TOKENS and p['seconds']>0 and
                  rt['prompt_sha256']==ref['remote_text']['prompt_sha256'],'live request '+tag)
            TOKENS.add(token)
            if m in 'FS':
                check(p['slots']==slots and p['physical']==[[PHYS[s] for s in step] for step in slots]
                      and p['calls']==p['budget']==p['physical_calls']==sum(map(len,slots))
                      and p['action_executions']==p['prefills']==1, 'physical '+tag)
        element['branches'][m]=dict(path=str(where.relative_to(W.parent)),sha256=h,
          trace=str(trace.relative_to(W.parent)),trace_payload_sha256=d['sim_trace'],success=int(first is not None),
          first_positive_step_0based=first,queries=d['queries'],route_at_t=d['plans'][t]['route'],
          chunk_sha256=d['plans'][t]['chunk']['sha256'],commands_at_t_sha256=sig(d['commands'][n:n+12]),
          reward_stream_sha256=sig([c['reward_hex'] for c in controls]))
    element.update({m:r[m] for m in ROUTE})
    element['four_observed']=len(element['branches'])==4
    return element

def build():
    anchors,records,queue,roots,pack,seal,cert,audit=indexes()
    selected=[verify(a,records[k],roots[a['root']],pack,seal,cert,audit)
              for k,a in anchors.items() if a['U']==[1,2,3]]
    summary={}
    md=['# R22 单次分叉复核','',
        f'从 {len(anchors):,} 个原锚和 {len(queue):,} 条 F/S 派单逐项联查，按原始提案 U 严格等于 [1,2,3] 选取。仅统计相同母轨迹、相同前缀且有实际分支回执的四路对照。','',
        '|划分|原锚总数|U=123 锚点|独立母轨迹|前缀成功继承|实跑四路可比|Gate 拒绝|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in ('train','dev'):
        subset=[e for e in selected if e['split']==s]
        complete=[e for e in subset if e['four_observed']]
        row=dict(all_anchors=sum(a['split']==s for a in anchors.values()), U123_anchors=len(subset),
                 distinct_mothers=len({e['root'] for e in subset}),
                 inherited=sum(e['inherited_prefix'] for e in subset),four_observed=len(complete),
                 gate_rejected=sum(not e['gate_accept'] for e in subset))
        md.append('|'+s+'|'+'|'.join(str(v) for v in row.values())+'|')
        row['successes']={m:sum(e[m] for e in complete) for m in ROUTE}
        row['discordant_anchors']=sum(len({e[m] for m in ROUTE})>1 for e in complete)
        summary[s]=row
    md+=['','|锚键|规划序号 t|前缀步数|Gate 分值|A|强制 B|F|S|其后 P42 次数|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields=['key','split','root','initial_id','task','t','prefix_controls','prefix_sha256','g','gate_accept',
            'R42_route','R42','A','B','F','S','four_observed','inherited_prefix','suffix_P42_plans']
    out=io.StringIO()
    wr=csv.DictWriter(out,fields,extrasaction='ignore',lineterminator='\n')
    wr.writeheader()
    for e in selected:
        wr.writerow(e)
        md.append('|{key}|{t}|{prefix_controls}|{g:.6f}|{A}|{B}|{F}|{S}|{suffix_P42_plans}|'.format(**e))
    total=sum(e['four_observed'] for e in selected)
    disagree=sum(v['discordant_anchors'] for v in summary.values())
    md+=['',
         f'四路成功位有分歧的锚点为 {disagree}/{total}。样本太少，不能判断路径优劣。单次分叉仅在规划 t 干预，后续均用当前观测重新规划 P42。正式固定路径每局连续执行 60 次，分母与结果独立列示，二者不互填。','',
         'A 取 R20 的 mother 全程 P42，B 取 R20 的 u 强制 route 1。两个 dev 的 reuse123 都指向同锚的 u 回执，不重复计数。三次 Gate 分值均为负，按封版规则 R42 会走 route 0，未把 R42 作为 B。F 和 S 取 R22 实际执行 route 21 和 41 的派单，分别执行 12+27 和 15+30。','',
         't 与首次正奖励步均从 0 开始。逐局核对原场景、前 12t 条控制记录、锚点观测与状态见证、噪声、实际路由、后续策略及 720 个原生奖励。t=0 时前缀为空，仍核对初态与首个输入。R20 槽表由每张卡的准入记录关联工程实读槽，R22 另逐请求核对槽与物理块。','',
         '逐锚见 [anchors.csv](anchors.csv)，原件路径与验签摘要见 [audit.json](audit.json)。相对路径基于 '+str(W.parent)+'。在 R24 目录用 `python3 -B src/branch24.py --verify` 只读复算。','']
    evidence=dict(status='PASS', input_base=str(W.parent), files=INPUTS, root_policy='P42', suffix_policy='P42',
                  route=ROUTE, slots=SLOTS, anchors=selected,summary=summary,
                  checked_anchors=len(anchors),checked_queue=len(queue),unique_live_requests=len(TOKENS),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return {'audit.json':json.dumps(evidence,indent=2,sort_keys=True,ensure_ascii=False)+'\n',
            'anchors.csv':out.getvalue(),'summary.md':'\n'.join(md)}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='read-only recomputation')
    args=parser.parse_args()
    result=build()
    if not args.verify:
        OUT.mkdir(parents=True,exist_ok=True)
    for name,s in result.items():
        dest=OUT/name
        if not args.verify:
            with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as f:
                f.write(s.encode())
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name,dest)
        check(dest.read_bytes()==s.encode(), 'readback '+name)
    print(result['summary.md'])
