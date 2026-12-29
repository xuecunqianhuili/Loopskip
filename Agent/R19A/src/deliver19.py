from base19 import *
from rollup import protocol,dest,accepted,file_info
PAIR_FIELDS='benchmark task condition trial env_seed noise_seed limit valid_ordinal slot B scene_seed instruction initial_id initial_obs'.split()
def export_row(x,proto):
    t=x['trial']
    sid=x['scene_digest']
    check(x['route']=='E-F60' and x['domain']==proto['domain'] and len(sid)==64 and type(x['success']) is bool,'E identity')
    check(x['pairing_key']==sig(dict(scene=sid,trial={k:t[k] for k in PAIR_FIELDS})),'paired scene')
    check(x['id']==f"{t['cell']:03}-{t['trial']:03}",'trial ordinal')
    scene=x.get('scene_path',str(A/'results'/x['domain']/'scenes'/(x['id']+'.json')))
    check(sig(signed(scene))==sid and sha(x['file'])==x['file_sha256'],'source files')
    return dict(x,method='E-F60',route='C',kind=SPLIT if x['domain']=='robotwin' else 'full',noise_sha256=proto['noise']['sha256'],record_sha256=x['file_sha256'],
                scene_sha256=sid,scene_path=scene,scene_file_sha256=sha(scene))
def deliver(d):
    p=accepted(d,'F60');out=A/'handoff'/(d+'.E_F60.json')
    if not p.exists():return
    if out.exists():
        old=read(out)
        check(old['signature_sha256']==sig({k:x for k,x in old.items() if k!='signature_sha256'}),'released metadata')
        check(old['protocol_sha256']==sha(protocol(d)) and old['acceptance']==file_info(p) and sha(old['episodes_path'])==old['episodes_sha256'],'released reference changed')
        return
    doc=read(p);proto=read(protocol(d))
    check(doc['signature_sha256']==sig({k:x for k,x in doc.items() if k!='signature_sha256'}),'acceptance metadata')
    check(doc['status']=='ACCEPTED' and doc['valid']==doc['denominator']==TOTAL[d] and doc['method']=='E-F60','acceptance')
    check(doc['protocol_sha256']==sha(protocol(d)) and doc['weight']==model(d) and proto['status']=='READY','signature')
    src=Path(doc['episodes_path'])
    check(sha(src)==doc['episodes_sha256'],'episodes')
    rows=[export_row(json.loads(x),proto) for x in src.read_text().splitlines()]
    check(len(rows)==len({x['pairing_key'] for x in rows})==len({x['id'] for x in rows})==TOTAL[d],'coverage')
    path=dest(d,'F60')/'native_episodes.jsonl'
    write(path,''.join(canon(r)+'\n' for r in rows),seal=True)
    doc.update(B=1,Kv=4,Ka=4,route='E-F60',native_route='C',acceptance=file_info(p),native_role='C = official E-F60, B1, Kv=Ka=4, N=2',
               source_episodes=doc['episodes'],episodes=file_info(path),episodes_path=str(path),episodes_sha256=sha(path))
    doc.pop('signature_sha256')
    doc['signature_sha256']=sig(doc)
    write(out,doc,seal=True)
def interpret(d):
    root=A/'results'/d
    s=maybe(root/'summary.json')
    perf=A/'latency'/d
    if not (s.get('status')=='COMPLETE' and maybe(perf/'acceptance.json').get('status')=='ACCEPTED'):return
    t=read(perf/'timing.json')
    check(t['status']=='COMPLETE','timing')
    lines=['### 相同输入下的成功率和时延取舍','']
    for ref in ['P42','U36','F60']:
        a=s['overall']['comparisons'][ref];b=t['overall']['comparisons'][ref]
        desc='增加' if a['net']>0 else '减少' if a['net']<0 else '持平'
        clear=(a['p_exact'] or 0)<.05 and (a['ci95_pp'][0]>0 or a['ci95_pp'][1]<0)
        dt=b['delta_ms'];lo,hi=b['ci95_delta_ms']
        direction='更快' if hi<0 else ('更慢' if lo>0 else '延迟差的区间包含零')
        score=('成功率显著'+desc) if clear else '成功率差的证据不足，不能判为等效'
        if clear and a['net']>0 and hi<0:verdict='成功率和平均延迟两项均有利。'
        elif clear and a['net']<0 and lo>0:verdict='两项均不利。'
        elif clear and a['net']*dt>0:verdict='成功率与速度需要取舍。'
        elif ref=='U36' and not (clear and a['net']>0) and hi>=0:verdict='没有充分证据支持为此增加 6 次调用。'
        else:verdict='尚不能确认两项同时获益。'
        lines+=['- 与 '+ref+f" 相比，BS2-42 净胜 {a['net']:+d} 局，变化 {a['delta_pp']:+.3f} 个百分点，平均延迟差 {dt:+.3f} ms。{score}，{direction}。{verdict}"]
    write(root/'decision.md','\n'.join(lines)+'\n')
