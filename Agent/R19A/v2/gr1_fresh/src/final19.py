from rollup import *
from stats19 import summarize
def verified(d,c):
    p=accepted(d,c)
    doc=read(p)
    meta=doc.pop('signature_sha256')
    check(meta==sig(doc) and doc['status']=='ACCEPTED' and doc['valid']==TOTAL[d] and doc['weight']==model(d),'acceptance')
    check(doc['protocol_sha256']==sha(protocol(d)) and doc['method']=='E-'+c and doc['N']==2,'deployment')
    src=Path(doc['episodes_path'])
    check(sha(src)==doc['episodes_sha256'],'episode digest')
    rows=[json.loads(a) for a in src.read_text().splitlines()]
    check(len(rows)==TOTAL[d] and sum(x['success'] for x in rows)==doc['successes'],'episode totals')
    return [{k:x[k] for k in ['id','task','mode','pairing_key','success']} for x in rows]
def finish(d):
    out=A/'results'/d
    data={c:verified(d,c) for c in CASES}
    if not (out/'summary.json').exists():
        result=summarize(d,data,out)
        check(result['status']=='COMPLETE','paired data unverified')
    s=read(out/'summary.json')
    check(s['status']=='COMPLETE' and s['paired_sha256']==sha(out/'paired.jsonl') and s['markdown_sha256']==sha(out/'summary.md'),'pair report')
    if d=='robocasa_gr1':
        dest_path=out/'closed_loop.acceptance.json'
        if not dest_path.is_file():
            doc=closure_receipt(d)
            write(dest_path,dict(data=doc,sha256=sig(doc)),seal=True)
        else:
            doc=signed(dest_path)
            check(all(sha(v['path'])==v['sha256'] for v in [*doc['files'].values(),*doc['cases'].values(),doc['protocol'],doc['release']]),'closure digest')
    folder=A/'latency'/d
    if not (folder/'acceptance.json').is_file():return
    l=read(folder/'acceptance.json')
    receipt=l.pop('signature_sha256')
    check(receipt==sig(l) and l['status']=='ACCEPTED' and l['n']==(100 if d=='robotwin' else 120),'B1 record')
    for f,h in l['files'].items():check(sha(folder/f)==h,f)
    t=read(folder/'timing.json')
    lines=['### 同场景下的取舍','']
    for ref in ['P42','U36','F60']:
        a=s['overall']['comparisons'][ref];b=t['overall']['comparisons'][ref]
        clear=(a['p_exact'] or 0)<.05 and (a['ci95_pp'][0]>0 or a['ci95_pp'][1]<0)
        lo,hi=b['ci95_delta_ms']
        msg='成功率差的证据不足，不能判为等效。' if not clear else ('成功率提升。' if a['net']>0 else '成功率下降。')
        msg+=('平均时延降低。' if hi<0 else '平均时延升高。' if lo>0 else '平均时延差的区间包含零。')
        if ref=='P42':
            msg+='两项指标同时有利。' if clear and a['net']>0 and hi<0 else '尚不能确认两项指标同时获益。'
        if ref=='U36':
            msg+=('额外 6 次调用有成功率收益，需结合时延衡量。' if clear and a['net']>0 else '没有充分证据支持为提高成功率增加 6 次调用。')
        lines+=[f"- 比较 BS2-42 与 {ref}，净胜 {a['net']:+d} 局，相差 {a['delta_pp']:+.3f} 个百分点，B1 平均差 {b['delta_ms']:+.3f} ms。"+msg]
    if d=='robotwin':lines+=['','仅限 Dev200 探索性比较，小差距只作方向性信号。']
    write(out/'decision.md','\n'.join(lines)+'\n')
    doc=dict(domain=d,status='ACCEPTED',cases={c:file_info(accepted(d,c)) for c in CASES},protocol=file_info(protocol(d)),summary=file_info(out/'summary.json'),paired=file_info(out/'paired.jsonl'),timing=file_info(folder/'acceptance.json'),decision=file_info(out/'decision.md'))
    write(out/'acceptance.json',doc,seal=True)
