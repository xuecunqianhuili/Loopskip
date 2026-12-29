from base19 import *
from rollup import *
from collections import defaultdict,Counter
def ledger(d,c):
    doc=maybe(accepted(d,c))
    if not doc:return {}
    src=Path(doc['episodes']['path'])
    check(sha(src)==doc['episodes']['sha256'],'ledger changed')
    return {x['id']:x for x in load_rows(d,c)}
def overview(d,c):
    doc=maybe(accepted(d,c))
    count=TOTAL[d]
    if not doc:return None
    if d=='libero':
        f=doc['source']
        if doc['reused']:
            ref=f['checks']['b4'];check(sha(ref['path'])==ref['sha256'],'B4 original')
            x=read(ref['path'])
            wall=x['wall_s'];us=x['devices']
        else:wall=f['wall_s'];us=f['uuids']
        requests=f['requests'];bs=4;batches=f['batches']
    else:
        seq=[json.loads(x) for x in Path(doc['episodes_path']).read_text().splitlines()]
        us=sorted({x['hardware']['uuid'] for x in seq})
        requests=sum(x['queries'] for x in seq);bs=1;batches=requests
        def finish(row):
            if 'finished' in row:return row['finished']
            check(doc['reused'] and sha(row['file'])==row['file_sha256'],'shared episode')
            return signed(row['file'])['finished']
        times=[dt.datetime.fromisoformat(finish(x)).timestamp() for x in seq]
        wall=max(times)-min(t-x['episode_s'] for t,x in zip(times,seq))
    return dict(domain=d,case=c,episodes=count,source='既有' if doc['reused']==count else ('接续' if doc['reused'] else '本轮'),uuids=us,
                wall_s=wall,requests=requests,batch=bs,batches=batches,episodes_h=count*3600/wall,requests_s=requests/wall)
def coverage(d):
    from episodes19 import N,key
    identities=defaultdict(dict);times={}
    if d=='libero':
        expected={f"{x['suite']}-{x['task_id']}-{x['init_state']}":x for x in read(A/'libero/scenes.json')}
    else:
        p=read(protocol(d))
        if not p.get('layout'):return
        expected={key(x):x for x in signed(p['layout']['path'])}
    check(len(expected)==TOTAL[d],'coverage denominator')
    for c in CASES:
        if accepted(d,c).exists():
            for k,x in ledger(d,c).items():identities[k][c]=x['pairing_key']
            times[c]=overview(d,c)
        elif d=='libero':
            for path in sorted((A/'libero/waves'/c).glob('wave-*.json')):
                obj=read(path)
                data=obj['body']
                check(hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()==obj['sha256'],'wave hash')
                for x in data['results']:
                    k=f"{x['suite']}-{x['task_id']}-{x['init_state']}";t=expected[k]
                    check(all(x[z]==t[z] for z in ('wave','slot','task_name','stabilized_state_hash','first_frame_hash')) and c not in identities[k],'wave identity')
                    identities[k][c]=hashlib.sha256(json.dumps(t,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        elif d=='robocasa_gr1' and c=='F60':
            from episodes19 import sim,pair
            a=read(A/'gr1_render/verified.json')
            for k in set(expected)-set(a['missing']):
                scene=signed(sim(d).MANIFEST/'full'/(k+'.json'))
                identities[k][c]=pair(expected[k],scene)
        if d!='libero' and not accepted(d,c).exists():
            index=dest(d,c)/'coverage_cache.json'
            prev=maybe(index)
            files={}
            for path in (dest(d,c)/'rows').glob('*.json'):
                ref=path.stat()
                stamp=[ref.st_ino,ref.st_size,ref.st_mtime_ns,ref.st_ctime_ns]
                old=prev.get(path.stem)
                if old:
                    check(old[0]==stamp,'changed committed episode '+str(path))
                    value=old[1]
                else:
                    row=signed(path)
                    check(row['id']==path.stem and row['route']=='E-'+c,'row key')
                    value=row['pairing_key']
                check(c not in identities[path.stem],'duplicate with R13')
                files[path.stem]=[stamp,value]
                identities[path.stem][c]=value
            check(set(prev)<=set(files),'missing committed episodes')
            if prev!=files:write(index,files)
    check(set(identities)<=set(expected),'unexpected scene')
    missing={c:[k for k in expected if c not in identities[k]] for c in CASES}
    conflicts=[k for k,v in identities.items() if len(set(v.values()))>1]
    counts={c:TOTAL[d]-len(missing[c]) for c in CASES}
    pair_counts={c:sum(c in x and x.get('BS2-42')==x[c] for x in identities.values()) for c in CASES[:3]}
    data=dict(domain=d,expected=TOTAL[d],available=counts,paired_with_BS2=pair_counts,
              all_four=sum(len(x)==4 and len(set(x.values()))==1 for x in identities.values()),conflicts=conflicts,missing=missing)
    folder=A/'results'/d
    write(folder/'coverage_live.json',data)
    write(folder/'throughput.json',times)
    check(not conflicts,f'{d} mismatched identities {conflicts[:3]}')
    return data
def measure(domain=None):
    for d in ([domain] if domain else TOTAL):
        current=[len(list((dest(d,c)/'rows').glob('*.json'))) if d!='libero' else 4*len(list((A/'libero/waves'/c).glob('wave-*.json'))) for c in CASES]
        if d=='robocasa_gr1':current[0]+=read(A/'gr1_render/verified.json')['verified']
        flags=[accepted(d,c).exists() for c in CASES]
        marker=A/'results'/d/'coverage_version.json'
        ver=dict(rows=current,accepted=flags,source=sha(__file__))
        last=maybe(marker)
        if last==ver:continue
        if d=='libero' and last and flags==last['accepted'] and max(current)>400 and time.time()-marker.stat().st_mtime<1000:continue
        if coverage(d):write(marker,ver)
def tables():
    lines=['## 配对覆盖和吞吐','','逐局缺失清单和冲突保存在 results/各域/coverage_live.json。摘要每 20 分钟内刷新，整路验收后立即刷新。','','|域|四路已配对|BS2-42 与 P42|与 U36|与 F60|身份冲突|','|---|---:|---:|---:|---:|---:|']
    for d in TOTAL:
        x=maybe(A/'results'/d/'coverage_live.json')
        if not x:continue
        p=x['paired_with_BS2']
        lines.append(f"|{d}|{x['all_four']:,}/{TOTAL[d]:,}|{p['P42']:,}|{p['U36']:,}|{p['F60']:,}|{len(x['conflicts'])}|")
    lines+=['','|域与路径|来源|批次|设备数|批数|有效请求|墙钟秒|局/小时|请求/秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for d in TOTAL:
        for c,t in maybe(A/'results'/d/'throughput.json').items():
            lines.append(f"|{d} E-{c}|{t['source']}|{t['batch']}|{len(t['uuids'])}|{t['batches']:,}|{t['requests']:,}|{t['wall_s']:.1f}|{t['episodes_h']:.2f}|{t['requests_s']:.2f}|")
    lines+=['','上表只列完整路径。LIBERO 历史墙钟取原始 B4 记录，新局取首波到末波跨度。GR1 共享基线与新域本轮路径取第一局计时开始到末局提交的跨度，含等待和交错调度。设备数为累计使用的不同 UUID 数。吞吐不能换算为单请求加速。']
    return lines
