from base19 import *
import sys,recovery19 as recovery
sys.path.append(str(A/'analysis19'))
def protocol(d):
    return A/'libero/protocol.json' if d=='libero' else A/'handoff'/(d+'.protocol.json')
def dest(d,c):
    return (A/'libero/results' if d=='libero' else (A/'results'/d/SPLIT if d=='robotwin' else A/'results'/d))/c
def accepted(d,c):
    return dest(d,c)/'acceptance.json'
def file_info(path):
    return dict(path=str(path),sha256=sha(path))
def complete(d,c,path,expected_sha,reused):
    check(sha(path)==expected_sha,path)
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    check(len(rows)==TOTAL[d] and len({r['id'] for r in rows})==len({r['pairing_key'] for r in rows})==len(rows),'coverage')
    check(all(r['route']=='E-'+c and r['domain']==d and type(r['success']) is bool for r in rows),c)
    proto=read(protocol(d))
    check(proto['status']=='READY','unapproved protocol')
    doc=dict(status='ACCEPTED',domain=d,case=c,method='E-'+c,protocol_version=proto['version'],protocol=file_info(protocol(d)),protocol_sha256=sha(protocol(d)),
        weight=model(d),weight_sha256=model(d)['checkpoint_sha256'],N=2,d=.5,H=32,E=proto['E'],batch=1,path='E-'+c,
        valid=len(rows),denominator=TOTAL[d],successes=sum(r['success'] for r in rows),reused=reused,new=len(rows)-reused,
        episodes=file_info(path),episodes_path=str(path),episodes_sha256=expected_sha)
    if d=='robotwin':
        from dev200 import lock_split
        dev=lock_split()
        doc.update(split=SPLIT,manifest_sha256=dev['manifest_sha256'],manifest_path=str(TW/'manifest.jsonl'),
                   protocol_signature=proto['protocol_signature'],scope='RoboTwin-Dev200 development only')
    doc['signature_sha256']=sig(doc)
    write(accepted(d,c),doc,seal=True)
    if c=='F60':
        from deliver19 import deliver
        deliver(d)
def load_rows(d,c):
    f=read(accepted(d,c))
    p=Path(f['episodes']['path'])
    check(f['status']=='ACCEPTED' and f['valid']==TOTAL[d] and sha(p)==f['episodes']['sha256'] and f['protocol']['sha256']==sha(protocol(d)) and f['weight_sha256']==model(d)['checkpoint_sha256'],p)
    records=[]
    for x in p.read_text().splitlines():
        r=json.loads(x)
        if d=='libero':r.update(mode=r['suite'],id=f"{r['suite']}-{r['task_id']}-{r['init_state']}",pairing_key=r['scene_sha256'])
        records.append({k:r[k] for k in ['mode','task','id','pairing_key','success']})
    check(len(records)==TOTAL[d] and len({r['id'] for r in records})==len(records),'duplicate')
    return records
def update(domain=None):
    from deliver19 import deliver,interpret
    for d in ([domain] if domain else TOTAL):
        if d=='libero':
            from jobs19 import running
            for c in CASES[2:]:
                if accepted(d,c).exists():continue
                if len(list((A/'libero/waves'/c).glob('wave-*.json')))!=500:continue
                if any(j['job'].get('case')==c and j['job']['domain']==d for j in running()):continue
                subprocess.run(['bash','-c','source ./libero/env.sh; exec "$EASY" -Bu libero/worker.py --case "$1" --verify','libero',c],
                    check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=subprocess.DEVNULL)
        if d=='robocasa_gr1' and not accepted(d,'F60').exists():
            v=maybe(A/'gr1_render/verified.json')
            if v.get('complete'):
                check(v['verified']==1200 and v['sig']==GRSID and v['protocol']==file_info(protocol(d)),'GR1 manifest')
                complete(d,'F60',Path(v['episodes_path']),v['episodes_sha256'],1200)
        for c in CASES:
            if d=='libero' or accepted(d,c).exists():continue
            if recovery.resumed(d,c) and not recovery.ready():continue
            old=len(recovery.frozen()) if recovery.resumed(d,c) else 0
            if len(list((dest(d,c)/'rows').glob('*.json')))+old==TOTAL[d]:
                from episodes19 import collect
                collect(d,c)
        if d!='libero':deliver(d)
        if all(accepted(d,c).exists() for c in CASES) and not (A/'results'/d/'summary.json').exists():
            from stats19 import summarize
            audit=summarize(d,{c:load_rows(d,c) for c in CASES},A/'results'/d)
            check(audit['status']=='COMPLETE',d+' incomplete')
        interpret(d)
