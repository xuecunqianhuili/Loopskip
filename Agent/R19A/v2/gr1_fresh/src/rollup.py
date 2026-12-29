from base19 import *
import sys
sys.path.append(str(A/'analysis19'))
def protocol(d):
    check(d in TOTAL,d)
    return A/d/'protocol.json'
def dest(d,c):
    check(d in TOTAL and c in CASES,(d,c))
    return A/'results'/d/c
def accepted(d,c):
    return dest(d,c)/'acceptance.json'
def file_info(path):
    return dict(path=str(path),sha256=sha(path))
def closure_receipt(d):
    """Verify every paired outcome against the four signed episode lists, independently of timing."""
    out=A/'results'/d
    check(d=='robocasa_gr1' and TOTAL[d]==1200,'wrong closure scope')
    s=read(out/'summary.json')
    cov=s['coverage']
    check(s['status']=='COMPLETE' and s['domain']==d and s['primary']=='P42' and s['target']=='BS2-42'
          and s['seed']==42 and s['draws']==20000 and cov['matched']==cov['union']==1200 and not cov['gaps']
          and cov['available']==dict.fromkeys(CASES,1200),'coverage or statistics')
    check(s['paired_sha256']==sha(out/'paired.jsonl') and s['markdown_sha256']==sha(out/'summary.md'),'paired report digest')
    paired=[json.loads(q) for q in (out/'paired.jsonl').read_text().splitlines()]
    by_id={x['id']:x for x in paired}
    check(len(paired)==len(by_id)==len({x['pairing_key'] for x in paired})==1200,'paired identities')
    for c in CASES:
        doc=read(accepted(d,c))
        receipt=doc.pop('signature_sha256')
        check(receipt==sig(doc) and doc['status']=='ACCEPTED' and doc['method']=='E-'+c and
              doc['valid']==doc['new']==1200 and doc['reused']==0 and doc['protocol_sha256']==sha(protocol(d)) and
              doc['weight']==model(d) and doc['episodes']==file_info(dest(d,c)/'episodes.jsonl'),'case receipt')
        rows=[json.loads(q) for q in (dest(d,c)/'episodes.jsonl').read_text().splitlines()]
        check(len(rows)==1200 and {x['id'] for x in rows}==set(by_id),'incomplete pair IDs')
        for x in rows:
            y=by_id[x['id']]
            check(all(y[k]==x[k] for k in ('task','mode','pairing_key')) and type(x['success']) is bool and
                  y['success'][c] is x['success'],'paired outcomes')
    return dict(status='ACCEPTED',scope='closed_loop_only',domain=d,campaign='gr1_fresh',new=4800,reused=0,
                matched=1200,protocol=file_info(protocol(d)),release=file_info(A/'control/RELEASE.json'),
                cases={c:file_info(accepted(d,c)) for c in CASES},
                files={f:file_info(out/f) for f in ('summary.json','summary.md','paired.jsonl')})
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
